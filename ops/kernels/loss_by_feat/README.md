# LossByFeat v1 —— 纯向量数据面重写（Ascend 950 / arch35）

> 目标：把 `loss_by_feat` 的标量瓶颈从**结构上**消掉。本节所有结论都标注了验证状态。

## 1. 与旧版（AscendDrivingTurbo）的根本差别

| 维度 | 旧版 | v1 |
|---|---|---|
| 数据面范式 | 逐 (prior, gt) 标量 UB 读写（`GetValue/SetValue`，2.48M 对/图） | **SIMD 向量块**：按 prior 向量化，per-gt 只做控制流 |
| 标量 API | `GetValue` 124 / `SetValue` 93 / `Duplicate` 8 / `PipeBarrier` 39 | kernel 内 **0** 处（同步用 `SetFlag/WaitFlag<HardEvent>`；常量用 `Muls(src,0)+Adds`；per-gt 常量用 `Brcb` 广播） |
| top-k | 逐对标量插入排序（`HeapPush/CostPush`） | 框架侧 `torch.topk`（k=10）在 kernel 产出的 cost 矩阵上做 |
| 冲突消解 | 逐行标量 rescan | kernel 输出 **dense all-GT argmin**，一行向量算完 |
| 循环量 | `Nv×G` 次标量迭代 | `G` 次 gt 循环 × 少量向量指令（每条覆盖 `pc` 个 prior） |

## 2. 职责切分（为什么这样切）

- **kernel（100% SIMD）**：SimOTA 的几何与代价——解码、IoU、`both`、cost、ignore mask、**union 有效位**、**all-GT argmin**。
- **框架侧（torch）**：`topk(k=10)`、`dynamic-k`、阈值/并列、冲突裁决、7 元组重建。

切分依据：逐元素**选择/压缩（gather）**在 AscendC SIMD 里没有原语（`Scatter` 在 arch35 只有 SIMT 实现），
任何"每候选散写"都只能退回标量或 SIMT。把选择放到 torch（NPU kernel 化算子）后，kernel 才能保持零标量。

## 3. 接口契约

### 输入（12，顺序固定，全部 f32 / NPU / 连续）

| # | 名称 | 形状 | 说明 |
|---|---|---|---|
| 0 | `cls` | `[B,Np]` | 分类 logits（C=1） |
| 1 | `obj` | `[B,Np]` | objectness logits |
| 2-5 | `dx,dy,dw,dh` | `[B,Np]` | 回归量（**SoA**，由 wrapper 拆列） |
| 6-9 | `px,py,sw,sh` | **`[Np]`** | 先验原点（offset=0）与 stride；**batch 间完全共享**，只传一份（wrapper 按 (sizes,strides,device) 缓存） |
| 10 | `gt_const` | `[B,Gmax,64]` | 8 个常量 × 8 lane：`x1,y1,x2,y2,gcx,gcy,valid,gidx` |
| 11 | `ign_const` | `[B,Imax,64]` | 同上（用于 ignore 判定） |

> `gt_const/ign_const` 的 8-lane 复制是为了让 kernel 用 `Brcb` 做**无标量广播**；padding 行 `valid=0`。
> 约束：`1 ≤ Gmax,Imax ≤ 256`，`Np % 8 == 0`（cost/iou 行 32B 对齐）。

### 输出（6，全部 dense）

| # | 名称 | 形状 | 语义 |
|---|---|---|---|
| 0 | `cost` | `[B,Gmax,Np]` | `cls + 3·(−ln(iou+eps)) + 1e5·(1−both) + 1e9·(1−valid)` |
| 1 | `iou` | `[B,Gmax,Np]` | pairwise IoU |
| 2 | `ign_mask` | `[B,Np]` | 1.0 = 落在 ignore 框/中心框内 |
| 3 | `valid_mask` | `[B,Np]` | 1.0 = 落在任一 gt 的 `in_gt ∪ in_centre`（参考的候选集合） |
| 4 | `argmin_gt` | `[B,Np]` | 全 GT 代价最小者的 gt 下标（参考的冲突裁决语义） |
| 5 | `argmin_iou` | `[B,Np]` | 该 argmin 的 IoU |

`cost/iou` 的内存代价：`B·Gmax·Np·4B`（pos_high ≈ 10 MB × 2）。这是"零标量"的必要代价。

## 4. kernel 关键自证点（无标量 API 的实现手法）

| 需求 | 旧写法 | v1 写法 |
|---|---|---|
| 0/1 阶跃 | `if` 分支 | `Step01(x)=min(max(x,0)·1e38,1)`（正数恒 1，非正恒 0；`(0,1e-9)` 漏洞已用 1e38 关闭） |
| 常量填充 | `Duplicate` | `Muls(dst, srcTile, 0.0f)` + `Adds(dst, dst, C)` |
| per-gt 标量→向量 | `GetValue` + `SetValue` 循环 | `DataCopyPad` 取 8-lane 常量块 → `Brcb` 广播到 `pc` lane |
| 跨 pipe 同步 | `PipeBarrier<PIPE_ALL>` | `SetFlag/WaitFlag<MTE2_V, V_MTE3, MTE3_V, V_MTE2>` |
| 解码/几何 | 逐 prior 标量 | `Mul/Add/Exp/Sub/Muls` 整块 |
| 冲突裁决 | 逐行 rescan | dense `argmin` 累积：`better=step(selCost−cost)` + `Min` 折叠（不可用 `selCost+(cost−selCost)`，fp32 下 1e30 初始化会把结果抹成 0） |
| 输出 | 逐元素 `SetValue` | `DataCopyPad` 整块写 |

## 5. 框架侧选择（`ad_driving/ops/loss_by_feat.py`）

```
iou_m    = where(valid_mask>0, iou, 0)            # 参考只在 union 行上排序；非 union 行 IoU 必须清零
iou_top  = topk(iou_m, 10)                        # dynk = floor(Σ top-10 iou), clamp≥1, ×valid
cost_top = topk(cost, 10, largest=False)          # thr = 第 dynk 小的 cost（rank<dynk 掩码取 min）
tie_row  = max(候选行号 where cost==thr)           # 并列按 prior 升序（与参考一致）
sel      = (cost<thr) | (cost==thr & row<=tie_row)
cnt      = Σ_g sel                                 # >1 → 冲突行
assigned = where(cnt>1, argmin_gt, sel 的 gt)      # 参考语义：冲突取全 GT argmin
```

随后按旧契约重建 7 元组（`pos_masks/cls_target/obj_target/bbox_target/sub/l1/counts`），
调用方与 loss 数学代码零改动。

## 6. 预期与验证状态

| 项 | 值 | 状态 |
|---|---|---|
| 标量数据面 API | kernel 内 0 处（`grep GetValue/SetValue/Duplicate/PipeBarrier` 应为空） | ✅ 静态可查 |
| pos_high 估算 | kernel ≈4~6 ms（旧 33.1 ms）+ 框架选择 ≈2~4 ms | ⚠ **未经实测** |
| 主形状估算 | kernel ≈0.3~0.6 ms（旧 2.9 ms）+ 框架 ≈0.3 ms | ⚠ **未经实测** |
| 编译 | 本机无 CANN/编译器，**未编译** | ⚠ 待上板 |
| 精度 | 需与 `02_golden` + 12/35 例对拍 | ⚠ 待上板 |

### 上板验收顺序

```bash
cd AscendDrivingTurbo_v1 && rm -rf build dist ad_driving/packages
bash ci/build.sh --python=3.10 --a5
pip3 install --force-reinstall --no-deps dist/ad_driving-*.whl

# 1) 标量 API 静态自查（应为 0）
grep -nE '\.(GetValue|SetValue)\(|Duplicate\(|PipeBarrier<' \
     kernels/loss_by_feat/op_kernel/ad_driving_loss_by_feat.cpp | wc -l

# 2) 与 golden 对拍（单文件自包含，见 tests/torch/test_loss_by_feat.py）
#    用例：wrapper 7 元组 + 算子 6 个原始输出各自独立校验，另含手算探针、
#    sub_class、随机 neg-ROI sweep、守卫与确定性；golden 与用例构造均在该文件内
python3 tests/torch/test_loss_by_feat.py
#    或：python3 -m pytest tests/torch/test_loss_by_feat.py -s

# 3) profiling（沿用 性能/ 包，shape 集合不变）
```

### 已知风险（按优先级）

1. **`Mins`/`Maxs` 是"标量版"接口，不能当逐元素 min/max 用（本轮上板精度问题的根因）**：
   官方接口定义里，`Mins`/`Maxs` 是**双目标量**接口
   （`dst_i = min(src_i, scalarValue)`，第二个操作数是标量），
   而逐元素两个张量求最小/最大是 `Min`/`Max`（`dst_i = min(src0_i, src1_i)`）。
   kernel 里原先写成 `Mins(t1, t1, t2, cur)` —— 传了两个完整 `LocalTensor`。
   这种写法**能通过编译**，但语义上并不是逐元素 min：只有部分 lane 得到正确结果，
   其余 lane 按"标量张量"（只取 `src1` 的首元素）参与运算。

   上板现象（与本仓 dump 工具的现象吻合）：`iou` 正确，
   `valid_mask`/`ign_mask`/`cost` 在少数 prior 上错（两个方向都错），`argmin_gt` 错，
   `fg_mask` 数量对但候选行不同；手算探针（1 个 gt、Np=8）整块 mask 全 1、
   `cost` 丢掉 1e5 平台。

   修法：逐元素 min/max 一律用 `Min`/`Max`；`Mins`/`Maxs` 只传**真标量**
   （当前仅剩 `0.0f` / `1.0f` / `1e-16f` / `logClamp`）。
   改完后固定例与随机例（镜像与 golden 对拍）仍全一致。

2. **`Brcb` 语义（已按官方实现修正）**：官方伪代码为
   `for i in range(repeat): for j in range(8): dst_block(i*dstRepStride + j*dstBlkStride) = src[i*8 + j]`
   —— **一个源元素填满一个 32B DataBlock**，且源随 repeat 前进 8 个元素。因此：
   (a) 每个常量必须连续复制 `kAlign*kAlign=64` 份（`CONSTS_PER_ROW` 由 64 改为 **512**），
       否则一个 repeat 只能覆盖 8 lane；
   (b) 必须用 `dstBlkStride=1, dstRepStride=kAlign` 让 repeat 之间**连续铺开**；
       原来的 `(1, 0)` 会让每个 repeat 覆盖同一批块，最终只剩最后一次的 8 个源元素
       （上板表现为 `valid_mask=6`、`cost` 逐 gt 递减 1e9、部分 `iou` 错位）；
   (c) 一次 `Brcb` 最多 8 个 repeat（源只有 64 个元素）⇒ 单次填 512 lane，
       `BcastConsts` 按 `cur` 分块循环；越界写最多 63 个 float，由
       `tbBc[k] = pcChunk + kAlign*kAlign` 的余量吸收。
   注：`BrcbRepeatParams` 的字段顺序是 `(dstBlkStride, dstRepStride)`，与官方示例
   `Brcb(dst, src, 2, {1, 8})` 一致。

2. **`SetFlag/WaitFlag` 配对**：4 类事件按单元/每 gt 配对，若出现偶发脏读，优先检查 MTE3→V 是否漏配。
3. **`torch` 侧选择的内存峰值**：`sel`/`cost==thr` 均为 `B×G×Np` 布尔（pos_high ≈5 MB/个），
   若 HBM 紧张，把 gt 分块（每次 32 个 gt）即可，语义不变。
4. **并列语义**：`MERGE_SORT` 不在本版使用（不用 Sort/TopK 原语），并列由 `tie_row` 显式复刻，逐位可控。
5. **`infCost/infPad` 数值**：`1e5/1e9` 与参考一致；若上游改权重需同步 `op_host` 常量。

## 7. 离线对拍结论（CPU 镜像，先于上板）

`03_方案设计/v1_wrapper_selftest.py`：8 固定例 7/7 一致（`c4_3lvl` 按 C!=1 跳过）。
`03_方案设计/v1_random_sweep.py`：随机 600 例全一致（level 数 1~4、batch 1~3、gt/ignore 稀疏与稠密、
`use_l1` 开关、`neg_roi_focus` 开关，并向 ignore 实例**真实注入 label=-2**）。

对拍过程中修掉的 4 个语义缺陷（都不是性能问题，而是会改变 loss 的正确性问题）：

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| 1 | `argmin_gt/argmin_iou` 恒为 0 | `selCost = selCost + (cost − selCost)` 在 fp32 + `1e30` 初值下发生灾难性抵消（`1e30-1e30==0`），一次后 `selCost=0`，此后 `cost<selCost` 恒假 | kernel 改 `Min(selCost, selCost, costT)` 折叠，掩码仍用折叠前的比较结果 → 严格 `<`，并列取首个 gt |
| 2 | `dynk` 多算 1，多出 1 个正样本 | 参考的 assigner 先把张量压到 **union 行**再排序，kernel 输出的是全 Np 行的原始 IoU，非 union 行的高 IoU 抬高了 `Σtop-k` | 框架侧 `iou_m = where(valid_mask>0, iou, 0)` 后再 topk（候选 IoU ≥ 0，零填充等价于"候选不足 k 个"） |
| 3 | 无 GT 图像 `obj_target` 被写成 −100 | 参考在 `num_gts==0` 时提前返回、**不套 ignore mask** | `ign = (ign_mask>0.5) & gt_valid.any(dim=1,keepdim=True)` |
| 4 | `neg_roi_focus` 未实现 | 仅有 `NotImplementedError` 桩 | 补 `_split_neg_rois` / `_apply_neg_roi_focus`（`label==-2` 单独拆出，格点中心 `px+0.5*sw` 落在 ROI 内→置 0，其余非正样本→`ignore_index`） |

### 与模型 `loss_by_feat` 的契约对齐（逐条核过源码）

| 模型侧 | v1 实现 | 校验 |
|---|---|---|
| `MlvlPointGenerator(strides, offset=0)`：prior = `(x*sw, y*sh)`，逐 level 行主序 | `_prior_grid` 同构（un-offset 原点 + level 顺序） | 与 `point_generator.py:205-206` 逐行比对 |
| `_bbox_decode`：`pred[:2]*stride + prior[:2]`、`exp(pred[2:])*stride` | kernel `Mul/Add/Exp` 同构 | 源码比对 + 600 例 |
| 分配用 `offset_priors`（`+0.5*stride` 中心），回归用 un-offset prior | `ccx/ccy = px + 0.5*sw`；l1 用 `px/py` | 源码比对 + 600 例 |
| `scores = sigmoid(cls)*sigmoid(obj)` 后 `.sqrt_()`，`cost = -clamp(log p, -100)` | kernel `Sigmoid→Sqrt→Ln→Maxs(-100)` | 600 例 |
| `use_l1`：`l1 = ((gt_c - prior_xy)/stride, log(gt_wh/stride + 1e-8))` | `_get_l1_target` | `c1_l1` + 600 例（含 40% `use_l1`） |
| `sub_class_cfg`：逐通道 one-hot，`<0` 置零后可选乘 `pos_ious`，再 `+=-1`；无 GT 时 `[zeros(0,nc)]` | `_sub_class_targets`（不改写调用方张量） | `v1_sub_class_check.py` 5/5（转写模型原块） |
| `num_pos_per_img` 为 Python `int`（`:725` 需 `int(sum(...))`） | `counts` 为 `int` 列表 | 5 例 + 600 例 |
| 7 元组顺序 `(fg, cls, obj, bbox, sub, l1, num_pos)` | 同序同形 | 全部用例 |

另：`center_radius / iou_eps / inf_cost / cls_weight / iou_weight / candidate_topk(>10)` 是**编译进 kernel 的常量**，
`is_supported` 与 `build_targets_for_loss` 均会拒绝非默认值并回退参考路径，避免"静默算错"。
