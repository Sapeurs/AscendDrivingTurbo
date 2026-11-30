# AdDrivingBatchnormRelu（BatchNorm 训练/推理前向 + ReLU 融合算子）

融合链：`BatchNormV3 → Relu`（ResNet `_inner_forward` 的 norm_i + relu 前向），
消除中间张量 `bn_out` 的 GM 往返。

## 来源

长安 PnC 单步 profiling（Step 68）：

| 相邻对 | 次数 | 说明 |
|---|---|---|
| `BatchNormV3 → Relu` | 1 130 | 残差/直连分支 |
| `BatchNormV3 → AddRelu` | 339 | 残差分支（已由 AdDrivingBatchnormAddrelu 覆盖） |
| `Add(1;) → BatchNormV3` | 2 605 | 每层 `num_batches_tracked += 1` 的独立 0-dim kernel |

`BatchNormV3` 148.9 ms + `Relu` 32.3 ms。因训练用了**梯度检查点**，
前向这套每步执行两遍，融合收益翻倍。

## 语义

x 按 `[N, C, inner]` 解释（`inner = prod(shape[2:])`），参数按通道。

训练模式：

```python
mean = x.sum((0, 2..)) / (N*inner)
var  = x².mean((0, 2..)) - mean²
rstd = 1 / sqrt(var + eps)
running_mean = (1-m)*running_mean + m*mean
running_var  = (1-m)*running_var  + m*var * n/(n-1)      # 无偏，对齐 torch
save_mean, save_rstd = mean, rstd
y = relu((x - mean) * rstd * gamma + beta)
```

推理模式：`mean/rstd` 取自 `running_mean/running_var`，`running_*_out` 原样回拷，
`save_mean/save_rstd` 输出 running 统计量对应值（torch 在 eval 下返回 None，这里为对齐签名给值）。

## 接口

| 方向 | 名称 | dtype |
|---|---|---|
| 输入 | `x` | fp16 / fp32（bf16 暂不开放，见下方说明） |
| 输入 | `weight` (gamma) / `bias` / `running_mean` / `running_var` | fp32（运行时强制） |
| 输出 | `y` | 同 `x` |
| 输出 | `running_mean_out / running_var_out / save_mean / save_rstd` | fp32 |
| attr | `epsilon / momentum / is_training` | float / float / bool |

> **dtype 口径说明**：源工程为 fp16/bf16/fp32 三 dtype；迁移后按本仓工具链约束收敛为
> fp16/fp32 两 dtype——本仓 `op_build` 生成 ops-info ini 时要求所有 I/O 的 dtype 组合数
> 一致（否则报 `The dtype size of input[0] of op ... is 0`）。因此 x/y 声明 `{fp32, fp16}`，
> 参数与统计量输出统一声明 `{fp32, fp32}`，得到两种合法组合：
> 组合0 = x/y fp32 + 参数/统计量 fp32；组合1 = x/y fp16 + 参数/统计量 fp32。
> 若把参数也声明成 `{fp32, fp16}` 只会生成"全 fp32/全 fp16"两种组合，
> 实际使用的"fp16 x + fp32 参数"混合输入会被 Nnopbase 原型校验拒绝
> （`The dtype or format ... inconsistent with OpDef`）。kernel 已按 `DTYPE_X` 模板化，
> 恢复 bf16 只需把 OpDef 各 I/O 的 `DataType/Format/UnknownShapeFormat` 列表同步扩为 3-dtype 即可。

Python 入口：`ad_driving.batchnorm_relu(x, weight, bias, running_mean, running_var,
epsilon=1e-5, momentum=0.1, is_training=True)`，返回
`(y, running_mean', running_var', save_mean, save_rstd)`。
反向接线：`dz = dout * (y > 0)` → `aten.native_batch_norm_backward`；
`num_batches_tracked` 自增与 `momentum=None`（累积平均）由模块封装层负责。
x 支持 fp32/fp16；weight/bias/running_* 固定 fp32（tiling 与包装层强制校验）。

## 实现要点

- **任务切分 = (channel, part)**：单通道按「行区间」再拆 `splitCore` 份，任务连续均分到各核。
  - `splitCore` 由 `gcd(cNum, aivNum)` 推导，使 `cNum*splitCore` 被核数整除（负载均衡）：
    C=32 的点云/图像 shape 从「只起 32 核」变成 64 核满载；C=48/96/192 等也都有整数倍拆分。
  - 每核任务数上限 32，`part` 只在「行」维度切，通道内元素不跨核重排。
- **训练态两遍**：
  - pass A 统计：每任务累加 `Σ(x-ref)` / `Σ(x-ref)²`（`ref` 固定取该通道第 0 行首元素，
    所有 part 同 ref），每任务把 4 个标量写入 workspace（8 float 槽位）；
    `splitCore > 1` 时 `SyncAll`，各核再自行折叠本通道的局部和（不改数值口径）。
  - pass B 归一化：折叠 → `mean/var/rstd` → `a = rstd·gamma`、`b = beta − mean·a` →
    `y = relu(a*x + b)`；`part==0` 的任务顺带写 `running_*_out / save_mean / save_rstd`。
  - 推理态：无 pass A，`mean/rstd` 直接取 running 统计量，无 workspace、无跨核同步。
- **tile（核心优化）**：
  - 跨行模式（`inner` 能整行进 UB 且 `inner*sizeof(T)` 是 32B 整数倍）：一次 2D `DataCopyPad`
    覆盖 `rowsPerTile` 行，`srcStride` 跨过其它通道、`dstStride=0` 紧排。
    点云 `[N,32,48,1]` 的搬运粒度从 **192 B/行** 提升到 **~15 KB/次**（≈81 行），
    单通道的搬运次数从 N 次降到 N/81 次。
  - 长行（`inner > tileElems`）：单行 1D 搬运 + 行内切 tile（与原实现一致）。
  - `in/out` 队列均 **双缓冲**（`BUFFER_NUM=2`），MTE2 / V / MTE3 可流水。
- 仿射折叠：满张量向量算子保持 3 个（`Muls / Adds / Maxs`）。
- `Sqrt` 用 1 元素向量调用，避免依赖 device 侧 `sqrtf`。

## 约束与已知取舍

- `var` 用 `E[x²] − E[x]²`（非 Welford），但保留了「ref 平移 + 两级累加」：
  `ref` 取通道首元素，长序列每 8192 个 tile 把位置累加器并入大累加器，
  fp32 顺序累加误差从 O(n^1.5) 降到两级树形量级。
- 训练态两遍读 x（3N 访存；未融合的 BN+Relu 约为 5N）。
- 跨核归约只有「每通道 ≤16 份 × 8 float」的标量，`SyncAll` 1 次，开销可忽略。
- 极小 shape（单核任务 < 1 tile）仍由 launch 与标量同步开销主导，
  后续可加「多通道参数批量读」快路径（当前每次任务约 5 次标量同步）。


## 文件清单

```
kernels/batchnorm_relu/
├── op_host/
│   ├── batchnorm_relu.cpp        # OpDef 注册 + Tiling + InferShape/InferDataType
│   └── batchnorm_relu_tiling.h   # TilingData 定义
└── op_kernel/
    ├── ad_driving_batchnorm_relu.cpp        # kernel entry
    └── batchnorm_relu.h          # AscendC 模板实现
ad_driving/csrc/BatchnormRelu.cpp  # aclnn 包装（EXEC_NPU_CMD）
ad_driving/ops/batchnorm_relu.py  # autograd Function + 反向接线
tests/torch/test_batchnorm_relu.py  # torch golden 对拍（fp64 F.batch_norm）
```

## 验证状态（迁移自原工程，2026-11-24/25 A5 实测 PASS）

- **ST 13/13 PASS**（BatchNormV3 前 12 种高频 shape + 非对齐尾例，bf16/fp16/fp32 × training/eval）。
  统计量与 torch 差异 <1e-4，y 在 fp32 下 1e-6、bf16 下约 1 ULP。
- **xlsx 全量覆盖 30/30 PASS**（kernel_details.xlsx 里该算子全部 distinct shape）。
- 模块级性能（同卡交替取中位）：

| shape | baseline | fused | speedup |
|---|---|---|---|
| (4,256,75,50) | 199 µs | 197 µs | 1.01× |
| (28,192,58,100) | 340 µs | 280 µs | **1.22×** |
| (28,768,58,100) | 932 µs | 816 µs | 1.17× |
| (52063,64,1,1) | 154 µs | 152 µs | 1.01× |

- `(28,192,58,100)` fp32 实测 1.37 TB/s（峰值 86%），访存 Bound，已接近带宽墙。
- 单遍模式（整通道驻留 UB，1R+1W）实现并验证通过但无收益，已回退（量化结论固化，勿重复尝试）：
  能驻留 UB 的 shape 都落在 230–640 GB/s 开销受限区，减一次读无可测收益。
- `inner ≤ 8`（如 `(52063,64,1,1)`）在模块级走 `F.batch_norm + relu` 参考实现守卫
  （融合 kernel 对这类 shape 慢 ~95×，但只占 BN 时间 ~7%）。

### 闭环过程中修掉的问题（迁移时保留经验）

1. **bin 信息缺失导致 GE 直接拒跑**：`op_host/config/<soc>/*_binary.json` 里各 I/O 的
   shape 规格混用 `[-1]` 与 `[-2]` 会使 opc 跳过 `simplifiedKey` 生成（GE 日志
   `GetAllOpBinaryDesc: num is 0`）。本仓走自动生成的 ops-info ini，无此问题。
2. **fp32 下 `Cast<float,float>` 是空操作** → 中间张量未初始化（改 `if constexpr` + `ReinterpretCast`）。
3. **UB→GM 的 `DataCopyPad` 只有 3 参重载**。
4. **mask/Select**：`VSEL_TENSOR_TENSOR_MODE` 在本平台不产出正确结果，改 `VSEL_TENSOR_SCALAR_MODE` + 标量。

测试口径：golden 必须先降到目标 dtype 再用同一份数值计算（否则 bf16 输入会被二次舍入）；
bf16 的 y 容差按 1 ULP 取（1e-2 相对 / 4e-2 绝对）。

## 性能优化记录（2026-11-26）

**问题**：1126 现场回归（`BnRelu/test/1126_bn_relu`，71 shape / 639 kernel / Level1 profiling）
显示融合后整体 **642.1 ms vs 基线 BN+Relu 91.1 ms（0.14x）**，42/71 shape 回退。

| 现象 | 数据 | 根因 |
|---|---|---|
| 点云 `[N,32,48,1]`（10 shape） | 单次 26.7~73.0 ms，基线 0.63~1.70 ms（慢 43 倍）；2S 带宽仅 16 GB/s，`mte2` 却 0.86 | 每行只有 48 float（192 B），逐行 1D 搬运 + 逐 tile 同步；行数 ≈ N×C ≈ 296 万 |
| 点云只用 32 核 | `Block Num = 32`（其余 shape 64） | `usedCoreNum = min(aivNum, cNum)`，C=32 时一半核空闲 |
| 大 inner 小 N（`4x32x1280x800` 等） | 0.35~0.42x | 核切分只按 channel，单核串行搬大块；`BUFFER_NUM=1` 无流水 |
| 图像整体 | 118.6 ms vs 78.8 ms（0.67x）；`mte2` 中位 0.49、带宽 1.40 TB/s（峰值 44%） | 同上，MTE2 与 V 串行、DRAM 延迟暴露 |

**修复**（本次改动）：

1. `(channel, part)` 任务切分 + workspace 局部和 + 1 次 `SyncAll`：C=32 的 shape 从 32 核 → 64 核；
2. 跨行 2D `DataCopyPad`（`rowsPerTile ≈ tileElems/inner`）：点云搬运粒度 192 B → ~15 KB，次数 ↓81×；
3. `in/out` 双缓冲（`BUFFER_NUM=2`）：MTE2/V/MTE3 流水，长行 shape 的带宽瓶颈缓解；
4. tileElems 由 UB 预算反算（fp32 约 3904 元素），`inner > tileElems` 自动退化为行内切。

**预期（离线模拟，71 shape × fp32/fp16 全覆盖校验通过）**：

| 项 | 修复前 | 目标 |
|---|---|---|
| 点云 10 shape | 523.5 ms | ≤ 12 ms（理想，3N 访存）；若 192B block 的 2D 搬运效率不足，预计 15~20 ms |
| 图像 61 shape | 118.6 ms | ≤ 80 ms |
| 整体加权（1125 次调用） | 642.1 ms（0.14x） | **≤ 91 ms（≥1.0x）**，理论 3N@2.6TB/s ≈ 68 ms（1.33x） |

> 点云 shape 的行内只有 48 个元素（192 B），2D 搬运虽然把「每次 192 B 的指令」合并成
> 「一次 81 行」，但硬件对 192 B 小块的 ND 搬运仍达不到满带宽。若复采后点云 2S 带宽
> < 1.5 TB/s，下一步可加「行连续 route」（一次搬 [rows, C, inner] 连续块，用
> ReduceSum(AR) 按 [rows*C, inner] 归约），把 block 粒度提升到 24 KB 级。

**验证方法**：重新编译安装后，用同一性能包复采并与基线逐 shape 对比：

```bash
cd BnRelu/test/性能 && bash run.sh                     # 一次 Level1 profiling + 自动对比报告
python3 analyze_perf.py --prof-dir <新的 *_ascend_pt>  # 或只分析已有 profiling
```

重点看：`perf_report.md` §3 点云族、§5 的「kernel/次」「抖动」，以及 `Block Num` 是否 64。

## 编译与验证

```bash
# 编译（同仓其他算子）
cmake -B build -DBUILD_STAGE=0 -DUSE_ARCH35=ON && cmake --build build
cmake -B build -DBUILD_STAGE=1 -DUSE_ARCH35=ON && cmake --build build
cmake -B build -DBUILD_STAGE=2 && cmake --build build

# ST（默认 16 用例轮转 dtype/training；BNR_FULL=1 全量）
python tests/torch/test_batchnorm_relu.py
BNR_SHAPE=28,192,58,100 python tests/torch/test_batchnorm_relu.py TestBatchnormRelu.test_batchnorm_relu_shapes
BNR_FULL=1 python tests/torch/test_batchnorm_relu.py
```
