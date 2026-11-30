# AdDrivingRelugradBatchnormgrad（ReluGrad + BatchNormGradV3 训练反向融合算子）

融合链：`ReluGrad → BatchNormGradV3`（ResNet `_inner_forward` 的 norm_i + relu 反向），
消除中间张量 `dy` 的 GM 往返（8N → 7N）。

## 1. 算子语义

C 为 dim 1，`m = N × H × W`（点云 `m = N × L`）：

```
masked_dy   = grad_relu_out * (relu_out > 0)
xhat        = (x - save_mean) * save_rstd
sum_dy      = Σ masked_dy
sum_dy_xhat = Σ (masked_dy * xhat)
dx          = weight * save_rstd * (masked_dy - sum_dy/m - xhat * sum_dy_xhat/m)
dweight     = sum_dy_xhat
dbias       = sum_dy
```

| 项 | 内容 |
|---|---|
| 输入（8） | `grad_relu_out, relu_out, x`：`[N, C, ...]`，fp32，同 shape；`weight, running_mean, running_var, save_mean, save_rstd`：`[C]`，fp32 |
| 输出（3） | `dx`（同 x）、`dweight [C]`、`dbias [C]` |
| dtype | 全 fp32（实测 1 266 链全为 FLOAT） |
| 备注 | `running_mean/running_var` 仅为对齐调用方签名，训练反向不使用 |

## 2. 文件清单

```
kernels/relugrad_batchnormgrad/
├── op_host/
│   ├── relugrad_batchnormgrad.cpp        # OpDef 注册 + TilingFunc + InferShape/InferDataType
│   └── relugrad_batchnormgrad_tiling.h   # TilingData 定义
└── op_kernel/
    └── ad_driving_relugrad_batchnormgrad.cpp        # AscendC kernel（reduce / fold / update 三段）
ad_driving/csrc/RelugradBatchnormgrad.cpp # aclnn 包装（EXEC_NPU_CMD）
ad_driving/ops/relugrad_batchnormgrad.py# torch.autograd.Function + 点云 3D/4D 自适应
tests/torch/test_relugrad_batchnormgrad.py# torch golden 对拍
```

`include/csrc/functions.h`、`ad_driving/csrc/pybind.cpp`、`ad_driving/ops/__init__.py`、
`ad_driving/__init__.py` 已登记新算子；`kernels/CMakeLists.txt` 自动扫描，无需改动。

## 3. Kernel 设计

数据视图 `[aDim, cDim, bDim]`，`(a, c, b)` 的 GM 偏移 `= (a*C + c)*B + b`。

### 3.1 三段式（两遍计算）

| 段 | 内容 | 访存 |
|---|---|---|
| ① reduce | 每核处理若干 `(channel, part)` 任务：`masked = grad*(relu>0)`，`Σ masked`、`Σ masked*(x-mean)*rstd` 就地累加到 tile 形累加器，末尾 `ReduceSum` 成 2 个标量写 workspace | 读 grad/relu/x = 3N |
| ② fold | `splitCore>1` 时 `SyncAll()` 后各核协作把 `C*splitCore` 个局部和折叠为每通道 2 个总数并写回 workspace，再 `SyncAll()`；`splitCore==1` 时通道不跨核，各核只折叠自己的通道，**无屏障** | ~C·S·8·4 B |
| ③ update | 重新读 grad/relu/x 计算 `dx`；持有 `part0` 的核批量输出 `dweight/dbias` | 读 3N + 写 1N |

合计 7N，与方案 §1 的 8N→7N 估算一致。

### 3.2 通道拆分与负载均衡

- 通道内按元素序均分成 `splitCore` 份，任务 `taskIdx = channel*splitCore + part`，按连续区间分核。
- `splitCore` 取「使 `C*splitCore` 被核数整除的最小值」（`coreNum / gcd(C, coreNum)`），但当每核任务数
  超过 32 或每份元素数 < 256 时退化为 1（避免任务切换开销压过均衡收益；`C ≥ coreNum` 时 `split=1`
  的负载偏差本身 ≤ 数个百分点）。
- 若最终 `splitCore == 1`，则完全不使用 `SyncAll`，代价最低。

### 3.3 精度要点

- `Σ masked*(x-mean)` 在部分和落盘前乘 `rstd`，保证 `dweight` 与 golden 一致；
- 每个 tile 先按元素累加到 tile 形累加器（逐 lane 归约），再做一次 `ReduceSum`，等价两级树形归约，
  显著优于逐元素串行累加；
- 各通道归约顺序固定（part 0..S-1 顺序求和），结果确定性。
- 尾块补零：`DataCopyPad` 的 `rightPadding` 只补到 32B（硬件限制 ≤32B），32B 以上由 32B 对齐的
  `Duplicate` 补零，保证 `Compares/Select` 的 64 元素 calCount 内全部是有效数据或 0。

### 3.3.1 已修复问题：`rightPadding` 超过 32 字节导致设备异常

首轮 NPU 验证报 `device error type 3, error code 507035`（之后所有 H2D/D2H 全部失败），
根因是 `DataCopyPadExtParams.rightPadding` **所占字节数不得超过 32 字节**（CANN API 约束）。
初版按"补到 64 元素对齐"设置 `rightPadding = alignedLen - len`，在 `bDim=16` 时等于 48 元素
= 192 字节，直接触发硬件异常；`bDim=64`（padding=0）的用例则正常，正好复现了"部分 shape 过、
部分 shape 崩"的现象。修复后 `rightPadding ≤ 8 元素（32B）`。

### 3.4 同步

| 位置 | 机制 |
|---|---|
| GM→UB / UB→GM 与计算 | `TQue` 的 `AllocTensor/EnQue/DeQue/FreeTensor` 隐式同步 |
| 相邻 vector 依赖 | `PipeBarrier<PIPE_V>()`（与 ops-nn `batch_norm_grad_v3` 同款） |
| V→S（读 `ReduceSum` 结果） | `SetFlag/WaitFlag<HardEvent::V_S>` |
| S→MTE3 / MTE3→S / MTE3→V / MTE2→S | 对应 `HardEvent` 一次性 Set+Wait |
| 核间局部和可见性 | `PipeBarrier<PIPE_ALL>() + SyncAll() + PipeBarrier<PIPE_ALL>()`，且 **所有核同分支同次数** |

`splitCore == 1` 时不出现 `SyncAll`，因此不存在分支不对称导致的死等。

### 3.5 Buffer 预算

**route 0/1/2**：UB 提交约 11 个 tile（3 个输入 queue × 2 + 输出 queue + tmp/accDy/accXhat/reduceWork）
加约 16 KB 固定 buffer（param/total/red/partial/scalar/mask），
`tileElems` 由 host 按 `(UB_SIZE - 26KB) / 44.125B` 反算并 64 元素对齐（512~8192）。
192 KB UB 下：旧实现 3200 → 新实现 **3840（+20%）**。

**route 3（UCache）**：`tileElems = (UB_SIZE - 8KB固定 - 8KB余量 - cacheBytes) / 48.125B`，
其中 `cacheBytes = (m+64) × 4 × (1 或 2)`（cache1 只存 dyhat，cache2 再存 xmu）。
192 KB UB 下的实测预算：m=15360 → cache 120KB + tile 4.5KB；m=26880(cache1) → 105KB + 5.75KB；
m=960 → 8KB + 13.75KB，均有余量（详见 `test/性能/优化/verify_bngr_full_model.py`）。

workspace（用户区，float）：
```
[partials: totalTasks*8 | usedCores*2C]  [totals: 2*C]  [mask: tasks*tiles*slot]
```
- route 0/1：partials + totals + mask；
- route 2：usedCores*2C + mask；
- route 3：**0**（无 workspace、无 SyncAll）；
- mask 区按 shape 计算，最大 27.5 MB（`img_28x256x128x240`）。

host 侧已叠加 `GetLibApiWorkSpaceSize()`。

### 3.6 性能优化（2026-11，对应 `优化1.md` P0）

旧实现的根本问题是 **tile 被“一行”卡死**：`len = min(bDim - bOffset, ..., tileLen)`，
每行末尾就换 tile，小 `bDim`（点云 48、图像 384/480/950/1536/1920）时单次 DMA 只有
192 B ~ 7.7 KB，MTE2 指令开销压过搬运本身（实测点云 0.14 TB/s、200 µs/M）。

现在按 shape 自动路由三条模板（`route` 字段，host 决定，运行期单分支）：

| route | 条件 | 搬运形态 | 适用 |
|---|---|---|---|
| 0 | `BNGR_ROUTE=0` 强制 | 单行 tile（旧行为） | A/B 对照/回退 |
| 1 | 默认（m 大 / cache 放不下） | **行优先 2D 跨行 tile**：`rows = tileElems/alignUp(bDim,8)`，一次 `DataCopyPad` 搬 `rows` 行（`blockCount=rows, blockLen=bDim*4, srcStride=(C*bDim-bDim)*4`）；`bDim > tileElems` 时退化为行内切 tile | 46 个图像 shape |
| 2 | `bDim ≤ 256 && bDim%8==0 && C ≤ 128 && C*bDim ≤ tileElems && bDim*255 ≥ tileElems && aDim ≥ 核数` | **按 a 行连续切核**：每核一段连续 `[rows, C, bDim]`，1D 搬运 `rows*C*bDim` 个连续元素（点云 2 行 = 3072 元素 = 12 KB）；UB 内按位置累加，末尾 `ReduceSum(AR)` 按 `[rows*C, bDim]` 行归约（行数 ≤255），再 `SyncAll` 合并每核通道局部和 | 7 个点云 shape |
| 3 | `bDim%8==0 && C ≥ 核数 && (m+64) 的 cache 能放进 UB` | **逐通道 UCache**：每核负责一段连续通道；pass1 读 dy/y/x 并把 dyhat（+xmu）写 UB cache；pass2 不再读 GM（cache2=4N），或只读 x（cache1=5N）；无 workspace、无 SyncAll | 25 个 shape（m=768~30720） |

route 1 的关键点（数学不变，只改搬运与 tile 形状）：

- 累加器 `accDy/accXhat` 长度提升到 `tileElems`，每个 tile 统一按 `cnt=alignUp(rows*rowStride,64)` 累加；
  位置累加与 n 无关，末尾一次 `ReduceSum` 即为整通道和；
- 首/尾非整行仍单独处理，`ZeroRowsTail` 负责把每行 gap 与 `[rows*rowStride, cnt)` 补零，
  保证 `Compares/Select` 的 64 元素 calCount 内无脏数据；
- `rightPadding` 仍 ≤ 8 个 float（32 B），沿用“32B 以上由 Duplicate 补零”的既有约束。

route 2 的关键点：

- 位置累加器语义为 `[rows, C, bDim]`，末尾 `ReduceSum<float, Pattern::Reduce::AR, true>` 一次得到
  `rows*C` 个部分和（每通道按行再标量合并）；前置条件 `bDim*255 ≥ tileElems` 保证 `rows*C ≤ 255`；
- 跨核只引入 **1 次 `SyncAll`**：各核把 `[a1(C), a2(C)]` 写 workspace（`usedCores*2*C` float），
  屏障后每核读回全部局部和并顺序合并，结果确定性；
- `dweight/dbias` 按通道切片由各核写，`dx` 仍用“A*masked + B + C*x”的逐通道系数模板整块计算。

A/B 与回退：`BNGR_ROUTE=0/1/2/3`、`BNGR_CACHE=0/1/2`、`BNGR_MASK=0/1/2` 可强制指定（默认 auto），
无需改代码重新出包；route3 前置不满足时自动回退 route1/2。

`BNGR_MASK` 语义（host 在 tiling 阶段读取）：

| 取值 | route1（图像，2D tile） | route2（点云，连续切核） |
|---|---|---|
| 0 | 不落 mask | 不落 mask |
| 1 / auto | **落 mask（默认）** | 不落 mask |
| 2 | 落 mask | 落 mask（实验，需单独验收） |

route2 默认不落 mask 的原因：点云路径本来就是整段连续 DMA（已经是带宽上限），
mask 只省 `relu` 的 1/14 流量（约 0.6 ms / 全量），但 pass2 每个 tile 都要多一次
1bit mask 回读 + 一次 `V_MTE2` 缓冲保序，实测收益会被抵消；因此默认只在 route1 落 mask。

route 1 的预期单次搬运（192 KB UB，`tileElems=3840`）：

| bDim (H×W) | 旧 DMA/次 | 新 rows/tile | 新 DMA/次 |
|---|---|---|---|
| 384 | 1.5 KB | 10 | 15.0 KB |
| 480 | 1.9 KB | 8 | 15.0 KB |
| 950 | 3.8 KB | 4 | 14.9 KB（行内 1D ×4，`bDim%8≠0`） |
| 1536 | 6.1 KB | 2 | 12.0 KB |
| 1920 | 7.7 KB | 2 | 15.0 KB |
| 3750 | 15.0 KB | 1 | 14.7 KB（不变） |
| ≥ 6144 | 15.0 KB（行内切） | 1（行内切） | 15.0 KB（tile 变大，调用次数 -17%） |

### 3.7 第二轮全面优化（2026-11-26）

在 route1/2 的基础上再叠加三项，目标是把 7N 降到 4N/5N/6.25N：

| 优化 | 机制 | 覆盖 | 访存 |
|---|---|---|---|
| **mask 落盘** | pass1 把 `Compare` 的 1bit mask 按 tile 槽位写 workspace；pass2 读 mask，**不再读 y**，也去掉 pass2 的 `Compare` | route1（46 shape / 535 链）；route2 需 `BNGR_MASK=2` | 7N → **6.25N** |
| **UCache（route3）** | 逐通道：pass1 把 `dyhat`（cache2 再存 `xmu`）留在 UB；pass2 零 GM 读（cache2）或只读 x（cache1）；无 workspace/SyncAll | 25 shape / 724 链（m≤30K） | 7N → **4N/5N** |
| **输出双缓冲** | route3 的 `outDx2_` depth=2，UB→GM 与下一 tile 计算重叠 | route3 | — |

预期（基于 2026-11-26 profiling 159.684 ms 的逐 shape 模型）：

| 方案 | 乐观（时间∝流量） | 保守（仅 MTE2 忙碌部分随流量下降） |
|---|---:|---:|
| 仅 mask（route1） | 142.6 ms | 144.7 ms |
| 仅 UCache | 145.8 ms | 151.1 ms |
| **mask（route1）+ UCache** | **~134.0 ms** | **~139.6 ms** |
| 再加上 route2 mask（`BNGR_MASK=2`） | ~133.4 ms | ~139.1 ms |

mask 槽位规则：`slotFloats = align32(tileElems/8)/4`，每个 tile 一个槽位；
route1 用 `(taskIdx, tileOrdinal)`，route2 用 `(blockIdx, tileOrdinal)`。
host 用与 kernel 完全相同的 tile 枚举（含 split 分段起点）算出每任务/每核最大 tile 数，保证不越界。

route1 的 mask 在 pass2 由 `LoadMaskTile` 回读，`maskT_` 逐 tile 复用，所以每次回读前
必须 `V_MTE2` 保序（上一 tile 的 `Select` 读完才能覆盖该 UB 缓冲），否则 dx 会局部出错。

### 3.8 RegBase（950 默认启用）

`op_kernel/relugrad_batchnormgrad_regbase.h` 用 `RegTensor/MaskReg/__VEC_SCOPE__/LoadAlign/StoreAlign`
重写“单 tile 的向量计算链”（Compare→Select→Adds→Mul→Add），GM 搬运、tile 切分、cache/mask
布局与 MemBase 完全一致，fp32 下逐位对齐。仅替换计算，不减少 GM 流量，因此收益集中在
route3（小 tile 多）和小 shape 的核内效率；预计 1~3 ms。

**默认启用**：`__CCE_AICORE__ == 310`（Ascend 950 / DAV_3510）时自动包含该头文件并走 RegBase；
910b 等非 arch35 仍走 MemBase。无需改 CMakeLists。

- route3（无 mask 落盘）自动走 RegBase；
- route1 在 `BNGR_MASK=0`（不落 mask）时走 RegBase；默认 mask 落盘路径仍走 MemBase
  （mask 需要把 MaskReg 打包成 1bit/元素，当前未接入 RegBase）；
- route2（连续切核）本轮仍是 MemBase（其计算链是整块 Mul/Add，尚未接 RegBase）；
- 如需临时回退到 MemBase，编译时加 `-DBNGR_DISABLE_REGBASE` 即可（宏默认不定义）。


## 4. 编译

```bash
cd AscendDrivingTurbo

# Ascend 950（目标平台）
cmake -B build -DBUILD_STAGE=0 -DUSE_ARCH35=ON
cmake --build build
cmake -B build -DBUILD_STAGE=1 -DUSE_ARCH35=ON
cmake --build build
cmake -B build -DBUILD_STAGE=2
cmake --build build

# 910B 兼容路径：同上但去掉 -DUSE_ARCH35=ON，并加 -DASCEND_COMPUTE_UNIT=910b
```

## 5. 验证（在 NPU 环境执行）

```bash
# 1) 单算子 UT（torch golden 对拍，含边界/点云/C<核数 场景）
cd tests/torch
python test_relugrad_batchnormgrad.py

# 设备异常会污染整个进程：用 BNGR_SHAPE 单用例隔离定位（先跑曾经崩掉的 bDim=16 场景）
BNGR_SHAPE=2,256,4,4 python3 test_relugrad_batchnormgrad.py TestRelugradBatchnormgrad.test_relugrad_batchnormgrad_shapes
BNGR_SHAPE=2,48,5,3   python3 test_relugrad_batchnormgrad.py TestRelugradBatchnormgrad.test_relugrad_batchnormgrad_shapes
```

> golden 统一在 **CPU/float64** 上算（`transfer_to_npu` 会把 `double` 降级为 float，必须在 `.cpu()` 之后转 dtype）；
> 每个用例在 `torch.npu.synchronize()` 后才比对，异常能精确归因到 shape。

```bash
# 2) 用 golden 目录的对拍模板跑全量真实 shape
python check_npu_template.py \
    --op ad_driving.ops.relugrad_batchnormgrad:relugrad_batchnormgrad \
    --device npu:0 --cases small
python check_npu_template.py \
    --op ad_driving.ops.relugrad_batchnormgrad:relugrad_batchnormgrad \
    --device npu:0 --cases all --max-elems 200000000
```

容差（与 golden 目录一致）：`dx` rtol/atol = 1e-4/1e-4；`dweight/dbias` 建议 1e-3/1e-2
（fp32 大归约噪声，golden 报告实测可达 2.2e-2）。

## 6. 已知风险与排查顺序

| 风险 | 现象 | 定位手段 |
|---|---|---|
| `DataCopyPad` 的 `leftPadding/rightPadding` **所占字节数不得超过 32B** | 超过即触发硬件异常：`device error type 3, error code 507035`，且**之后所有 H2D/D2H 都失败**（设备进入异常态） | **已修复**：`rightPadding` 只补到 32B（≤8 个 float），32B 以上的尾部改由 32B 对齐的 `Duplicate` 补零（`ZeroRowsTail` / `ZeroContigTail`）。这是 `bDim` 非 64 对齐（如 `bDim=16/15/48`）时的必踩点 |
| `SyncAll` 与 tiling 分核不一致 | 挂死（部分核不到齐） | route 0/1：`splitCore>1` 时所有核都执行 SyncAll，`totalTasks==0`/`cDim==0` 统一早退；route 2：host 固定 `blockDim=AIV 核数`，每核恰好 1 次 SyncAll（`rows==0` 的核也进入），前置不满足时 host/kernel 双重回退 route 1 |
| `Compares` count 未 256B 对齐 | 尾块结果异常或异常中断 | `cnt = alignUp(rows*rowStride, 64)` / `alignUp(len, 64)`，且 `cnt ≤ tileCount ≤ tileElems`；CPU 模型已逐 shape 断言 |
| 950 上 V→V RAW | 偶发结果错误 | 相邻 vector 依赖已统一 `PipeBarrier<PIPE_V>`；若仍出现，改 `LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>()`（arch35 regbase 方式）或 regbase 重写 |
| `ReduceSum` 大 count / AR 归约 | 结果偏小/异常 | 1D `ReduceSum` 的 `reduceWorkT_` 与 src 同 size；route 2 的 `ReduceSum(AR)` 用同 buffer 的 `uint8` 视图作 tmp（与 `batchnorm_addrelu` 一致），`srcShape[1]=bDim` 已 32B 对齐 |
| dweight/dbias 精度 | 与 fp64 golden 差 1e-3~1e-2 | 属 fp32 大归约噪声，按 §5 放宽容差或与 fp64 golden 比较 |
| mask 落盘槽位错位 | 结果错乱/越界 | host 的 tile 枚举必须与 kernel 完全一致（含 split 分段起点）：用 `CountRoute1TilesRange` 按每个 part 的真实 `[begin,end)` 计算，`maskTiles` 取所有 part 最大值；route2 用 `ceil(ceil(aDim/blocks)/ctgRows)` 且按 `blockIdx` 分槽（已用 CPU 模型逐 shape 断言无越界/无别名） |
| mask UB 缓冲复用（V→MTE2） | **dx 局部出错**（部分元素超差，肉眼像“随机”） | pass2 的 `maskT_` 逐 tile 复用：`LoadMaskTile` 的 MTE2 必须等上一 tile 的 `Select`(V) 读完再覆盖，已加 `SyncEvent<HardEvent::V_MTE2>()`；新增多 tile 的 route1 用例（`(16,32,30,32)`）覆盖该路径 |
| route 3 cache 越界 | UB 越界/结果错 | cache 大小 = `(m+64)*4*(1或2)`；host 按 `8KB固定+8KB余量` 反算 tile；route3 不分配 red/partial/total；模型已断言 `pos+cnt ≤ cacheElems` |
| RegBase 编译/精度 | 编译失败或数值差异 | 950（`__CCE_AICORE__==310`）默认启用；如编译失败，编译时加 `-DBNGR_DISABLE_REGBASE` 回退 MemBase；开启后先做 fp32 bit-exact A/B；只替换单 tile 计算链，不改 GM 流量与 tiling |
| 点云 3D/4D 不一致 | shape 校验失败 | Python 包装层已自动 unsqueeze/squeeze |
