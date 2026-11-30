# AdDrivingBatchnormAddrelu（BatchNorm 训练态 + Add + ReLU 融合算子）

融合链：`bn3/dsbn → add_relu`（ResNet Bottleneck 出口残差结合），消除中间张量 `y` 的 GM 写 + 读。
数学语义以 `golden/bn_add_relu_golden.py` 为唯一真值，本算子逐项对齐（含 5 路输出与 `out>0` mask 口径）。

## 1. 算子语义

C 为 dim 1，`m = N × H × W`：

```
mu[c]   = (1/m) · Σ x[n,c,h,w]
var[c]  = (1/m) · Σ (x - mu)^2                      # 有偏方差（归一化用）
rstd[c] = 1 / sqrt(var[c] + eps)
out     = relu((x - mu) · rstd · gamma + beta + identity)

running_mean' = (1 - momentum) · running_mean + momentum · mu
running_var'  = (1 - momentum) · running_var  + momentum · var · m/(m-1)
save_mean     = mu,  save_rstd = rstd
```

`m == 1` 时无偏修正分母为 0，按 golden 约定取 `var_unbiased = var`。

| 项 | 内容 |
|---|---|
| 输入（6） | `x`、`identity`：`[N, C, ...]`，fp32，同形；`gamma/beta/running_mean/running_var`：`[C]`，fp32 |
| 输出（5） | `out`（同 x）、`running_mean'`、`running_var'`、`save_mean`、`save_rstd`（均 `[C]`） |
| 属性（2） | `epsilon`（默认 1e-5）、`momentum`（默认 0.1） |
| 分支 | 仅 `add_relu`（本链唯一分支）；训练态专用（eval 不在本期） |

> `running_mean/var` 是 in-out 语义：op 返回更新后的值，模块侧写回 buffer。
> `save_mean/save_rstd` 供反向消费；`out` 兼作反向 mask 源（`out > 0`）。

## 2. 文件清单

```
kernels/batchnorm_addrelu/
├── op_host/
│   ├── batchnorm_addrelu.cpp            # OpDef + TilingFunc + InferShape/InferDataType
│   └── batchnorm_addrelu_tiling.h       # TilingData
├── op_kernel/
│   └── ad_driving_batchnorm_addrelu.cpp            # AscendC kernel（按通道切核 + 统计/应用两段）
└── README.md
ad_driving/csrc/BatchnormAddrelu.cpp    # aclnn 包装（EXEC_NPU_CMD）
ad_driving/ops/batchnorm_addrelu.py     # torch.autograd.Function + 反向复用
tests/torch/test_batchnorm_addrelu.py     # CPU fp64 golden 对拍
```

`include/csrc/functions.h`、`ad_driving/csrc/pybind.cpp`、`ad_driving/ops/__init__.py`、
`ad_driving/__init__.py`、`ad_driving/_C/__init__.pyi` 已登记新算子；
`kernels/CMakeLists.txt` 与 `ad_driving/csrc/CMakeLists.txt` 均为自动扫描，无需改动。

## 3. Kernel 设计

数据视图 `[aDim, cDim, bDim]`，`(n, c, b)` 的 GM 偏移 `= (n*C + c)*B + b`。

### 3.1 按通道切核（无跨核同步）

- 每核负责连续的一段通道 `[c0, c0+cp)`，`cp = cpBase` 或 `cpBase+1`（`cpTail` 个核多 1）。
- 通道之间完全独立 → **不需要 workspace、不需要原子加、不需要 `SyncAll`**，不存在跨核归约同步风险。
- 负载：每核元素数 = `numel / usedCores`，与 C 无关；报告 16 族的 C ∈ {256,512,1024,2048}，
  在 64 核下 `cp ∈ {4,8,16,32}`，天然均衡。

### 3.2 两段计算（x 读两遍，y 不落 GM）

| 段 | 内容 | 访存 |
|---|---|---|
| A 统计 | 以首 tile 均值为平移基准 `ref`，逐 tile/n 累加 `Σ(x-ref)` 与 `Σ(x-ref)²`；`ReduceSum(AR)` 得 `[cp]` 部分和，合成 `mu=ref+Σ(x-ref)/m`、`var=Σ(x-ref)²/m-(Σ(x-ref)/m)²`，写 4 路统计量 | 读 x = 1S |
| B 应用 | `out = relu((x-mu)*(rstd*gamma) + beta + identity)`；保持 golden 的运算顺序（禁止 `x*scale+shift` 改写：零方差/小 beta 下会大幅抵消） | 读 x + identity、写 out = 3S |

合计 4S；相比 `BN(2S/3S) + AddRelu(3S)` 的串联，省掉 `y` 的写 + 读（2S）。

### 3.3 Tiling 与 UB

- `hwTile` 由 host 按 `UB - 40KB` 反算：`hwTile = (ubAvail / (TILE_BUFFER_COUNT*4)) / cg`，
  再向下对齐到 8 float（32B）并截断到 `bDim`（`cg` 为通道分组大小，见 §3.6）。
- `alignedCols = AlignUp(hwTile, 8)`；UB 中每行跨度固定为 `alignedCols`，保证所有向量操作 32B 对齐。
- 单核 tile 布局：`[cg, alignedCols]`；阶段 B 峰值 9 个 tile（inX2+inId2+out2+scale+beta+mu），阶段 A 峰值 7 个（inX2+refMat+accSum+accSq+tmp+reduceTmp）；kernel 按 11 个 tile 分配。
- `ReduceSum` 采用 `Pattern::Reduce::AR`（按行归约），`srcShape={cpg, alignedCols}`，`alignedCols` 必须 32B 对齐。

### 3.4 搬运与尾块

| 场景 | 路径 |
|---|---|
| `len == bDim` 且 `alignedCols == bDim`（整行无 padding） | **合并为一次 1D `DataCopyPad`**：`cpg` 个通道在 GM 上连续，burst = `cpg*bDim*4B`（C=2048/HW=480 时 7.7~61KB） |
| `len % 8 == 0`（16 个真实 shape 的其余情况） | 2D `DataCopyPad`：`blockCount=cpg`，`srcStride=(B-len)*4` 字节，`dstStride=(alignedCols-len)/8` 个 32B 块 |
| `len % 8 != 0`（仅边界 shape，如 HW=35） | 逐行 1D `DataCopyPad` + `rightPadding = AlignUp(len,8)-len`（≤7 float = 28B，满足硬件 ≤32B 约束），其余 gap 由 32B 对齐的 `Duplicate` 清零 |

> 关键约束（来自 `relugrad_batchnormgrad` 的踩坑记录）：`rightPadding` 按**元素数**计，且不得超过 32 字节。

### 3.5 同步

| 位置 | 机制 |
|---|---|
| GM→UB / UB→GM 与计算 | `TQue` 的 `AllocTensor/EnQue/DeQue/FreeTensor` 隐式同步 |
| 相邻 vector 依赖 | `PipeBarrier<PIPE_V>()` |
| V→S（读 `ReduceSum`/累加结果） | `SyncEvent<HardEvent::V_S>()` |
| S→MTE3 / MTE3→V / MTE2→S | 对应 `HardEvent` 一次性 Set+Wait |
| 标量 → 向量（mu/scale/beta 广播） | `PipeBarrier<PIPE_ALL>()` |

### 3.6 通道分组 / L2 / ref 采样（[perf] 第二批，2026-11-26）

针对性能 profiling 暴露的“大 C shape 反而变慢”问题（C=2048 时 4S 有效带宽只有 1.70 TB/s，
而 `mte2` 0.81、`mte3` 0.50），做三项改动，数学语义不变：

| 优化 | 机制 | 覆盖 |
|---|---|---|
| **通道分组 `cg`** | 每核 `cp` 个通道再按 `cg` 分组：2D 拷贝 `blockCount=cp→cg`、`blockLen=hwTile*4B`（C=2048: 384B→1.9KB；C=1024: 800B→3.2KB）；统计累加仍按通道，`ncg>1` 时用标量合并避免 32B 对齐问题 | 大 shape（≥5M 元素），C≥512 |
| **整行合并 1D 拷贝** | `len==bDim` 且无 padding 时，`cg` 个通道在 GM 上连续，合并成一次 1D DMA（C=2048/HW=480: 单次 7.7~61KB） | `bDim` 能被单 tile 覆盖的 shape |
| **ref 小样本 + 阶段 B 倒序** | `ComputeRef` 只读 ≤256 float/通道（1KB）做平移基准；阶段 B 倒序遍历通道组与 HW tile，优先读统计段刚读过的数据，提高 x 二次读的 L2 命中率 | 全部 shape（倒序可关） |

环境变量（host tiling 读取，免重新出包做 A/B）：

| 变量 | 默认 | 语义 |
|---|---|---|
| `BNAR_CG` | 大 shape 4 / 小 shape 不分 | `0`=关闭分组（旧行为）；`>0`=按值 clamp 到 `maxCp` |
| `BNAR_REV` | 1 | `0`=阶段 B 正序（关 L2 倒序） |

预期（对照 2026-11-26 profiling 79.714 ms）：C≥1024 的大 shape 到 ~2.9 TB/s，
加权 **−6~7 ms → ~73 ms**，达到 G1（≤75.945 ms）。实测请在 NPU 环境用
`BnAddRelu/test/性能` 复测（`bash run.sh --analyze-only <prof 目录>`）。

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

# 910B 兼容路径：去掉 -DUSE_ARCH35=ON，并加 -DASCEND_COMPUTE_UNIT=910b
```

本算子未建 `op_host/arch35`、`op_kernel/arch35` 子目录，`USE_ARCH35=ON` 时自动回退到通用源码
（与 `relugrad_batchnormgrad` 相同的路径）。

## 5. 验证（在 NPU 环境执行）

```bash
cd tests/torch

# 默认：L0/L2 边界 + 3 个代表性 shape
python3 test_batchnorm_addrelu.py

# 全量 16 族（含 220M 元素，注意显存/时间）
BNAR_FULL=1 python3 test_batchnorm_addrelu.py

# 单用例隔离（设备异常会污染整个进程）
BNAR_SHAPE=2,256,128,240 python3 test_batchnorm_addrelu.py TestBatchnormAddrelu.test_batchnorm_addrelu_shapes
```

也可以直接接入 `BnAddRelu/golden` 的 harness：

```python
# golden/test/op_adapter.py 的 aclnn 分支指向本算子后
python test/run_cases.py --impl aclnn --lib <libcust_opapi_arch35.so> --device npu --level L1
```

精度口径：

| 输出 | 容差 |
|---|---|
| `out` | `rtol=2^-10, atol=2^-16`（`ops-precision-standard` mixed） |
| 统计量 | `atol=1e-6 + rtol=2^-10·|golden|`（报告 §3.6，`save_rstd` 量级大时靠 rtol） |

## 6. 已知风险与排查顺序

| # | 风险 | 现象 | 排查 |
|---|---|---|---|
| 1 | **属性（epsilon/momentum）是本仓首个带 attr 的算子** | aclnn 生成签名与 `EXEC_NPU_CMD` 参数顺序不匹配 → 编译/链接/下发失败 | 已按本仓 `OpApiCommon` 的 `at::Scalar → aclScalar*` 路径传入（生成式 aclnn 的标量属性签名，参照 `aclnnLeakyRelu` / `aclnnHardtanhBackward`）；attr 位于 inputs 之后、outputs 之前。构建后核对 `aclnn_ad_driving_batchnorm_addrelu.h`：若为 `double epsilon, double momentum`（手写 aclnn 风格，如 `aclnnBatchNorm`），改成直接传 `epsilon/momentum` |
| 2 | `Pattern::Reduce::AR` + 显式 tmp 的签名 | 编译报模板参数不匹配 | 采用 `ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, tmpU8, srcShape, false)`，与 `ops-nn/cla_gate_backward` arch35 用法一致；`srcShape[1]=alignedCols` 已 32B 对齐；若仍需调整，可改 4 参形式（框架自动 tmp） |
| 3 | `Sqrt`/`Div` 在小向量（cpAlign 8~32）上的行为 | 编译/运行异常 | 已避免 `sqrtf`，改用 `Sqrt` + `Duplicate/Div`；如仍异常可改 `Rsqrt` 或标量 `sqrtf` |
| 4 | 2D `DataCopyPad` 的 `dstStride` 单位 | 行错位 / 结果在 HW 非 64 对齐时异常 | 单位是 **32B 块**（`(alignedCols-len)/8`）；先用 `BNAR_SHAPE=2,48,5,3` 单独验证逐行路径 |
| 5 | `rightPadding` 超 32B | `device error ... 507035`，之后 H2D/D2H 全失败 | 本实现已限制 ≤7 float；如改 tile 逻辑需保持 |
| 6 | 950 arch35 路径本仓无先例 | 构建/上板失败 | 先用 `add_example`/`bbox_overlaps` 冒烟 `USE_ARCH35=ON`；本算子与 `relugrad_batchnormgrad` 同源路径 |
| 7 | FP32 统计量累加误差 | `save_rstd` 相对误差偏大（尤其零方差/小 eps） | 已用“首 tile 均值平移”控制小 m/小方差抵消；仍超差时再叠加 Kahan / 两遍统计 |
| 8 | 反向依赖 `aten.native_batch_norm_backward` | 反向报不支持/精度偏差 | 确认 torch_npu 版本注册该算子；必要时改为显式 `aclnnBatchNormBackward` |
| 9 | eval / 其它 epilogue 未实现 | 调用方传 `training=False` 或非 add_relu 分支 | Python 侧显式拒绝（当前签名只有训练态 add_relu） |
| 10 | `m == 0`（空张量） | golden 在该处为 0/0（未定义） | kernel 约定：`save_mean=0`、`save_rstd=1/sqrt(eps)`、running 不变 |

### 6.1 与生成方案（`ascendc/BnAddRelu_融合算子生成方案.md`）的实现偏差

| # | 方案口径 | 实际实现 | 原因 |
|---|----------|----------|------|
| 1 | 统计阶段建议 Welford / 首 tile 均值平移 | 已采用首 tile 均值平移；未上 Welford | 平移已消除小 m/小方差下的 E[x²]-mu² 抵消；Welford 留给极端大均值场景 |
| 2 | 大/中/小三档 tiling | 单一"按通道切核 + HW tile"方案 | 16 族的 C ∈ {256,512,1024,2048} 全部被 64 整除，单一方案已覆盖 |
| 3 | 预留 epilogue 分支与 eval | 只实现 `add_relu` + 训练态 | 本链唯一分支；避免未验证路径进入二进制 |
| 4 | 可选 arch35 子目录 | 未建，通用源码 + `USE_ARCH35=ON` | 与 `relugrad_batchnormgrad` 的既有构建路径一致 |
| 5 | workspace（可选） | 仅保留框架公共 workspace | 按通道切核后无跨核归约，不需要用户 workspace |

## 7. 精度与反向契约

- **mask 唯一口径 `out > 0`**（不是 `y > 0`）：`z = y + identity`，二者不等价（报告 §3.5.2）。
- 反向：`dz = dout * (out > 0)`；`dx/dgamma/dbeta` 走现成 BN 反向；**identity 的梯度 = dz**，
  单点扇出不能漏（否则 1807 个 Add 消费点断梯度）。
- `save_mean/save_rstd` 语义与 `aclnnBatchNorm` 一致，反向直接复用。
- 梯度检查点（checkpoint）重算时前向会再跑一次，统计量按重算输入重新计算（与 PyTorch 语义一致）。
