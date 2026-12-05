# steer_acc_integrate 算子（OpType：`AdDrivingSteerAccIntegrate`）

将 `(steer, acc)` 控制序列按自行车运动学积分为 waypoints 的前向融合算子，用于替换
`sa_predict_npu` 的 eager 逐算子实现（消除单次调用约 400–480 次 aten 派发）。

## 语义

输入：

| 名称 | 形状 | dtype | 说明 |
|---|---|---|---|
| `steer_acc` | `[B, seg, 2]` | FP32 | 通道 0=`steer`（rad），通道 1=`acc` |
| `gt_ts` | `[B, N]` | FP32 | 时间采样点（源模型 `arange(0.1, N*0.1+0.01, 0.1)`） |
| `init_state` | `[B, 4]` | FP32 | `[x, y, heading, v]` |
| `gt_loc`（可选） | `[B, N, 2]` | FP32 | 外点覆盖（`ts_mask==0` 处生效） |

输出：

| 名称 | 形状 | dtype |
|---|---|---|
| `pred_traj` | `[B, N, 2]` | FP32 |
| `v_batch` | `[B, N]` | FP32 |
| `ts_mask` | `[B, N]` | FP32 |

常量（与 `LossSteeringAccCouple.__init__` 一致）：`_eps=1e-4`、`eps=0.1`（`t_list[-1]` 尾）、
`l_whl=3.1`、`spd_min=0`、`spd_max=50`、`dT=0.5`。

## 实现要点

- **单 kernel、前向-only**：默认路径（`argmax → index_select(常量池)`）对 logits 不可微；
  `use_gumbel_softmax=True` 分支需梯度，保留 eager，不替换。
- **向量化实现（N 维数据并行）**：`seg` 段间状态递推仍为 O(seg) 标量（本质串行、seg 很小），
  但输出面沿 N 完全并行：按 `LANE=64`（一个 vector repeat）分块，用 `Gather` 按段号取每点所需的
  状态表 plane；`sin/cos` 用向量化 Cody-Waite 约减 + Taylor 多项式（与标量版同系数）；分支
  （clip、`|rau|>eps` 除法保护、时间掩码）用 `Max/Min` + `Cast(CEIL/FLOOR)` 造 0/1 门而无分支；
  输出 x/y 通过 `Gather` 交织成 `[N,2]` 后一次 `DataCopyPad` 写出。
- **等价变换**：每 batch 预计算「段起始状态表」，每个时间点按其唯一所属段 O(1) 计算；等价于源实现的
  O(seg) 掩码累加。
- **同步**：`V_MTE2`（上一 chunk vector 读完 → 下一 chunk MTE2 覆写输入）、`MTE3_V`（上一 chunk 搬出完成 →
  下一 chunk vector 覆写输出缓冲）、`V_S`（上一 batch Gather 读完状态表 → 下一 batch 标量重写）、
  `S_V`（状态表标量写入 → Gather 读取）、`V_MTE3`（Gather 交织完成 → DataCopyPad 搬出）。
  每核独立处理整 batch，**无跨核 `SyncAll`**。
- **设备数学**：device 无 libc `sin/cos/tan`，自带 Cody-Waite 约减 + Taylor 多项式（标量/向量双版本）。

## 目录与命名（遵循仓内 NAMING.md）

| 层 | 名称 |
|---|---|
| 算子目录 | `kernels/steer_acc_integrate/` |
| Host | `op_host/steer_acc_integrate.cpp` + `op_host/steer_acc_integrate_tiling.h` |
| Kernel 文件 / 入口 | `op_kernel/ad_driving_steer_acc_integrate.cpp` → `void ad_driving_steer_acc_integrate(...)` |
| OpType | `AdDrivingSteerAccIntegrate`（`OP_ADD` / `REGISTER_TILING_DATA_CLASS` / `opFile.value` 一致） |
| aclnn | `aclnnAdDrivingSteerAccIntegrate` |
| TilingData / Kernel 类 / host 函数 | `SteerAccIntegrateTilingData` / `SteerAccIntegrateKernel` / `TilingForSteerAccIntegrate`（不加前缀） |
| CSRC | `ad_driving/csrc/SteerAccIntegrate.cpp` → `npu_steer_acc_integrate` |
| Python | `ad_driving/ops/steer_acc_integrate.py` → `steer_acc_integrate` / `SteerAccIntegrateFunction` |

## Tiling 策略

- 任务维度：按 **batch 粒度**分配核（`usedCoreNum = min(AIV核数, B)`，每个核处理整 batch，
  `elemsPerCore = (B/usedCoreNum)*N`、`tailCore=0`）；`B` 不能被核数整除时回退元素均分。
- UB：状态表 `7*segPad` float（`segPad = align8(seg)`）+ 固定 lane 工作区
  （`ts / work(34 lane) / predCat / predOut / interIdx / off / int`，`LANE=64`）+（可选）`gt_loc` 两张；
  `gt_ts/gt_loc` 经 `DataCopyPad` 搬入 UB，`steer_acc/init_state` 在 O(seg) 递推中按需标量读取。

## Golden / 测试

- 参考实现：`tests/torch/test_steer_acc_integrate.py` 内 `golden_steer_acc_integrate`（FP64 CPU，逐行等价源实现）。
- 单测：`tests/torch/test_steer_acc_integrate.py`（`TestSteerAccIntegrate`）。
