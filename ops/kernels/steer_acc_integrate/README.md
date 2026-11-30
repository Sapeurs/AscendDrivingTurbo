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
- **等价变换**：每 batch 预计算「段起始状态表」，每个时间点按其唯一所属段 O(1) 计算；等价于源实现的
  O(seg) 掩码累加。
- **同步**：`SetValue(S) → DataCopyPad(MTE3)` 用 `SetFlag/WaitFlag<HardEvent::S_MTE3>`，
  `DataCopyPad → 下一 batch SetValue` 用 `SetFlag/WaitFlag<HardEvent::MTE3_S>`；不使用 `PipeBarrier<PIPE_ALL>`。
- **设备数学**：device 无 libc `sin/cos/tan`，自带 Cody-Waite 约减 + Taylor 多项式。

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

- 任务维度：`B×N` 扁平索引；`usedCores = min(AIV核数, totalElems/4)`，任务连续均分，`tail` 余数前置。
- UB：状态表 `6*seg` float + 输出 `2N` + `v` + `mask`；输入经 GM 标量读取，无输入 UB。

## Golden / 测试

- 参考实现：`tests/torch/test_steer_acc_integrate.py` 内 `golden_steer_acc_integrate`（FP64 CPU，逐行等价源实现）。
- 单测：`tests/torch/test_steer_acc_integrate.py`（`TestSteerAccIntegrate`）。
