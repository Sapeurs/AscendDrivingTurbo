# AdDrivingDiffGiouRotation（旋转框 GIoU 回归损失融合算子）

## 来源

PnC / futr3d 训练侧旋转框 GIoU 回归损失（e2e 检测头 `rotate_iou_loss.py::diff_giou_rotation` + mmcv
`mmcv/ops/diff_iou_rotated.py` 的几何链）。原链路每个调用含大量 eager 小算子 + 1 个原生排序核：

| 原链构成 | 说明 |
|---|---|
| `box2corners`（bmm 旋转） | 2 次 |
| `oriented_box_intersection_2d`：`box_intersection`（16 路求交，`[B,N,4,4,2]`）/ `box_in_box` / `build_vertices`（`[B,N,24,2]`）/ `sort_indices`（**`DiffIouRotatedSortVertices` 原生核**）/ `calculate_area`（鞋带） | 主体 |
| max/min 外接框 + GIoU（BEV / 3D） | 收尾 |

profiling 归因（stack，8 次调用/段）：**7,624 行/rank**，device_self 4.79 ms/rank；
特征 kernel：`DiffIouRotatedSortVertices` 8 次/段、`aclnnSub`（顶点归一化）8、`aclnnGather`（取排序顶点）8、
`aclnnScatterAdd`（顶点累加）8、`aclnnInplaceZero` 8。**收益在 host 派发**（模块 host:device ≈ 60:1）。

融合后：以上全部折叠进 **1 个 AIV kernel**，`SortVertices` 由 kernel 内的极角插入排序替代。

## 接口

```python
from ad_driving.ops import diff_giou_rotation, rotated_iou_loss

giou = diff_giou_rotation(pred, target, mode="3D", eps=1e-6, gt_swap_xy=True)   # [..] / [N] / [B,N]
loss = rotated_iou_loss(pred, target, weight=None, reduction="none", avg_factor=None,
                        mode="3D", eps=1e-6)                                   # 1 - giou，weight/reduction 语义同 mmcv
```

| 方向 | 名称 | 形状 / 类型 | 说明 |
|---|---|---|---|
| 入 | `pred` | `(..., 7)` FP32 | 布局 `x, y, z, l, w, h, yaw` |
| 入 | `target` | `(..., 7)` FP32 | 布局 **`y, x, z, l, w, h, yaw`**（源码约定；`gt_swap_xy=0` 时按 `x, y, ...`） |
| 出 | `giou` | `(...)` FP32 | `loss = 1 - giou`；BEV 面积外包 / 3D 体积外包两支 |
| 属性 | `mode` | int64 | 0 = `'3D'`（默认，含 z 向重叠），1 = `'BEV'` |
| 属性 | `eps` | float | GIoU 平滑项，**必须 > 0**（否则退化输入除零） |
| 属性 | `gt_swap_xy` | int64 | 1 = target 2D 取列 `[1,0,3,4,6]`（默认，与源码一致） |

- OpType：`AdDrivingDiffGiouRotation`；kernel 文件 / 入口：`ad_driving_diff_giou_rotation`；aclnn：`aclnnAdDrivingDiffGiouRotation`
- 支持 `[N,7]`（模型真实调用形态）与 `[B,N,7]`；`M = prod(shape[:-1])` 为运行期值
- 反向：`DiffGiouRotationFunction` 采用**前向融合 + 反向 eager 双轨**（反向用 `diff_giou_rotation_eager` 重算，
  与 mmcv 语义等价；不含 Grad kernel）

## 实现要点

- **单 kernel、纯标量几何**：角点 → 16 路线段求交 → 角点包含 → 24 候选顶点 → 质心归一化极角排序 →
  鞋带面积 → GIoU；仅 `sin/cos` 走 vector（`Sin`/`Cos`）。
- **与 mmcv 逐行对齐**：严格不等式求交掩码（`t,u ∈ (0,1)`）、坐标用 `num + 1e-8`、角点包含容差 `±1e-6`、
  `abs` 承环向/起点旋转；**不截断顶点**（mmcv 原生核固定 9 槽，`num_valid > 8` 时会丢闭合边）。
- **同步**：`SyncEvent<HardEvent>`（`FetchEventID` + `SetFlag/WaitFlag`）四处 ——
  `MTE2_S`（搬入→标量读）、`S_V`（标量写 alpha→Sin/Cos）、`V_S`（Sin/Cos→标量读）、
  `S_MTE3`（标量写 out→搬出）；不使用全局屏障。
- **命名**：AD 域融合算子按 `NAMING.md` 冠 `AdDriving` 前缀（仅 OpType / kernel 文件 / 入口 / aclnn + `opFile.value`）。

## Tiling 策略

| 项 | 取值 |
|---|---|
| 任务单位 | 一对框（pair），`M = prod(shape[:-1])` |
| 多核 | `usedCore = min(AIV 核数, M)`；余数前 `rem` 核各多 1 个 pair |
| UB | 144 B/pair（2 进 1 出双缓冲 + 3 个标量 TBuf），预留 64 KB |
| tile | `tilePairs` 向下 8 对齐，受 `M` 与 `DataCopy` blockLen(uint16) 双约束（≤2340） |
| 分支 | `mode` 3D/BEV、`gt_swap_xy` 列序、尾 tile、`num_valid==0`、`M==0`（不下发） |

## 文件清单

```
ops/kernels/diff_giou_rotation/
├── README.md                                   # 本文件
├── op_host/
│   ├── diff_giou_rotation.cpp                  # OpDef 注册 + Tiling + InferShape/InferDataType
│   └── diff_giou_rotation_tiling.h             # DiffGiouRotationTilingData
└── op_kernel/
    └── ad_driving_diff_giou_rotation.cpp       # Kernel + extern "C" 入口（同名）

ops/ad_driving/csrc/DiffGiouRotation.cpp        # npu_diff_giou_rotation（EXEC_NPU_CMD）
ops/ad_driving/ops/diff_giou_rotation.py        # autograd 封装 + rotated_iou_loss
ops/ad_driving/ops/diff_giou_rotation_eager.py  # 反向重算 / 对拍用的纯 PyTorch 参考
ops/tests/torch/test_diff_giou_rotation.py      # 精度 + 性能一体化用例
```

## 验证状态（A5 实机 PASS）

| 项 | 结果 |
|---|---|
| 精度 | 16 项 PASS：形状矩阵（`1x116`/`1x522`/1x1024/1153 与 `[B,N,7]`）、10 个几何退化、golden 对拍、eps、确定性、sin/cos 网格、空张量、反向梯度、参数校验；worst `max|Δ| = 6.21e-05`（预算 `2e-4`） |
| 性能（单次 Level1 profiling） | device 单 kernel `AdDrivingDiffGiouRotation`：`1x116` **7.97 µs** / `1x522` **19.86 µs**（平均 13.91 µs），Block 64，`aiv_scalar_ratio` 0.84–0.95 |
| host 派发 | 每次调用本算子 `aclnn` launch **1 次**（+ `GetWorkspaceSize` 1 次），host 调用 8.05 次/调用，无 eager 链 |
| 对比融合前 | device **↓43×**（599 → 13.91 µs/调用）、host 行数 **↓118×**（953 → 8.05）、kernel launch **↓373×**（373 → 1）、wall **≈64×**（4.2 ms → 65.7 µs，同机等价参考链） |
| 输出形状/类型 | `[N]` / `[B,N]` FP32；`M==0` 不下发计算 |

## 编译 / 运行

```bash
# 编译（仓根 ops/）
cmake -B build -DBUILD_STAGE=0 -DUSE_ARCH35=ON -DASCEND_COMPUTE_UNIT=ascend950 && cmake --build build
cmake -B build -DBUILD_STAGE=1 -DUSE_ARCH35=ON -DASCEND_COMPUTE_UNIT=ascend950 && cmake --build build
cmake -B build -DBUILD_STAGE=2 && cmake --build build

# 测试（精度 + 性能；--no-perf 只跑精度，--bench-only 只跑性能表，--profile 追加 profiler）
cd ops/tests/torch && python3 test_diff_giou_rotation.py
```

## 约束与已知取舍

- 仅 FP32（OpDef 只注册 `DT_FLOAT`）；`eps` 必须 > 0。
- 反向不走 kernel（前向融合 + 反向 eager 双轨），训练 step 中调用次数少（≈2 次/step），可接受。
- 近重合框（`num_valid > 8`）按完整多边形计算，属有意差异（mmcv 9 槽截断会算错面积）。
