# max_freespace_cal 算子（OpType：`AdDrivingMaxFreespaceCal`）

最大可行驶区域（freespace region）权重计算算子：给定语义分割类别图 `gt`，提取 freespace
主连通域（4-连通行程 CCL），输出主域掩码/权重图，用于替换 `ca_opx` 的
`max_freespace_region_weights_batched_torch_impl` eager 逐算子实现（消除逐像素标量
扫描与大量 aten 派发）。

## 语义

输入：

| 名称 | 形状 | dtype | 说明 |
|---|---|---|---|
| `gt` | `[B, H, W]` | INT32 | 语义类别 id 图（freespace=fs id） |
| `classIds` | `[8]` | INT32 | 类别映射（fs,veh,vru,wall,column,curb,obstruction,unk） |
| `classWeights` | `[9]` | FLOAT32 | 类别权重（fs..curb,obstruction,unk,other） |

输出：

| 名称 | 形状 | dtype |
|---|---|---|
| `gtOut` | `[B, H, W]` | INT32 |
| `weights` | `[B, H, W]` | FLOAT32 |

属性：`dilate_size`（膨胀核边长，默认 3）、`fill_mode`（0=全图填洞 / 1=bbox 填洞）。

## 实现要点

- **K0 行程编码（向量化，P0-1）**：整数域指示量（`|gt-fs| -> min(…,1) -> 1-|·|`，
  不使用 Compare/Select）+ 每 8 像素块求和（`ReduceDataBlock<SUM>`），仅"混合块/行尾"
  才逐像素标量；行内 run 与上一行 run 做 4-连通 union（恒取较小标签）。
- **K1 主域选择**：路径压缩 + 计数累加 + argmax（平票取最小标签）+ bbox/reject
  （`3*(x1-x0) < W && 3*(y1-y0) < H` 判 rejected）。
- **里程碑（编译期 OP_STAGE / OP_DUMP_MODE）**：M1 占位 → M2 CCL 主域（当前）→
  M3 背景填洞 → M4 膨胀 + gt 修补 + 权重。dumpMode=2 时 `weights` 输出 comp 掩码，
  供 `check_mask.py --stage 2` 逐位比对；正式验收必须置 0。
- **A/B 开关**：`MFC_ENABLE_VEC_K0`（K0 向量路径）、`MFC_BAND_SPLIT`（行带分核，
  默认关闭）、`MFC_ENABLE_SIMT_K0`（SIMT S1，默认关闭）。默认构建保持已验证基线。
- **行带模式（P0-3，默认关闭）**：`BlockDim = B*bands`，三阶段 + 2 处 `SyncAll`，
  跨核 `GlobalTensor::SetValue` 写 DCache 后用 `DataCacheCleanAndInvalid` 刷整块；
  band meta / bandRunCap 均按 64B（cache line）隔离防跨核覆盖。
- **SIMT S1（默认关闭）**：每线程一行 + 每行独占 run 槽（`rowRunCap=ceil(W/2)+2`），
  免原子/免前缀和，见 `docs/simt_k0_design.md` / `docs/simt_s1_plan.md`。

## 目录与命名（遵循仓内 NAMING.md / steer_acc_integrate 先例）

| 层 | 名称 |
|---|---|
| 算子目录 | `kernels/max_freespace_cal/` |
| Host | `op_host/max_freespace_cal.cpp` + `op_host/max_freespace_cal_tiling.h` |
| Kernel 文件 / 入口 | `op_kernel/ad_driving_max_freespace_cal.cpp` → `void ad_driving_max_freespace_cal(...)` |
| OpType | `AdDrivingMaxFreespaceCal`（`OP_ADD` / `REGISTER_TILING_DATA_CLASS` / `opFile.value` 一致） |
| aclnn | `aclnnAdDrivingMaxFreespaceCal` |
| TilingData / Kernel 类 / host 函数 | `MaxFreespaceCalTilingData` / `MaxFreespaceCalKernel` / `TilingForMaxFreespaceCal`（不加前缀） |
| CSRC | `ad_driving/csrc/MaxFreespaceCal.cpp` → `npu_max_freespace_cal` |
| Python | `ad_driving/ops/max_freespace_cal.py` → `max_freespace_cal` / `max_freespace_region_weights` |

## Tiling 策略

- 任务维度：`BlockDim = B`（每核一个样本；行带模式为 `B*bands`）。
- workspace（512B 对齐）：`maskfs/maskdil [B*H*W] float`、`runRow/runStart/runEnd/parent/count
  [B*runsCap] int32`、`rowCnt [B*H] int32`、`meta [B*(8+bands*16)] int32`；
  `runsCap = max(bands*bandRunCap, H*rowRunCap)`，行带与 SIMT 两种布局共用。

## Golden / 测试

- 单测：`tests/torch/test_max_freespace_cal.py`（`TestMaxFreespaceCal`）。
  该文件自包含：内联 golden 参考实现（`_golden_reference`）及 golden 中间量 helper，
  覆盖 API 契约 / 里程碑（M1 占位、M2 comp 掩码、M3/M4 常量）/ 边界 / 回退 /
  `stage>=4` 逐位比对。
