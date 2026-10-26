/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef DOT_PROD_WITH_IDX_V3_TILING_H
#define DOT_PROD_WITH_IDX_V3_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
// 任务空间（TilingData 结构 fwd/bwd 共享，各 op 语义独立；单类双注册，v1 先例同款）：
//   fwd/bwd: T = N（task = q，单任务处理单 q 全 h 头）
// 段起止 start/end 不入 TilingData（offsets 值在 device，host 不可读——kernel 内 per-unit DataCopyPad
// 载 2 个 i32 后 UB 读出）；chunkB 为 m 分块（P6 autotune 杠杆，
// host 侧当前固定 16）。
BEGIN_TILING_DATA_DEF(DotProdWithIdxV3TilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)   // 实际启用核数 min(coreNum, max(N, 1))
TILING_DATA_FIELD_DEF(uint64_t, totalUnitNum)  // = N（task = q）
TILING_DATA_FIELD_DEF(uint64_t, avgUnitNum)    // N / usedCoreNum
TILING_DATA_FIELD_DEF(uint64_t, tailUnitNum)   // N % usedCoreNum（前 tail 核各 +1 任务）
TILING_DATA_FIELD_DEF(uint64_t, chunkB)        // m 分块（默认 16，调优杠杆）
TILING_DATA_FIELD_DEF(uint64_t, n)             // N
TILING_DATA_FIELD_DEF(uint64_t, m)
TILING_DATA_FIELD_DEF(uint64_t, h)
TILING_DATA_FIELD_DEF(uint64_t, hdim)          // ∈ {16, 32}（D4，host 已校验）
TILING_DATA_FIELD_DEF(uint64_t, l)
TILING_DATA_FIELD_DEF(uint64_t, nMax)          // 兼容记录（CUDA blockDim 语义），不参与分核（D2）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DotProdWithIdxV3, DotProdWithIdxV3TilingData)
REGISTER_TILING_DATA_CLASS(DotProdWithIdxV3Grad, DotProdWithIdxV3TilingData)
} // namespace optiling
#endif // DOT_PROD_WITH_IDX_V3_TILING_H
