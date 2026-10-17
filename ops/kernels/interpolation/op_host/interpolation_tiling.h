/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Interpolation(forward) TilingData — 9 字段 = 7 实 + 2 预留（OD-44 字段预留扩展空间纪律,
 * knn_query_tiling.h 同款）。fwd/bwd 双类分置（D2: 避免类名冲突 + 各自演化自由,
 * bev_pool_v3 双头文件先例）。nPerCore/nTail = OD-44 槽位 m_per_core/m_tail
 * （本算子行维 = 查询点 n, 命名 nPerCore 防与源点 m 混淆）。
 */
#ifndef INTERPOLATION_TILING_H
#define INTERPOLATION_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(InterpolationTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, nTotal)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, cTotal)
TILING_DATA_FIELD_DEF(uint64_t, k)
TILING_DATA_FIELD_DEF(uint64_t, nPerCore)
TILING_DATA_FIELD_DEF(uint64_t, nTail)
TILING_DATA_FIELD_DEF(uint64_t, reserve0) // 预留: 策略位（invalid 谓词上界/对拍开关扩展）
TILING_DATA_FIELD_DEF(uint64_t, reserve1) // 预留: chunk/对齐调优字段（T8 消费; 上调 ROW_CHUNK 须按预算公式 4c(5R+1)+8Rk 重核 clamp, design §5.3）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Interpolation, InterpolationTilingData)
} // namespace optiling
#endif // INTERPOLATION_TILING_H
