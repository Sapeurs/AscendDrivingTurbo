/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * InterpolationGrad(backward) TilingData — 与 InterpolationTilingData 同构 9 字段 = 7 实 + 2 预留
 * （OD-44; D2 双类分置, bev_pool_v3_grad_tiling.h 先例）。mTotal 回填 Attr m（grad_input 行数,
 * 无法从输入形状推导）兼越界上界（valid 谓词）。
 */
#ifndef INTERPOLATION_GRAD_TILING_H
#define INTERPOLATION_GRAD_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(InterpolationGradTilingData)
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

REGISTER_TILING_DATA_CLASS(InterpolationGrad, InterpolationGradTilingData)
} // namespace optiling
#endif // INTERPOLATION_GRAD_TILING_H
