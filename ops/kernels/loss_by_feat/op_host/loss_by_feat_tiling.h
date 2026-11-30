/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * loss_by_feat v1 (vector-only data plane) tiling data.
 */
#ifndef LOSS_BY_FEAT_TILING_H
#define LOSS_BY_FEAT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LossByFeatTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch)
TILING_DATA_FIELD_DEF(uint32_t, numPriors)
TILING_DATA_FIELD_DEF(uint32_t, maxGt)
TILING_DATA_FIELD_DEF(uint32_t, maxIgn)
TILING_DATA_FIELD_DEF(uint32_t, pcChunk)   // priors per UB chunk (multiple of 8)
TILING_DATA_FIELD_DEF(uint32_t, nChunks)   // ceil(numPriors / pcChunk)
TILING_DATA_FIELD_DEF(uint32_t, gmRowStride) // numPriors padded up to pcChunk
TILING_DATA_FIELD_DEF(float, infCost)
TILING_DATA_FIELD_DEF(float, iouEps)
TILING_DATA_FIELD_DEF(float, centerRadius)
TILING_DATA_FIELD_DEF(float, clsWeight)
TILING_DATA_FIELD_DEF(float, iouWeight)
TILING_DATA_FIELD_DEF(float, logClamp)
TILING_DATA_FIELD_DEF(float, infPad)       // cost added for invalid (padded) gt
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingLossByFeat, LossByFeatTilingData)
} // namespace optiling

#endif // LOSS_BY_FEAT_TILING_H
