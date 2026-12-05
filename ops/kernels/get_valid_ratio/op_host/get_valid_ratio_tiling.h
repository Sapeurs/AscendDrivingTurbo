/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * GetValidRatio tiling data:
 *   mask        : (B, H, W) float, 0.0 = valid, 1.0 = invalid/padded
 *   valid_ratio : (B, 2) float,  [valid_ratio_w, valid_ratio_h]
 *
 * Reference semantics (mmdet3d BEVFusionHead._get_valid_ratio):
 *   valid_H = sum_h~mask[:, :, 0]     ratios stacked as [w, h]
 */
#ifndef GET_VALID_RATIO_TILING_H
#define GET_VALID_RATIO_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GetValidRatioTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);   // B
    TILING_DATA_FIELD_DEF(uint32_t, height);       // H
    TILING_DATA_FIELD_DEF(uint32_t, width);        // W
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);  // 实际启用核数 = min(coreNum, B)
    TILING_DATA_FIELD_DEF(uint32_t, blockBatch);   // 非尾核负责的 batch 数
    TILING_DATA_FIELD_DEF(uint32_t, lastBatch);    // 尾核负责的 batch 数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdDrivingGetValidRatio, GetValidRatioTilingData)
} // namespace optiling

#endif // GET_VALID_RATIO_TILING_H
