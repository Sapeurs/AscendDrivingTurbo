/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef POS2POSEMB2D_TILING_H
#define POS2POSEMB2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Pos2posemb2dTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalRows);      // M：展平后的位置行数
    TILING_DATA_FIELD_DEF(uint32_t, numPosFeats);    // N：num_pos_feats（偶数）
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);    // 实际启用核数
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);    // 每核行数（ceil(M/usedCoreNum)）
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerChunk);   // 每核内单次 UB 分批的行数
    TILING_DATA_FIELD_DEF(float, lnTemp);            // ln(temperature)，host 算好
    TILING_DATA_FIELD_DEF(float, freqFactor);        // 2.0f / num_pos_feats，host 算好（aicore 内禁止 float/uint 互转）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdDrivingPos2posemb2d, Pos2posemb2dTilingData)
} // namespace optiling
#endif // POS2POSEMB2D_TILING_H
