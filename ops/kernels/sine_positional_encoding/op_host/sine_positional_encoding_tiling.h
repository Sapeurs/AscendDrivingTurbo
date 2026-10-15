/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef SINE_POSITIONAL_ENCODING_TILING_H
#define SINE_POSITIONAL_ENCODING_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SinePositionalEncodingTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);       // B
    TILING_DATA_FIELD_DEF(uint32_t, height);           // H
    TILING_DATA_FIELD_DEF(uint32_t, width);            // W
    TILING_DATA_FIELD_DEF(uint32_t, numFeats);         // num_feats
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);      // total cores used (2 * B)
    TILING_DATA_FIELD_DEF(uint32_t, tileH);            // tile size along H for y path (= H, full)
    TILING_DATA_FIELD_DEF(uint32_t, tileW);            // tile size along W for y path (split W)
    TILING_DATA_FIELD_DEF(uint32_t, tileHForX);        // tile size along H for x path (split H)
    TILING_DATA_FIELD_DEF(uint32_t, tileWForX);        // tile size along W for x path (= W, full)
    TILING_DATA_FIELD_DEF(float, temperature);
    TILING_DATA_FIELD_DEF(float, scale);
    TILING_DATA_FIELD_DEF(float, offset);
    TILING_DATA_FIELD_DEF(float, eps);
    TILING_DATA_FIELD_DEF(float, lnTemp);         // ln(temperature)  ← 新增，host 算好
    TILING_DATA_FIELD_DEF(uint8_t, normalize);         // bool stored as uint8_t
    TILING_DATA_FIELD_DEF(uint32_t, cumSumTmpSize);     // CumSum 临时空间大小（字节）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SinePositionalEncoding, SinePositionalEncodingTilingData)
} // namespace optiling

#endif // SINE_POSITIONAL_ENCODING_TILING_H
