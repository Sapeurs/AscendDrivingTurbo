/*

Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/
#ifndef BOXES_OVERLAP_BEV_V1_TILING_H
#define BOXES_OVERLAP_BEV_V1_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AdBoxesOverlapBevV1TilingData)
TILING_DATA_FIELD_DEF(uint32_t, M);
TILING_DATA_FIELD_DEF(uint32_t, N);
TILING_DATA_FIELD_DEF(uint32_t, totalCoreCount);
TILING_DATA_FIELD_DEF(uint32_t, tileCountN);
TILING_DATA_FIELD_DEF(uint32_t, tileCountM);
TILING_DATA_FIELD_DEF(uint32_t, tileN);
TILING_DATA_FIELD_DEF(uint32_t, modeFlag);
TILING_DATA_FIELD_DEF(float, margin);
TILING_DATA_FIELD_DEF(uint32_t, colCacheEn); // [col-cache] 列框 UB 常驻模式开关（1=启用）

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdBoxesOverlapBevV1, AdBoxesOverlapBevV1TilingData)
} // namespace optiling
#endif // BOXES_OVERLAP_BEV_V1_TILING_H
