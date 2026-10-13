 /*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef ROTATE_TILING_H
#define ROTATE_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
 
namespace optiling {
BEGIN_TILING_DATA_DEF(RotateTilingData)
TILING_DATA_FIELD_DEF(uint32_t, blockCount)
TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount)
TILING_DATA_FIELD_DEF(uint32_t, nSize)
TILING_DATA_FIELD_DEF(uint32_t, availableUBSize)
TILING_DATA_FIELD_DEF(float, cosAngle)
TILING_DATA_FIELD_DEF(float, sinAngle)
END_TILING_DATA_DEF
 
REGISTER_TILING_DATA_CLASS(Rotate, RotateTilingData)
}
#endif // ROTATE_TILING_H