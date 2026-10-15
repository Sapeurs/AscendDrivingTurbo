/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef SPARSE_MAX_TILING_H
#define SPARSE_MAX_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
 
namespace optiling {
BEGIN_TILING_DATA_DEF(SparseMaxTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, k0)
    TILING_DATA_FIELD_DEF(uint32_t, k1)
    TILING_DATA_FIELD_DEF(uint32_t, k2)
    TILING_DATA_FIELD_DEF(uint32_t, inChannels)
 
    TILING_DATA_FIELD_DEF(uint32_t, outputCoreTaskCount)
    TILING_DATA_FIELD_DEF(uint32_t, outputBigCoreCount)
    TILING_DATA_FIELD_DEF(uint32_t, outputSingleLoopTask)
    TILING_DATA_FIELD_DEF(uint32_t, outputTaskCount)
 
    TILING_DATA_FIELD_DEF(uint32_t, availableUBSize)
END_TILING_DATA_DEF;
 
REGISTER_TILING_DATA_CLASS(SparseMax, SparseMaxTilingData)
}
#endif // SPARSE_MAX_TILING_H