/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */
#ifndef DCNV4_TILING_H
#define DCNV4_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DeformableConv2dV4TilingData)
TILING_DATA_FIELD_DEF(uint64_t, n)
TILING_DATA_FIELD_DEF(uint64_t, hIn)
TILING_DATA_FIELD_DEF(uint64_t, wIn)
TILING_DATA_FIELD_DEF(uint64_t, hOut)
TILING_DATA_FIELD_DEF(uint64_t, wOut)
TILING_DATA_FIELD_DEF(uint64_t, kH)
TILING_DATA_FIELD_DEF(uint64_t, kW)
TILING_DATA_FIELD_DEF(int64_t, padH)
TILING_DATA_FIELD_DEF(int64_t, padW)
TILING_DATA_FIELD_DEF(int64_t, strideH)
TILING_DATA_FIELD_DEF(int64_t, strideW)
TILING_DATA_FIELD_DEF(int64_t, dilationH)
TILING_DATA_FIELD_DEF(int64_t, dilationW)
TILING_DATA_FIELD_DEF(int64_t, groups)
TILING_DATA_FIELD_DEF(int64_t, groupChannels)
TILING_DATA_FIELD_DEF(float, offsetScale)
TILING_DATA_FIELD_DEF(int32_t, removeCenter)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, coreNum0)
TILING_DATA_FIELD_DEF(uint32_t, taskNum0)
TILING_DATA_FIELD_DEF(uint32_t, taskNum1)
TILING_DATA_FIELD_DEF(uint32_t, tailTaskNum)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DeformableConv2dV4, DeformableConv2dV4TilingData)
} // namespace optiling
#endif // DCNV4_TILING_H