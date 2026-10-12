/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 */
#ifndef COLLISION_SEGMENT_TILING_H
#define COLLISION_SEGMENT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CollisionSegmentTilingData)
TILING_DATA_FIELD_DEF(uint32_t, B)
TILING_DATA_FIELD_DEF(uint32_t, M)
TILING_DATA_FIELD_DEF(uint32_t, L)
TILING_DATA_FIELD_DEF(uint32_t, N)
TILING_DATA_FIELD_DEF(uint32_t, T)
TILING_DATA_FIELD_DEF(float, zeroCompatM)
TILING_DATA_FIELD_DEF(float, defaultValue)
TILING_DATA_FIELD_DEF(uint32_t, numLargeCores)
TILING_DATA_FIELD_DEF(uint64_t, numTasksPerLargeCore)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CollisionSegment, CollisionSegmentTilingData)
} // namespace optiling

#endif // COLLISION_SEGMENT_TILING_H
