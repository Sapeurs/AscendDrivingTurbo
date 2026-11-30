/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef DIFF_GIOU_ROTATION_TILING_H
#define DIFF_GIOU_ROTATION_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DiffGiouRotationTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalPairs)       // 成对框总数 M = prod(shape[:-1])
TILING_DATA_FIELD_DEF(uint32_t, coreDataNum)      // 每核处理的 pair 数（基准值）
TILING_DATA_FIELD_DEF(uint32_t, coreDataNumLast)  // 余数：前 coreDataNumLast 个核各多处理 1 个
TILING_DATA_FIELD_DEF(uint32_t, tilePairs)        // 单次 UB 内可处理的 pair 数（8 对齐）
TILING_DATA_FIELD_DEF(uint32_t, mode)             // 0 = '3D'，1 = 'BEV'
TILING_DATA_FIELD_DEF(uint32_t, gtSwapXy)         // 1 = target 2D 取列 [1,0,3,4,6]
TILING_DATA_FIELD_DEF(float, eps)                 // GIoU 平滑项（源码 default 1e-6）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingDiffGiouRotation, DiffGiouRotationTilingData)
} // namespace optiling
#endif // DIFF_GIOU_ROTATION_TILING_H
