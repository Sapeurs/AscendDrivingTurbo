/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * kinectics (Bicycle Kinematic Model) — TilingData definition.
 *
 * Element-wise operator: 7 input tensors + 4 float attributes -> 4 output tensors.
 * Host-layer precise tiling: blockLength (regular cores, 8-aligned) +
 * last_tile_num (tail core) + tile_num (UB slice size).
 */
#ifndef KINECTICS_TILING_H
#define KINECTICS_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(KinecticsTilingData)
TILING_DATA_FIELD_DEF(uint32_t, total_elem_num)  // 元素总数
TILING_DATA_FIELD_DEF(uint32_t, tile_num)         // 单次进 UB 的切片大小
TILING_DATA_FIELD_DEF(uint32_t, used_core_num)    // 实际启用核数
TILING_DATA_FIELD_DEF(uint32_t, last_tile_num)    // 最后一个核的任务量
TILING_DATA_FIELD_DEF(uint32_t, blockLength)      // 常规核分配量 (8 对齐)

TILING_DATA_FIELD_DEF(float, eps)                 // 数值稳定小量
TILING_DATA_FIELD_DEF(float, l_whl)               // 轴距
TILING_DATA_FIELD_DEF(float, spd_min)             // 速度下限
TILING_DATA_FIELD_DEF(float, spd_max)             // 速度上限
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Kinectics, KinecticsTilingData)
} // namespace optiling

#endif // KINECTICS_TILING_H
