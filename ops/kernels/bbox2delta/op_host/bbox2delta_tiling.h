/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * bbox2delta 融合算子 Tiling 数据结构：
 * 把 bbox 编码链（center/size 计算 -> div/log -> normalize）融成一个 AI Core 核。
 */
#ifndef BBOX2DELTA_TILING_H
#define BBOX2DELTA_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Bbox2DeltaTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, n);             // proposals/gt [N,4] 行数
    TILING_DATA_FIELD_DEF(uint32_t, used_core_num); // 实际启用的核数
    TILING_DATA_FIELD_DEF(uint32_t, block_rows);    // 非尾核负责的行数
    TILING_DATA_FIELD_DEF(uint32_t, last_rows);     // 尾核负责的行数
    TILING_DATA_FIELD_DEF(uint32_t, tile_rows);     // 单次循环处理的行数（UB 切分）

    TILING_DATA_FIELD_DEF(float,    means0);
    TILING_DATA_FIELD_DEF(float,    means1);
    TILING_DATA_FIELD_DEF(float,    means2);
    TILING_DATA_FIELD_DEF(float,    means3);
    TILING_DATA_FIELD_DEF(float,    stds0);
    TILING_DATA_FIELD_DEF(float,    stds1);
    TILING_DATA_FIELD_DEF(float,    stds2);
    TILING_DATA_FIELD_DEF(float,    stds3);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdDrivingBbox2delta, Bbox2DeltaTilingData)
} // namespace optiling

#endif // BBOX2DELTA_TILING_H
