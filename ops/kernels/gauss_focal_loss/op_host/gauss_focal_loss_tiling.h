/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/
#ifndef GAUSS_FOCAL_LOSS_TILING_H
#define GAUSS_FOCAL_LOSS_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GaussFocalLossTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, total_elem_num);   // pred 元素总数
    TILING_DATA_FIELD_DEF(uint32_t, tile_num);         // 单核一次循环处理的元素数 (固定为 2048)
    TILING_DATA_FIELD_DEF(uint32_t, used_core_num);    // 实际启用的核数
    TILING_DATA_FIELD_DEF(uint32_t, last_tile_num);    // 最后一个核负责的总任务量 (兜底尾块)
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);    // 每个核分配的对齐/基础数据长度
    
    TILING_DATA_FIELD_DEF(float,    alpha);
    TILING_DATA_FIELD_DEF(float,    gamma);
    TILING_DATA_FIELD_DEF(float,    pos_weight);
    TILING_DATA_FIELD_DEF(float,    neg_weight);
    TILING_DATA_FIELD_DEF(float,    eps);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GaussFocalLoss, GaussFocalLossTilingData)
REGISTER_TILING_DATA_CLASS(GaussFocalLossGrad, GaussFocalLossTilingData)
} // namespace optiling

#endif // GAUSS_FOCAL_LOSS_TILING_H