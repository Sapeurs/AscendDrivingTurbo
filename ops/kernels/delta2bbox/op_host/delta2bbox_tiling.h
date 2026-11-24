/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * delta2bbox 融合算子 Tiling 数据结构：
 * 把 bbox 解码链（denorm->clamp->exp->坐标变换->clip）融成一个 AI Core 核。
 */
#ifndef DELTA2BBOX_TILING_H
#define DELTA2BBOX_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Delta2BBoxTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, n);             // 通道内元素数（rois[N,4] 的 N）
    TILING_DATA_FIELD_DEF(uint32_t, c);             // num_classes（deltas 通道数/4）
    TILING_DATA_FIELD_DEF(uint32_t, deltas_row_major); // 1: deltas [N,c*4] 行主序直通；0: [c*4,N] 通道主序
    TILING_DATA_FIELD_DEF(uint32_t, used_core_num); // 实际启用的核数
    TILING_DATA_FIELD_DEF(uint32_t, block_rows);    // 非尾核负责的行数
    TILING_DATA_FIELD_DEF(uint32_t, last_rows);     // 尾核负责的行数
    TILING_DATA_FIELD_DEF(uint32_t, tile_rows);     // 单次循环处理的行数（UB 切分，行主序时按 C 缩水）

    TILING_DATA_FIELD_DEF(float,    means0);
    TILING_DATA_FIELD_DEF(float,    means1);
    TILING_DATA_FIELD_DEF(float,    means2);
    TILING_DATA_FIELD_DEF(float,    means3);
    TILING_DATA_FIELD_DEF(float,    stds0);
    TILING_DATA_FIELD_DEF(float,    stds1);
    TILING_DATA_FIELD_DEF(float,    stds2);
    TILING_DATA_FIELD_DEF(float,    stds3);

    TILING_DATA_FIELD_DEF(float,    max_ratio);     // |ln(wh_ratio_clip)|
    TILING_DATA_FIELD_DEF(float,    ctr_clamp);     // 中心 clamp 值
    TILING_DATA_FIELD_DEF(uint32_t, max_h);         // clip 上界 h（0 表示不 clip）
    TILING_DATA_FIELD_DEF(uint32_t, max_w);         // clip 上界 w
    TILING_DATA_FIELD_DEF(uint32_t, clip_border);   // 是否按 max_shape clip
    TILING_DATA_FIELD_DEF(uint32_t, add_ctr_clamp); // 是否中心 clamp
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdDrivingDelta2bbox, Delta2BBoxTilingData)
// 反向算子复用同一 TilingData 结构（各 op 独立语义）：deltas_row_major 反向语义为
// 1 = deltas/grad_out 行主序 [N,S] 直通（白名单 S∈{4,8,16,32}）；0 = 通道主序 [S,N]。
// rois 恒行主序 [N,4] 直读（同前向契约），不经此位。
REGISTER_TILING_DATA_CLASS(AdDrivingDelta2bboxGrad, Delta2BBoxTilingData)
} // namespace optiling

#endif // DELTA2BBOX_TILING_H
