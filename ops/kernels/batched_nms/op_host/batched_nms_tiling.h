/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#ifndef BATCHED_NMS_TILING_H
#define BATCHED_NMS_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchedNmsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, N)          // 输入框数（boxes.shape[0]，host 已限 [0, 65536]）
    TILING_DATA_FIELD_DEF(uint32_t, tailRows)   // 尾 chunk 有效行数 = N - (nChunks-1)*64（N=0 时为 0）
    TILING_DATA_FIELD_DEF(uint32_t, nChunks)    // ceil(N / 64)
    TILING_DATA_FIELD_DEF(float, iouThreshold)  // attr iou_threshold 原样
    TILING_DATA_FIELD_DEF(float, offsetF)       // float(offset)，退化框几何补偿
    TILING_DATA_FIELD_DEF(uint32_t, mode)       // 0=VECTOR（N<=10240）1=SCALAR 兜底
    TILING_DATA_FIELD_DEF(uint32_t, coreUsed)   // 实际使用核数（V1 退化式重算 = 1，OD-43）
    TILING_DATA_FIELD_DEF(uint32_t, wsUserOffset) // [T7-fix r9] 用户区偏移 = GetLibApiWorkSpaceSize()
                                                  // （kernel 入参 workspace 为完整基址实测：V 路径
                                                  // Phase05 直写 workspace+0 毒化后续 MTE3 完成跟踪）
    TILING_DATA_FIELD_DEF(uint32_t, scalarCache) // [T8-H1] SCALAR UB 常驻缓存档位：
                                                  // 0=legacy per-pair DMA / 1=boxes(16B/行)+idxI32(4B/行)
                                                  // / 2=boxes-only（idx 仍 per-pair DMA）。
                                                  // host 按 UB 预算门控（batched_nms.cpp T8-H1 同式）。
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchedNms, BatchedNmsTilingData)
} // namespace optiling

#endif // BATCHED_NMS_TILING_H
