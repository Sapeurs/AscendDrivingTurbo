/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#ifndef BATCHED_NMS_TILING_H
#define BATCHED_NMS_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchedNmsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, N)          // 输入框数（boxes.shape[0]，host 已限 [0, 65536]）
    TILING_DATA_FIELD_DEF(uint32_t, N_pad)      // 掩码行宽 = ceil(N/256)*256（行首 256B 对齐）
    TILING_DATA_FIELD_DEF(uint32_t, N_sa)       // SoA 每列元素数 = ceil(N/8)*8（32B 对齐）
    TILING_DATA_FIELD_DEF(uint32_t, nColBlocks) // 列块数 = ceil(N / W)
    TILING_DATA_FIELD_DEF(uint32_t, W)          // 列块宽（向量化宽度，host 预算门控 1024）
    TILING_DATA_FIELD_DEF(uint32_t, blockDim)   // 实际使用核数
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore)// 每核行数 = ceil(N/blockDim) 上取整到 8
    TILING_DATA_FIELD_DEF(uint32_t, stripeRows) // [两级掩码] 条带行数（host 自适应：256 倍数、≥1024；掩码缓冲 = min(N,stripeRows)×N_pad）
    TILING_DATA_FIELD_DEF(uint32_t, nChunks)    // ceil(N / 64)（SCALAR 兜底用）
    TILING_DATA_FIELD_DEF(uint32_t, tailRows)   // 尾 chunk 有效行数（SCALAR 兜底用）
    TILING_DATA_FIELD_DEF(float, iouThreshold)  // attr iou_threshold 原样
    TILING_DATA_FIELD_DEF(float, offsetF)       // float(offset)，退化框几何补偿
    TILING_DATA_FIELD_DEF(uint32_t, mode)       // 1=SCALAR 兜底 / 2=VECTOR bitmask 两阶段
    TILING_DATA_FIELD_DEF(uint32_t, scalarCache)// SCALAR UB 常驻缓存档位（仅 mode==1 用）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchedNms, BatchedNmsTilingData)
} // namespace optiling

#endif // BATCHED_NMS_TILING_H
