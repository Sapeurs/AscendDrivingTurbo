/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef CLOUD_SOLVE_INV_TILING_H
#define CLOUD_SOLVE_INV_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SolveInvTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)       // 总任务数（矩阵个数）
TILING_DATA_FIELD_DEF(uint32_t, matrixN)         // 矩阵维度 N
TILING_DATA_FIELD_DEF(uint32_t, coreDataNum)     // 每个核处理的矩阵个数
TILING_DATA_FIELD_DEF(uint32_t, coreDataNumLast) // 余数：前 coreDataNumLast 个核各多处理 1 个
TILING_DATA_FIELD_DEF(uint32_t, padN)            // 对齐后的矩阵维度
TILING_DATA_FIELD_DEF(uint32_t, dataType)        // 数据类型: 0=float, 1=half
TILING_DATA_FIELD_DEF(uint32_t, singleLoopTask)  // 单轮 UB 内可处理的矩阵数
TILING_DATA_FIELD_DEF(uint32_t, strideN)         // 行对齐步长（元素数，按 T 类型对齐 32B）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(CloudSolveInv, SolveInvTilingData)
} // namespace optiling
#endif // CLOUD_SOLVE_INV_TILING_H
