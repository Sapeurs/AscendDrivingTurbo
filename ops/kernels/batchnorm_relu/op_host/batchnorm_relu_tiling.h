/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef BATCHNORM_RELU_TILING_H
#define BATCHNORM_RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchnormReluTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nNum)
TILING_DATA_FIELD_DEF(uint32_t, cNum)
TILING_DATA_FIELD_DEF(uint32_t, inner)
TILING_DATA_FIELD_DEF(uint32_t, reduceCount)   // nNum * inner，用于 unbiased 修正
TILING_DATA_FIELD_DEF(uint32_t, tileElems)     // 单 tile 元素上限（UB 预算反算）
TILING_DATA_FIELD_DEF(uint32_t, rowsPerTile)   // 跨行模式下一次 2D 搬运覆盖的行数
TILING_DATA_FIELD_DEF(uint32_t, rowMode)       // 1=跨行 2D tile（inner 能整行进 UB 且 32B 对齐）；0=行内切
TILING_DATA_FIELD_DEF(uint32_t, contigMode)    // 1=整块连续路线（[N, C*inner] 连续搬运 + 位置累加）
TILING_DATA_FIELD_DEF(uint32_t, contigRowLen)  // 整块连续路线：一个 N 行的元素数 = C*inner
TILING_DATA_FIELD_DEF(uint32_t, splitCore)     // 单通道拆分份数（跨核归约份数）
TILING_DATA_FIELD_DEF(uint32_t, totalTasks)    // cNum * splitCore
TILING_DATA_FIELD_DEF(uint32_t, tasksPerCore)
TILING_DATA_FIELD_DEF(uint32_t, tasksTail)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)   // 实际 block dim
TILING_DATA_FIELD_DEF(uint32_t, userWsFloats)  // 用户 workspace float 数（totalTasks * 8 + 栅障区）
TILING_DATA_FIELD_DEF(uint32_t, syncToken)     // 跨核栅障 token（每次调用唯一，非 0）
TILING_DATA_FIELD_DEF(float, eps)
TILING_DATA_FIELD_DEF(float, momentum)
TILING_DATA_FIELD_DEF(uint32_t, isTraining)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AdDrivingBatchnormRelu, BatchnormReluTilingData)
} // namespace optiling
#endif // BATCHNORM_RELU_TILING_H
