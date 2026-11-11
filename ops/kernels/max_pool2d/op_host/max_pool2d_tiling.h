/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * MaxPool2d tiling 数据结构。
 * 迁移自 ad-driving/max_pool2d 单算子工程（原为裸 POD + REGISTER_TILING_DEFAULT 机制），
 * 改为本仓标准的 BEGIN_TILING_DATA_DEF 宏链模式（knn_query 先例），kernel 侧经
 * GET_TILING_DATA 获取。
 */

#ifndef MAX_POOL2D_TILING_H
#define MAX_POOL2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MaxPool2dTilingData)
TILING_DATA_FIELD_DEF(int64_t, planes)      // N * C
TILING_DATA_FIELD_DEF(int64_t, inHeight)    // H
TILING_DATA_FIELD_DEF(int64_t, inWidth)     // W
TILING_DATA_FIELD_DEF(int64_t, outHeight)   // 输出 H
TILING_DATA_FIELD_DEF(int64_t, outWidth)    // 输出 W
TILING_DATA_FIELD_DEF(int64_t, kernelH)     // kh（纵向窗口）
TILING_DATA_FIELD_DEF(int64_t, kernelW)     // kw（横向窗口）
TILING_DATA_FIELD_DEF(int64_t, strideH)     // sh（纵向滑窗步长，pooling stride）
TILING_DATA_FIELD_DEF(int64_t, strideW)     // sw（横向滑窗步长，pooling stride）
TILING_DATA_FIELD_DEF(int64_t, taskPerCore) // 每核处理的输出行数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum) // 实际使用的核数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(MaxPool2d, MaxPool2dTilingData)
} // namespace optiling
#endif // MAX_POOL2D_TILING_H
