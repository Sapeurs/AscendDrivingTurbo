/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
 */
#ifndef L2_DISTANCE_TILING_H
#define L2_DISTANCE_TILING_H
#include "register/tilingdata_base.h"

#define OP_LOGE(OP_NAME, LOG, ...)                                \
    do {                                                          \
        printf("[ERROR]  %s: " LOG "\n", OP_NAME, ##__VA_ARGS__); \
    } while (0)

namespace optiling {
BEGIN_TILING_DATA_DEF(L2DistanceTilingData)
TILING_DATA_FIELD_DEF(uint32_t, b)
TILING_DATA_FIELD_DEF(uint32_t, n)
TILING_DATA_FIELD_DEF(uint32_t, p)
TILING_DATA_FIELD_DEF(uint32_t, r)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, coreNum0)
TILING_DATA_FIELD_DEF(uint32_t, taskNum0)
TILING_DATA_FIELD_DEF(uint32_t, taskNum1)
TILING_DATA_FIELD_DEF(uint32_t, tailTaskNum)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(L2Distance, L2DistanceTilingData)
} // namespace optiling
#endif // L2_DISTANCE_TILING_H
