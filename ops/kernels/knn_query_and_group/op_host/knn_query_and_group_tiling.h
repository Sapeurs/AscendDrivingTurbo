/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef KNN_QUERY_AND_GROUP_TILING_H
#define KNN_QUERY_AND_GROUP_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(KnnQueryAndGroupTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, nTotal)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore)
TILING_DATA_FIELD_DEF(uint64_t, mTail)
TILING_DATA_FIELD_DEF(uint64_t, batchNum)
TILING_DATA_FIELD_DEF(uint64_t, nsample)
TILING_DATA_FIELD_DEF(uint32_t, c)
TILING_DATA_FIELD_DEF(uint32_t, cAlign)
TILING_DATA_FIELD_DEF(uint32_t, cPrime)
TILING_DATA_FIELD_DEF(uint32_t, tileRows)
TILING_DATA_FIELD_DEF(uint32_t, withXyz)
TILING_DATA_FIELD_DEF(uint32_t, invalidMode)
TILING_DATA_FIELD_DEF(uint64_t, reserve0)
TILING_DATA_FIELD_DEF(uint64_t, reserve1)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(KnnQueryAndGroup, KnnQueryAndGroupTilingData)
} // namespace optiling
#endif // KNN_QUERY_AND_GROUP_TILING_H
