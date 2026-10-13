/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef KNN_QUERY_TILING_H
#define KNN_QUERY_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(KnnQueryTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, nTotal)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore)
TILING_DATA_FIELD_DEF(uint64_t, mTail)
TILING_DATA_FIELD_DEF(uint64_t, batchNum)
TILING_DATA_FIELD_DEF(uint64_t, nsample)
TILING_DATA_FIELD_DEF(uint64_t, reserve0) // 哨兵模式: 0=v1(idx=-1/dist2=1e10) / 1=v2(padding=批首全局索引 start)（queryandgroup D4; 与 SetTilingKey 同源）
TILING_DATA_FIELD_DEF(uint64_t, reserve1) // 预留: chunk/对齐参数调优字段（优化预留 P3 消费）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(KnnQuery, KnnQueryTilingData)
} // namespace optiling
#endif // KNN_QUERY_TILING_H
