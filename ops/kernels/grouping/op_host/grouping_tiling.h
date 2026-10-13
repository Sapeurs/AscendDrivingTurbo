/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Grouping tiling data (Pointcept pointops grouping 昇腾迁移, T2 design_plan §d).
 * 字段表: usedCoreNum/mPerCore/mTail 全核分配(OD-39) | tileRows UB 预算推导(8 对齐, OD-34 联动)
 *         | nsample/c/nTotal 形状量 | withXyz 与 TilingKey 一致 | invalidMode 置零策略枚举位
 *         | reserve0/1 扩展预留(backward 复用/对齐填充, OD-44)
 */
#ifndef GROUPING_TILING_H
#define GROUPING_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GroupingTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore)
TILING_DATA_FIELD_DEF(uint64_t, mTail)
TILING_DATA_FIELD_DEF(uint32_t, tileRows)
TILING_DATA_FIELD_DEF(uint32_t, nsample)
TILING_DATA_FIELD_DEF(uint32_t, c)
TILING_DATA_FIELD_DEF(uint32_t, nTotal)
TILING_DATA_FIELD_DEF(uint32_t, withXyz)
TILING_DATA_FIELD_DEF(uint32_t, invalidMode)
TILING_DATA_FIELD_DEF(uint64_t, reserve0)
TILING_DATA_FIELD_DEF(uint64_t, reserve1)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Grouping, GroupingTilingData)
} // namespace optiling
#endif // GROUPING_TILING_H
