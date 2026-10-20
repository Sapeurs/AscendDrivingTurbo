/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Grouping tiling data（昇腾迁移）。
 * 字段表: usedCoreNum/mPerCore/mTail 全核分配 | tileRows UB 预算推导(8 对齐联动 V 指令 count 下限)
 *         | nsample/c/nTotal 形状量 | withXyz 与 TilingKey 一致 | invalidMode 置零策略枚举位
 *         | reserve0/1 扩展预留(backward 复用/对齐填充)
 *
 * GroupingGrad tiling data（backward 载体, OD-142 分文件）。
 * 字段表: usedCoreNum/mPerCore/mTail/coreUsed 全核分配+对账(coreUsed 仅供 msprof 核数审计, kernel 不读)
 *         | tileRows UB 预算推导 | nsample/c/cIn/cOff/nTotal/withXyz 形状量
 *         (cIn=c+3*with_xyz 含坐标段, cOff=withXyz*XYZ_DIM 坐标段偏移) | reserve0/1 扩展预留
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

BEGIN_TILING_DATA_DEF(GroupingGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore)
TILING_DATA_FIELD_DEF(uint64_t, mTail)
TILING_DATA_FIELD_DEF(uint64_t, coreUsed)
TILING_DATA_FIELD_DEF(uint32_t, tileRows)
TILING_DATA_FIELD_DEF(uint32_t, nsample)
TILING_DATA_FIELD_DEF(uint32_t, c)
TILING_DATA_FIELD_DEF(uint32_t, cIn)
TILING_DATA_FIELD_DEF(uint32_t, cOff)
TILING_DATA_FIELD_DEF(uint32_t, nTotal)
TILING_DATA_FIELD_DEF(uint32_t, withXyz)
TILING_DATA_FIELD_DEF(uint64_t, reserve0)
TILING_DATA_FIELD_DEF(uint64_t, reserve1)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(GroupingGrad, GroupingGradTilingData)
} // namespace optiling
#endif // GROUPING_TILING_H
