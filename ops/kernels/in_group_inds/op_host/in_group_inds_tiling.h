/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "register/tilingdata_base.h"
#ifndef IN_GROUP_INDS_TILING_H
#define IN_GROUP_INDS_TILING_H

namespace optiling {
BEGIN_TILING_DATA_DEF(InGroupIndsTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, igNum);
TILING_DATA_FIELD_DEF(uint32_t, loopTime);
TILING_DATA_FIELD_DEF(uint32_t, perBlockSize);
TILING_DATA_FIELD_DEF(uint32_t, tailNum);
TILING_DATA_FIELD_DEF(uint32_t, tailSum);
TILING_DATA_FIELD_DEF(int32_t, N);
TILING_DATA_FIELD_DEF(int32_t, maxgroupid);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(InGroupInds, InGroupIndsTilingData)
}  // namespace optiling

#endif
