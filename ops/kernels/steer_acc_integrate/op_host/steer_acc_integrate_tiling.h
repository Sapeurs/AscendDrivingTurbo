/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef STEER_ACC_INTEGRATE_TILING_H
#define STEER_ACC_INTEGRATE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SteerAccIntegrateTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch)        // B：批大小
TILING_DATA_FIELD_DEF(uint32_t, seqLen)       // N：时间采样点数
TILING_DATA_FIELD_DEF(uint32_t, seg)          // seg：控制段数
TILING_DATA_FIELD_DEF(uint32_t, totalElems)   // B * N，扁平化任务总数
TILING_DATA_FIELD_DEF(uint32_t, elemsPerCore) // 每个核处理的基础任务数
TILING_DATA_FIELD_DEF(uint32_t, tailCore)     // 前 tailCore 个核各多处理 1 个任务
TILING_DATA_FIELD_DEF(uint32_t, hasGtLoc)     // 是否存在可选输入 gt_loc：0/1
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingSteerAccIntegrate, SteerAccIntegrateTilingData)
} // namespace optiling
#endif // STEER_ACC_INTEGRATE_TILING_H
