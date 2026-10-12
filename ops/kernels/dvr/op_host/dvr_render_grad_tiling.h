/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef DVR_RENDER_GRAD_TILING_H
#define DVR_RENDER_GRAD_TILING_H
 
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
 
namespace optiling {
/****************TilingData definition (backward)*****************/
BEGIN_TILING_DATA_DEF(DVRRenderGradTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum);
    TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum);
    TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum);
    TILING_DATA_FIELD_DEF(uint64_t, rayBatchSize);
    TILING_DATA_FIELD_DEF(uint64_t, tailRayBatchSize);
    TILING_DATA_FIELD_DEF(uint64_t, totalRays);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, M);
    TILING_DATA_FIELD_DEF(uint32_t, T);
    TILING_DATA_FIELD_DEF(uint32_t, gridH);
    TILING_DATA_FIELD_DEF(uint32_t, gridL);
    TILING_DATA_FIELD_DEF(uint32_t, gridW);
    TILING_DATA_FIELD_DEF(uint32_t, maxD);
    TILING_DATA_FIELD_DEF(uint32_t, lossName);
END_TILING_DATA_DEF;
 
REGISTER_TILING_DATA_CLASS(DVRRenderGrad, DVRRenderGradTilingData)
}
#endif // DVR_RENDER_GRAD_TILING_H