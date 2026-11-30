/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * kernel entry：arch22 与 arch35（DAV_3510）共用同一份 SIMD 实现。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batchnorm_relu.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void ad_driving_batchnorm_relu(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR runningMean, GM_ADDR runningVar, GM_ADDR y,
    GM_ADDR runningMeanOut, GM_ADDR runningVarOut, GM_ADDR saveMean, GM_ADDR saveRstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    BatchnormReluKernel<DTYPE_X> op;
    op.Init(x, weight, bias, runningMean, runningVar, y, runningMeanOut, runningVarOut, saveMean, saveRstd,
            workspace, &tilingData);
    op.InitBuffers(&pipe);
    op.Process();
}
