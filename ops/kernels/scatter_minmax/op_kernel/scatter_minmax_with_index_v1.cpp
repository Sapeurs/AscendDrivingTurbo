/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 */
#include "kernel_operator.h"
#include "scatter_minmax_v1.h"

using namespace AscendC;


extern "C" __global__ __aicore__ void scatter_minmax_with_index_v1(
    GM_ADDR src, GM_ADDR idx, GM_ADDR res, GM_ADDR arg, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);

    if (TILING_KEY_IS(0)) {
        // small tail + scatter_max
        KernelScatterMinmaxWithIndexV1<true, false> op(src, idx, res, arg, &tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        // large tail + scatter_max
        KernelScatterMinmaxWithIndexV1<false, false> op(src, idx, res, arg, &tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        // small tail + scatter_min
        KernelScatterMinmaxWithIndexV1<true, true> op(src, idx, res, arg, &tiling_data, &pipe);
        op.Process();
    } else {
        // large tail + scatter_min
        KernelScatterMinmaxWithIndexV1<false, true> op(src, idx, res, arg, &tiling_data, &pipe);
        op.Process();
    }
}