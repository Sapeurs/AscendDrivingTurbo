/*

Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/

#include "kernel_operator.h"
#include "boxes_overlap_bev_v1.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void ad_boxes_overlap_bev_v1(
    GM_ADDR boxes_a, GM_ADDR boxes_b, GM_ADDR res, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    KernelBoxesOverlapBevV1 op;
    op.Init(&pipe, boxes_a, boxes_b, res, &tilingData);
    op.Process();
}
