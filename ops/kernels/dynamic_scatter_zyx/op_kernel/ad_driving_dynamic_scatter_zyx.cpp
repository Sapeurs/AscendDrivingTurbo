/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "ad_driving_dynamic_scatter_zyx_max.h"
#include "ad_driving_dynamic_scatter_zyx_mean.h"
#include "ad_driving_dynamic_scatter_zyx_sum.h"

using namespace AdDrivingDynamicScatterZyx;

extern "C" __global__ __aicore__ void ad_driving_dynamic_scatter_zyx(GM_ADDR point_feats, GM_ADDR prefix_sum_point_per_voxel,
    GM_ADDR argsort_coor, GM_ADDR voxel_feats, GM_ADDR compare_mask, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    SetSysWorkspace(workspace);
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(102)) {
        AdDrivingDynamicScatterZyx::AdDrivingDynamicScatterZyxMax<float> op;
        op.Init(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, compare_mask, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(101)) {
        AdDrivingDynamicScatterZyx::AdDrivingDynamicScatterZyxMean<float> op;
        op.Init(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(100)) {
        AdDrivingDynamicScatterZyx::AdDrivingDynamicScatterZyxSum<float> op;
        op.Init(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, &tilingData, &pipe);
        op.Process();
    }
}
