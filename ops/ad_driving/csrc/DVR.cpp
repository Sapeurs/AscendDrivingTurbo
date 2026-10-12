// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
 
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"
 
std::tuple<at::Tensor, at::Tensor> npu_dvr(
    const at::Tensor& sigma, const at::Tensor& origin,
    const at::Tensor& points, const at::Tensor& tindex,
    const std::string& phase_name)
{
    TORCH_CHECK_NPU(sigma);
    TORCH_CHECK_NPU(origin);
    TORCH_CHECK_NPU(points);
    TORCH_CHECK_NPU(tindex);
    TORCH_CHECK(sigma.dim() == 5, "sigma.dim() must be 5, but got: ", sigma.dim());
    TORCH_CHECK(origin.dim() == 3, "origin.dim() must be 3, but got: ", origin.dim());
    TORCH_CHECK(points.dim() == 3, "points.dim() must be 3, but got: ", points.dim());
    TORCH_CHECK(tindex.dim() == 2, "tindex.dim() must be 2, but got: ", tindex.dim());
    TORCH_CHECK(phase_name == "train" || phase_name == "test",
        "phase_name must be 'train' or 'test', but got: ", phase_name);
 
    int64_t N = points.size(0);
    int64_t M = points.size(1);
    auto predDist = at::zeros({N, M}, sigma.options());
    auto gtDist = at::zeros({N, M}, sigma.options());
 
    EXEC_NPU_CMD_SYNC(aclnnDVR, sigma, origin, points, tindex, phase_name, predDist, gtDist);
 
    return std::tie(predDist, gtDist);
}