// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  ("the License");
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
 
std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_dvr_render(
    const at::Tensor& sigma, const at::Tensor& origin,
    const at::Tensor& points, const at::Tensor& tindex)
{
    TORCH_CHECK_NPU(sigma);
    TORCH_CHECK_NPU(origin);
    TORCH_CHECK_NPU(points);
    TORCH_CHECK_NPU(tindex);
    TORCH_CHECK(sigma.dim() == 5, "sigma.dim() must be 5, but got: ", sigma.dim());
    TORCH_CHECK(origin.dim() == 3, "origin.dim() must be 3, but got: ", origin.dim());
    TORCH_CHECK(points.dim() == 3, "points.dim() must be 3, but got: ", points.dim());
    TORCH_CHECK(tindex.dim() == 2, "tindex.dim() must be 2, but got: ", tindex.dim());
 
    int64_t N = points.size(0);
    int64_t M = points.size(1);
    auto predDist = at::zeros({N, M}, sigma.options());
    auto gtDist = at::zeros({N, M}, sigma.options());
 
    // path_buf size matches InferShapeForDVRRender
    constexpr int32_t BATCH = 128;
    constexpr int32_t MAXD = 1446;
    constexpr int32_t CUM = 8;
    constexpr int32_t STRIDE = MAXD * CUM;
    constexpr int32_t LANE_F = STRIDE + MAXD;
    constexpr int32_t LANE_A = ((LANE_F + 7) / 8) * 8;
    constexpr int32_t TRAJ_F = BATCH * LANE_A;
    constexpr int32_t ALIGNED_F = ((TRAJ_F * 4 + 31) / 32) * 32 / 4;
    constexpr int32_t TOTAL_F = ALIGNED_F + BATCH * 7;
    int64_t R = N * M;
    int64_t numBatches = (R + BATCH - 1) / BATCH;
    auto pathBuf = at::zeros({numBatches * TOTAL_F}, sigma.options());
 
    EXEC_NPU_CMD_SYNC(aclnnDVRRender, sigma, origin, points, tindex, predDist, gtDist, pathBuf);
 
    return std::tie(predDist, gtDist, pathBuf);
}
 
at::Tensor npu_dvr_render_grad(
    const at::Tensor& sigma, const at::Tensor& path_buf,
    const at::Tensor& pred_dist, const at::Tensor& gt_dist,
    const std::string& loss_name)
{
    TORCH_CHECK_NPU(sigma);
    TORCH_CHECK_NPU(path_buf);
    TORCH_CHECK_NPU(pred_dist);
    TORCH_CHECK_NPU(gt_dist);
    TORCH_CHECK(sigma.dim() == 5, "sigma.dim() must be 5, but got: ", sigma.dim());
    TORCH_CHECK(loss_name == "l1" || loss_name == "l2" || loss_name == "bce" || loss_name == "absrel",
        "loss_name must be 'l1', 'l2', 'bce' or 'absrel', but got: ", loss_name);
 
    int32_t lossName = 0;
    if (loss_name == "l1" || loss_name == "bce") {
        lossName = 1;
    } else if (loss_name == "l2") {
        lossName = 0;
    } else if (loss_name == "absrel") {
        lossName = 2;
    }
 
    auto gradSigma = at::zeros(sigma.sizes(), sigma.options());
 
    EXEC_NPU_CMD_SYNC(aclnnDVRRenderGrad, sigma, path_buf, pred_dist, gt_dist, lossName, gradSigma);
 
    return gradSigma;
}