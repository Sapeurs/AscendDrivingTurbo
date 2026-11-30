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

namespace {
constexpr int64_t BOX_DIM = 7;
constexpr int64_t MIN_DIM = 2;
constexpr int64_t MAX_DIM = 3;
constexpr int64_t MODE_3D = 0;
constexpr int64_t MODE_BEV = 1;
} // namespace

at::Tensor npu_diff_giou_rotation(const at::Tensor &pred, const at::Tensor &target, int64_t mode, double eps,
    int64_t gt_swap_xy) {
    TORCH_CHECK_NPU(pred);
    TORCH_CHECK_NPU(target);
    TORCH_CHECK(pred.dim() == target.dim(), "pred and target must have the same rank, got ", pred.dim(), " vs ",
        target.dim());
    TORCH_CHECK(pred.dim() >= MIN_DIM && pred.dim() <= MAX_DIM, "pred/target must be [N,7] or [B,N,7], got dim=",
        pred.dim());
    TORCH_CHECK(pred.size(-1) == BOX_DIM && target.size(-1) == BOX_DIM,
        "last dim of pred/target must be 7, got ", pred.size(-1), " vs ", target.size(-1));
    TORCH_CHECK(pred.sizes() == target.sizes(), "pred and target must have identical shapes");
    TORCH_CHECK(pred.scalar_type() == at::kFloat && target.scalar_type() == at::kFloat,
        "only float32 is supported, got ", pred.scalar_type(), " vs ", target.scalar_type());
    TORCH_CHECK(mode == MODE_3D || mode == MODE_BEV, "mode must be 0 (3D) or 1 (BEV), got ", mode);
    TORCH_CHECK(eps > 0.0, "eps must be > 0 to avoid divide-by-zero, got ", eps);
    TORCH_CHECK(pred.is_contiguous() && target.is_contiguous(), "pred/target must be contiguous");

    auto giouSizes = pred.sizes().vec();
    giouSizes.pop_back();
    auto giou = at::empty(giouSizes, pred.options());
    EXEC_NPU_CMD(aclnnAdDrivingDiffGiouRotation, pred, target, mode, eps, gt_swap_xy, giou);
    return giou;
}
