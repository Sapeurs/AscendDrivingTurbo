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

#include <tuple>

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t MIN_DIMS = 3;
constexpr int64_t CFG_LEN = 8;
constexpr int64_t CFG_WEIGHTS_LEN = 9; // fs..curb, obstruction, unk, other
constexpr int64_t MIN_DILATE = 1;
} // namespace

std::tuple<at::Tensor, at::Tensor> npu_max_freespace_cal(const at::Tensor &gt,
                                                         const at::Tensor &classIds,
                                                         const at::Tensor &classWeights,
                                                         int64_t dilateSize,
                                                         int64_t fillMode)
{
    TORCH_CHECK_NPU(gt);
    TORCH_CHECK_NPU(classIds);
    TORCH_CHECK_NPU(classWeights);
    TORCH_CHECK(gt.dim() == MIN_DIMS, "gt must be (B,H,W), got ", gt.dim(), " dims.");
    TORCH_CHECK(gt.scalar_type() == at::kInt, "gt must be int32 (caller casts int64 before the op).");
    TORCH_CHECK(gt.is_contiguous(), "gt must be contiguous.");
    TORCH_CHECK(classIds.scalar_type() == at::kInt && classIds.numel() == CFG_LEN,
        "classIds must be int32[8].");
    TORCH_CHECK(classWeights.scalar_type() == at::kFloat && classWeights.numel() == CFG_WEIGHTS_LEN,
        "classWeights must be float32[9].");
    TORCH_CHECK(dilateSize >= MIN_DILATE, "dilate_size must be >= 1, got ", dilateSize);
    TORCH_CHECK(fillMode == 0 || fillMode == 1, "fill_mode must be 0 or 1, got ", fillMode);

    at::Tensor gtOut = at::empty_like(gt);
    at::Tensor weights = at::empty(gt.sizes(), gt.options().dtype(at::kFloat));

    EXEC_NPU_CMD(aclnnAdDrivingMaxFreespaceCal, gt, classIds, classWeights,
        dilateSize, fillMode, gtOut, weights);
    return std::make_tuple(gtOut, weights);
}
