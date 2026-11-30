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

// BEVFusion padding-mask valid ratio.
// mask        : (B, H, W) bool|float32, True/1.0 = padded, False/0.0 = valid
// return valid_ratio : (B, 2) float32, [valid_ratio_w, valid_ratio_h]
// Semantics identical to mmdet3d BEVFusionHead._get_valid_ratio.
at::Tensor npu_get_valid_ratio(const at::Tensor& mask)
{
    TORCH_CHECK_NPU(mask);
    TORCH_CHECK(mask.dim() == 3, "mask.dim() must be 3, but got: ", mask.dim());
    TORCH_CHECK(mask.size(1) > 0 && mask.size(2) > 0,
        "mask height/width must be positive, but got H=", mask.size(1), " W=", mask.size(2));
    TORCH_CHECK(mask.scalar_type() == at::kFloat || mask.scalar_type() == at::kBool,
        "mask dtype must be float32 or bool, but got: ", mask.scalar_type());

    // Project the bool padding mask onto a 0/1 float mask for the custom kernel.
    at::Tensor maskFloat = (mask.scalar_type() == at::kBool)
        ? mask.to(at::kFloat)
        : mask;
    if (!maskFloat.is_contiguous()) {
        maskFloat = maskFloat.contiguous();
    }

    int64_t B = maskFloat.size(0);
 // 给输出留 8 个 float 尾部余量：核内 DataCopyPad 末段可能按 32B
    // 对齐补写，避免刚好写越 (B,2) 的边界。
    at::Tensor storage = at::empty({B * 2 + 8}, maskFloat.options().dtype(at::kFloat));
    at::Tensor validRatio = storage.narrow(0, 0, B * 2).view({B, 2});

    EXEC_NPU_CMD(aclnnAdDrivingGetValidRatio, maskFloat, validRatio);
    return validRatio;
}
