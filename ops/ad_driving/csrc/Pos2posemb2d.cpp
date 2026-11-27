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

at::Tensor npu_pos2posemb2d(const at::Tensor& pos, int num_pos_feats, double temperature)
{
    TORCH_CHECK_NPU(pos);
    TORCH_CHECK(pos.dim() >= 1 && pos.size(-1) == 2,
        "pos.shape[-1] must be 2 (x/y), but got: dim=", pos.dim(), ", size(-1)=",
        pos.dim() >= 1 ? pos.size(-1) : -1);
    TORCH_CHECK(pos.scalar_type() == at::kFloat,
        "pos dtype must be float32, but got: ", pos.scalar_type());
    TORCH_CHECK(num_pos_feats >= 2 && num_pos_feats <= 1024 && (num_pos_feats % 2) == 0,
        "num_pos_feats must be even in [2, 1024], but got: ", num_pos_feats);
    TORCH_CHECK(temperature > 0.0,
        "temperature must be positive, but got: ", temperature);

    auto pos_c = pos.contiguous();
    c10::SmallVector<int64_t, 8> out_size(pos_c.sizes().begin(), pos_c.sizes().end());
    out_size.back() = static_cast<int64_t>(num_pos_feats) * 2;
    at::Tensor posemb = at::empty(out_size, pos_c.options().dtype(at::kFloat));
    if (pos_c.numel() == 0) {
        return posemb;
    }

    EXEC_NPU_CMD(aclnnAdDrivingPos2posemb2d, pos_c, num_pos_feats, temperature, posemb);
    return posemb;
}
