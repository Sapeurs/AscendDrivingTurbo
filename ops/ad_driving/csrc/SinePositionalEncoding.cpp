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

at::Tensor npu_sine_positional_encoding(const at::Tensor& mask, int num_feats, double temperature,
    double scale, double offset, double eps, bool normalize)
{
    TORCH_CHECK_NPU(mask);
    TORCH_CHECK(mask.dim() == 3, "mask.dim() must be 3, but got: ", mask.dim());
    TORCH_CHECK(num_feats > 0, "num_feats must be positive, but got: ", num_feats);
    TORCH_CHECK(mask.scalar_type() == at::kFloat, "mask dtype must be float, but got: ", mask.scalar_type());

    int64_t B = mask.size(0);
    int64_t H = mask.size(1);
    int64_t W = mask.size(2);

    c10::SmallVector<int64_t, 4> pos_size = {B, num_feats * 2, H, W};
    at::Tensor pos = at::empty(pos_size, mask.options().dtype(at::kFloat));

    EXEC_NPU_CMD(aclnnSinePositionalEncoding, mask, num_feats,
             temperature, scale,
             offset, eps, normalize, pos);
    return pos;
}
