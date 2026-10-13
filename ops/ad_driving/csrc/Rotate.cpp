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
 
std::tuple<at::Tensor, at::Tensor> npu_rotate(const at::Tensor &x, const at::Tensor &y, float angle)
{
    TORCH_CHECK_NPU(x);
    TORCH_CHECK_NPU(y);
    TORCH_CHECK(x.dim() == y.dim(), "x.dim() must equal to y.dim()");
 
    double angle_1 = angle;
 
    auto res_x = at::empty_like(x, x.options());
    auto res_y = at::empty_like(y, y.options());
    EXEC_NPU_CMD(aclnnRotate, x, y, angle_1, res_x, res_y);
 
    return std::tie(res_x, res_y);
}