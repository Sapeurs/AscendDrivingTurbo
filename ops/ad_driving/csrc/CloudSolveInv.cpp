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
constexpr int64_t MIN_MATRIX_DIMS = 2;
} // namespace

at::Tensor npu_cloud_solve_inv(const at::Tensor &x) {
    TORCH_CHECK_NPU(x);
    TORCH_CHECK(x.dim() >= MIN_MATRIX_DIMS && x.size(-1) == x.size(-2),
        "x must be square matrices with shape (*, N, N).");
    auto y = at::empty_like(x);
    EXEC_NPU_CMD(aclnnCloudSolveInv, x, y);
    return y;
}
