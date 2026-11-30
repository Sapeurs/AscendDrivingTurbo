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
constexpr int64_t MIN_NORM_DIMS = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_relugrad_batchnormgrad(const at::Tensor &grad_relu_out,
    const at::Tensor &relu_out, const at::Tensor &x, const at::Tensor &weight, const at::Tensor &running_mean,
    const at::Tensor &running_var, const at::Tensor &save_mean, const at::Tensor &save_rstd) {
    TORCH_CHECK_NPU(grad_relu_out);
    TORCH_CHECK_NPU(relu_out);
    TORCH_CHECK_NPU(x);
    TORCH_CHECK(grad_relu_out.dim() >= MIN_NORM_DIMS, "grad_relu_out must be at least 2 dims ([N, C, ...]).");
    TORCH_CHECK(grad_relu_out.sizes().equals(x.sizes()), "grad_relu_out and x must have the same shape.");
    TORCH_CHECK(relu_out.sizes().equals(x.sizes()), "relu_out and x must have the same shape.");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [C].");
    TORCH_CHECK(save_mean.sizes().equals(weight.sizes()), "save_mean must be [C].");
    TORCH_CHECK(save_rstd.sizes().equals(weight.sizes()), "save_rstd must be [C].");
    TORCH_CHECK(running_mean.sizes().equals(weight.sizes()), "running_mean must be [C].");
    TORCH_CHECK(running_var.sizes().equals(weight.sizes()), "running_var must be [C].");

    // 算子内部假定输入连续（与 golden 的「包装层先 contiguous」约定一致）
    auto grad = grad_relu_out.contiguous();
    auto relu = relu_out.contiguous();
    auto x_contiguous = x.contiguous();
    auto weight_contiguous = weight.contiguous();
    auto running_mean_contiguous = running_mean.contiguous();
    auto running_var_contiguous = running_var.contiguous();
    auto save_mean_contiguous = save_mean.contiguous();
    auto save_rstd_contiguous = save_rstd.contiguous();

    auto dx = at::empty(x_contiguous.sizes(), x_contiguous.options());
    auto dweight = at::empty(save_mean_contiguous.sizes(), x_contiguous.options());
    auto dbias = at::empty(save_mean_contiguous.sizes(), x_contiguous.options());

    EXEC_NPU_CMD(aclnnAdDrivingRelugradBatchnormgrad, grad, relu, x_contiguous, weight_contiguous, running_mean_contiguous,
        running_var_contiguous, save_mean_contiguous, save_rstd_contiguous, dx, dweight, dbias);
    return std::make_tuple(dx, dweight, dbias);
}
