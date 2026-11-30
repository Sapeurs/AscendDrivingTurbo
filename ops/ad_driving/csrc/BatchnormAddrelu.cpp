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
constexpr int64_t MIN_BN_DIMS = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_batchnorm_addrelu(const at::Tensor &x,
    const at::Tensor &gamma, const at::Tensor &beta, const at::Tensor &running_mean, const at::Tensor &running_var,
    const at::Tensor &identity, double epsilon, double momentum) {
    TORCH_CHECK_NPU(x);
    TORCH_CHECK_NPU(gamma);
    TORCH_CHECK_NPU(beta);
    TORCH_CHECK_NPU(running_mean);
    TORCH_CHECK_NPU(running_var);
    TORCH_CHECK_NPU(identity);

    TORCH_CHECK(x.dim() >= MIN_BN_DIMS, "x must be at least 2 dims ([N, C, ...]).");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32 (AdDrivingBatchnormAddrelu is FP32-only).");
    TORCH_CHECK(identity.sizes().equals(x.sizes()), "identity and x must have the same shape.");

    const int64_t channel = x.size(1);
    TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == channel, "gamma must be [C].");
    TORCH_CHECK(beta.sizes().equals(gamma.sizes()), "beta must be [C].");
    TORCH_CHECK(running_mean.sizes().equals(gamma.sizes()), "running_mean must be [C].");
    TORCH_CHECK(running_var.sizes().equals(gamma.sizes()), "running_var must be [C].");
    TORCH_CHECK(gamma.scalar_type() == at::kFloat, "gamma must be float32.");
    TORCH_CHECK(beta.scalar_type() == at::kFloat, "beta must be float32.");
    TORCH_CHECK(running_mean.scalar_type() == at::kFloat, "running_mean must be float32.");
    TORCH_CHECK(running_var.scalar_type() == at::kFloat, "running_var must be float32.");
    TORCH_CHECK(epsilon > 0.0, "epsilon must be > 0.");
    TORCH_CHECK(momentum >= 0.0 && momentum <= 1.0, "momentum must be in [0, 1].");

    // 算子内部假定输入连续（与 golden 的「包装层先 contiguous」约定一致）
    auto x_contiguous = x.contiguous();
    auto gamma_contiguous = gamma.contiguous();
    auto beta_contiguous = beta.contiguous();
    auto running_mean_contiguous = running_mean.contiguous();
    auto running_var_contiguous = running_var.contiguous();
    auto identity_contiguous = identity.contiguous();

    auto out = at::empty(x_contiguous.sizes(), x_contiguous.options());
    auto running_mean_out = at::empty(gamma_contiguous.sizes(), x_contiguous.options());
    auto running_var_out = at::empty(gamma_contiguous.sizes(), x_contiguous.options());
    auto save_mean = at::empty(gamma_contiguous.sizes(), x_contiguous.options());
    auto save_rstd = at::empty(gamma_contiguous.sizes(), x_contiguous.options());

    // 属性必须按 double 传入：op_build 基于算子原型生成的 aclnn 接口中，Float 属性映射为 C 的 double，
    // 参数位置在「输入之后、输出之前」，即
    //   aclnnAdDrivingBatchnormAddreluGetWorkspaceSize(const aclTensor *x, ..., const aclTensor *identity,
    //       double epsilon, double momentum, aclTensor *out, ..., uint64_t *workspaceSize,
    //       aclOpExecutor **executor);
    // EXEC_NPU_CMD 通过 dlsym 取值并按实参类型构造函数指针，类型不匹配不会报错，
    // 若此处传 at::Scalar（会被转换为 aclScalar*），整数/指针寄存器整体错位，
    // aclnn 侧会把 aclScalar 当 aclTensor 使用，直接把进程打崩（Segmentation fault）。
    // 可用 `grep -A5 aclnnAdDrivingBatchnormAddreluGetWorkspaceSize self_driving/packages/vendors/customize/op_api/include/
    // aclnn_ad_driving_batchnorm_addrelu.h` 确认生成头文件中的属性类型，务必与这里保持一致。
    EXEC_NPU_CMD(aclnnAdDrivingBatchnormAddrelu, x_contiguous, gamma_contiguous, beta_contiguous, running_mean_contiguous,
        running_var_contiguous, identity_contiguous, epsilon, momentum, out, running_mean_out,
        running_var_out, save_mean, save_rstd);

    return std::make_tuple(out, running_mean_out, running_var_out, save_mean, save_rstd);
}
