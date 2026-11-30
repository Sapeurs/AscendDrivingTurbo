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
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <tuple>

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t MIN_BN_DIMS = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_batchnorm_relu(
    const at::Tensor &x, const at::Tensor &weight, const at::Tensor &bias, const at::Tensor &running_mean,
    const at::Tensor &running_var, double epsilon, double momentum, bool is_training) {
    TORCH_CHECK_NPU(x);
    TORCH_CHECK_NPU(weight);
    TORCH_CHECK_NPU(bias);
    TORCH_CHECK_NPU(running_mean);
    TORCH_CHECK_NPU(running_var);

    TORCH_CHECK(x.dim() >= MIN_BN_DIMS, "x must be at least 2 dims ([N, C, ...]).");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf,
        "x must be float32/float16 (bf16 pending toolchain support).");
    const int64_t channel = x.size(1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == channel, "weight must be [C].");
    TORCH_CHECK(bias.sizes().equals(weight.sizes()), "bias must be [C].");
    TORCH_CHECK(running_mean.sizes().equals(weight.sizes()), "running_mean must be [C].");
    TORCH_CHECK(running_var.sizes().equals(weight.sizes()), "running_var must be [C].");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32.");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32.");
    TORCH_CHECK(running_mean.scalar_type() == at::kFloat, "running_mean must be float32.");
    TORCH_CHECK(running_var.scalar_type() == at::kFloat, "running_var must be float32.");
    TORCH_CHECK(epsilon > 0.0, "epsilon must be > 0.");
    TORCH_CHECK(momentum >= 0.0 && momentum <= 1.0, "momentum must be in [0, 1].");

    // 算子内部假定输入连续（与 golden 的「包装层先 contiguous」约定一致）
    auto x_contiguous = x.contiguous();
    auto weight_contiguous = weight.contiguous();
    auto bias_contiguous = bias.contiguous();
    auto running_mean_contiguous = running_mean.contiguous();
    auto running_var_contiguous = running_var.contiguous();

    auto y = at::empty(x_contiguous.sizes(), x_contiguous.options());
    // 统计量输出固定 fp32（与 OpDef InferDataType 一致），dtype 跟随 weight
    auto running_mean_out = at::empty(weight_contiguous.sizes(), weight_contiguous.options());
    auto running_var_out = at::empty(weight_contiguous.sizes(), weight_contiguous.options());
    auto save_mean = at::empty(weight_contiguous.sizes(), weight_contiguous.options());
    auto save_rstd = at::empty(weight_contiguous.sizes(), weight_contiguous.options());

    // 属性必须按标量原值传入：op_build 基于算子原型生成的 aclnn 接口中，Float 属性映射为 C 的 double、
    // Bool 属性映射为 C 的 bool，参数位置在「输入之后、输出之前」，即
    //   aclnnAdDrivingBatchnormReluGetWorkspaceSize(const aclTensor *x, ..., const aclTensor *running_var,
    //       double epsilon, double momentum, bool is_training, aclTensor *y, ..., uint64_t *workspaceSize,
    //       aclOpExecutor **executor);
    // EXEC_NPU_CMD 通过 dlsym 取值并按实参类型构造函数指针，类型不匹配不会报错：
    // 若此处传 at::Scalar（会被转换为 aclScalar*），整数/指针寄存器整体错位，aclnn 侧会把
    // aclScalar 当 aclTensor 使用，进程直接 Segmentation fault（与 AdDrivingBatchnormAddrelu 的踩坑注释同源）。
    // 可用 `grep -A5 aclnnAdDrivingBatchnormReluGetWorkspaceSize
    // self_driving/packages/vendors/customize_arch35/op_api/include/aclnn_ad_driving_batchnorm_relu.h` 核对。
    EXEC_NPU_CMD(aclnnAdDrivingBatchnormRelu, x_contiguous, weight_contiguous, bias_contiguous, running_mean_contiguous,
        running_var_contiguous, epsilon, momentum, is_training, y, running_mean_out,
        running_var_out, save_mean, save_rstd);

    return std::make_tuple(y, running_mean_out, running_var_out, save_mean, save_rstd);
}
