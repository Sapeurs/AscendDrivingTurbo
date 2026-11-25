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

at::Tensor batch_norm_elemt_backward(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& invstd, const c10::optional<at::Tensor>& weight,
    const at::Tensor& sum_dy, const at::Tensor& sum_dy_xmu, const at::Tensor& count)
{
    at::Tensor gradOutContiguous = grad_out.contiguous();
    at::Tensor inputContiguous = input.contiguous();
    // Cast mean/invstd/weight to fp32 to match OpDef DT_FLOAT constraint
    at::Tensor meanContiguous = (mean.scalar_type() == at::kFloat) ? mean.contiguous() : mean.to(at::kFloat).contiguous();
    at::Tensor invstdContiguous = (invstd.scalar_type() == at::kFloat) ? invstd.contiguous() : invstd.to(at::kFloat).contiguous();

    // Precompute meanDy = sum_dy / sum(count) and meanDyXmu = sum_dy_xmu / sum(count)
    // to match aclnnBatchNormElemtBackward's MeanByCounter logic.
    // count is a per-channel tensor with identical values; sum(count) gives total element count.
    at::Tensor countSum = count.to(at::kFloat).sum();
    at::Tensor meanDy = sum_dy.to(at::kFloat) / countSum;
    at::Tensor meanDyXmu = sum_dy_xmu.to(at::kFloat) / countSum;

    at::Tensor countContiguous;
    if (count.scalar_type() != at::kInt) {
        countContiguous = count.to(at::kInt).contiguous();
    } else {
        countContiguous = count.contiguous();
    }

    at::Tensor gradInput = at::empty_like(gradOutContiguous);

    const at::Tensor& weightTensor = c10::value_or_else(weight, [] { return at::Tensor(); });
    at::Tensor weightContiguous;
    if (weightTensor.defined()) {
        weightContiguous = (weightTensor.scalar_type() == at::kFloat) ? weightTensor.contiguous() : weightTensor.to(at::kFloat).contiguous();
    }

    EXEC_NPU_CMD(aclnnAdBatchNormElemtBackward,
        gradOutContiguous, inputContiguous, meanContiguous, invstdContiguous,
        weightContiguous, meanDy, meanDyXmu, countContiguous,
        gradInput);

    return gradInput;
}
