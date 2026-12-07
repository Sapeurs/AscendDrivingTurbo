// Copyright 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Ported from DrivingSDK sigmoid_focal_loss (with log-sum-exp fp16 stability fix).
// Op names use Ad prefix (AdSigmoidFocalLoss / AdSigmoidFocalLossGrad) to avoid
// collision with DrivingSDK's aclnnSigmoidFocalLossV1 in the shared vendor registry.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
std::pair<at::Tensor, at::Tensor> make_target_weight(
    const at::Tensor &input, const at::Tensor &target, const at::Tensor &weight)
{
    int64_t n_class = input.size(1);
    at::Tensor target_y;
    if (n_class == 1) {
        target_y = at::reshape(target, input.sizes());
        target_y = at::mul(target_y, -1.0);
        target_y = at::add(target_y, 1.0);
    } else {
        target_y = at::one_hot(target, n_class);
    }
    target_y = target_y.to(at::kInt);

    int64_t weight_size = weight.size(0);
    at::Tensor weight_y = at::ones_like(input);
    if (weight_size > 0) {
        at::Tensor weight_selected = weight.gather(0, target);
        weight_selected = weight_selected.unsqueeze(1);
        weight_y = weight_selected.expand_as(input);
    }
    return {target_y, weight_y};
}
} // namespace

void sigmoid_focal_loss(const at::Tensor &input, const at::Tensor &target, const at::Tensor &weight,
    const at::Tensor &output, double gamma, double alpha)
{
    auto tw = make_target_weight(input, target, weight);
    EXEC_NPU_CMD(aclnnAdSigmoidFocalLoss, input, tw.first, tw.second, gamma, alpha, output);
}

void sigmoid_focal_loss_backward(const at::Tensor &input, const at::Tensor &target, const at::Tensor &weight,
    const at::Tensor &grad_input, double gamma, double alpha)
{
    auto tw = make_target_weight(input, target, weight);
    EXEC_NPU_CMD(aclnnAdSigmoidFocalLossGrad, input, tw.first, tw.second, gamma, alpha, grad_input);
}
