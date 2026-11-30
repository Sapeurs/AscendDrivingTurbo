# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ReluGrad + BatchNormGradV3(training) 融合反向算子。

融合语义（C 为 dim 1，m 为每通道元素数）：

    masked_dy   = grad_relu_out * (relu_out > 0)
    xhat        = (x - save_mean) * save_rstd
    sum_dy      = Σ masked_dy
    sum_dy_xhat = Σ (masked_dy * xhat)
    dx          = weight * save_rstd * (masked_dy - sum_dy/m - xhat * sum_dy_xhat/m)
    dweight     = sum_dy_xhat
    dbias       = sum_dy

`running_mean / running_var` 仅为对齐调用方签名保留，训练反向不使用。
"""

import torch

import ad_driving._C


class RelugradBatchnormgradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_relu_out, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd):
        return ad_driving._C.npu_relugrad_batchnormgrad(
            grad_relu_out, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        # 本算子本身是训练反向算子（二阶导不在范围内）
        raise NotImplementedError(
            "RelugradBatchnormgradFunction is a fused backward-only operator; double backward is not supported."
        )


def relugrad_batchnormgrad(
    grad_relu_out: torch.Tensor,
    relu_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    save_mean: torch.Tensor,
    save_rstd: torch.Tensor,
):
    """返回 (dx, dweight, dbias)。

    - grad_relu_out / relu_out / x: [N, C, ...]，fp32，同一 shape；
    - weight / running_mean / running_var / save_mean / save_rstd: [C]，fp32；
    - 点云场景若 grad/relu 为 [N, C, L] 而 x 为 [N, C, L, 1]，这里自动补 1 维对齐后再还原。
    """
    squeeze_last = False
    if (
        x.dim() == grad_relu_out.dim() + 1
        and x.dim() == relu_out.dim() + 1
        and x.size(-1) == 1
        and x.shape[:-1] == grad_relu_out.shape
        and x.shape[:-1] == relu_out.shape
    ):
        grad_relu_out = grad_relu_out.unsqueeze(-1)
        relu_out = relu_out.unsqueeze(-1)
        squeeze_last = True

    dx, dweight, dbias = RelugradBatchnormgradFunction.apply(
        grad_relu_out, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd
    )
    if squeeze_last:
        dx = dx.squeeze(-1)
    return dx, dweight, dbias
