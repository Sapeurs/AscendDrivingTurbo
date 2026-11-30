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
"""BatchNorm(训练态) + Add + ReLU 融合算子（AdDrivingBatchnormAddrelu）。

融合语义（C 为 dim 1，m = N*H*W）：

    mu[c]   = (1/m) * Σ x[n,c,h,w]
    var[c]  = (1/m) * Σ (x - mu)^2
    rstd[c] = 1 / sqrt(var[c] + eps)
    out     = relu((x - mu) * rstd * gamma + beta + identity)

    running_mean' = (1 - momentum) * running_mean + momentum * mu
    running_var'  = (1 - momentum) * running_var  + momentum * var * m/(m-1)
    save_mean = mu, save_rstd = rstd

与 `golden/bn_add_relu_golden.py` 逐项一致；mask 口径固定为 `out > 0`（反向用）。
反向复用现成算子：`dz = dout * (out > 0)`，再走 `aten.native_batch_norm_backward`，
identity 的梯度等于 dz（单点扇出，不能漏）。
"""

from typing import Tuple

import torch

import ad_driving._C


class BatchnormAddreluFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, running_mean, running_var, identity, epsilon, momentum):
        out, running_mean_out, running_var_out, save_mean, save_rstd = ad_driving._C.npu_batchnorm_addrelu(
            x, gamma, beta, running_mean, running_var, identity, float(epsilon), float(momentum)
        )
        ctx.epsilon = float(epsilon)
        ctx.save_for_backward(x, gamma, running_mean, running_var, save_mean, save_rstd, out)
        return out, running_mean_out, running_var_out

    @staticmethod
    def backward(ctx, grad_out, grad_running_mean, grad_running_var):
        x, gamma, running_mean, running_var, save_mean, save_rstd, out = ctx.saved_tensors

        # mask 唯一口径：out > 0（不是 y > 0），必须与 forward 的 ReLU 输出保持一致
        dz = torch.where(out > 0, grad_out, torch.zeros_like(grad_out))

        # 复用现成 BatchNorm 反向；identity 分支的梯度就是 dz
        dx, dgamma, dbeta = torch.ops.aten.native_batch_norm_backward(
            dz, x, gamma, running_mean, running_var, save_mean, save_rstd,
            True, ctx.epsilon, [True, True, True],
        )
        return dx, dgamma, dbeta, None, None, dz, None, None


def batchnorm_addrelu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    identity: torch.Tensor,
    epsilon: float = 1e-5,
    momentum: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """训练态 BatchNorm + Add + ReLU 融合。

    Args:
        x: [N, C, ...]，fp32。
        gamma / beta / running_mean / running_var: [C]，fp32。
        identity: 与 x 同形，fp32（残差第二输入）。
        epsilon: BN eps，默认 1e-5。
        momentum: running 统计量 momentum，默认 0.1。

    Returns:
        (out, running_mean', running_var')；`save_mean/save_rstd` 由 backward 内部保存。
    """
    return BatchnormAddreluFunction.apply(x, gamma, beta, running_mean, running_var, identity, epsilon, momentum)


__all__ = ["BatchnormAddreluFunction", "batchnorm_addrelu"]
