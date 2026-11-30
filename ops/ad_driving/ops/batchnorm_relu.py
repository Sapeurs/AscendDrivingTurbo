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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BatchNorm(训练/推理) + ReLU 融合算子（AdDrivingBatchnormRelu）。

融合语义（x 按 [N, C, inner] 解释，inner = prod(shape[2:])，参数按通道）：

    训练态：
        mean = x.mean((0, 2..));  var = x.var((0, 2..), unbiased=False)
        rstd = 1 / sqrt(var + eps)
        running_mean' = (1 - momentum) * running_mean + momentum * mean
        running_var'  = (1 - momentum) * running_var + momentum * var * n/(n-1)   # 无偏，对齐 torch
        save_mean = mean, save_rstd = rstd
        y = relu((x - mean) * rstd * weight + bias)
    推理态（is_training=False）：
        mean/rstd 取自 running_mean/running_var；save_mean/save_rstd 输出对应 running 统计量，
        running_*_out 原样回拷。

反向复用现成算子：`dz = dout * (y > 0)`，再走 `aten.native_batch_norm_backward`。
`num_batches_tracked` 的自增与 momentum=None（累积平均 1/num_batches_tracked）由调用方
（模块封装层）负责，本函数只接收标量 momentum。
"""

from typing import Tuple

import torch

import ad_driving._C


class BatchnormReluFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, running_mean, running_var, epsilon, momentum, is_training):
        y, running_mean_out, running_var_out, save_mean, save_rstd = ad_driving._C.npu_batchnorm_relu(
            x, weight, bias, running_mean, running_var, float(epsilon), float(momentum), bool(is_training)
        )
        ctx.epsilon = float(epsilon)
        ctx.is_training = bool(is_training)
        ctx.save_for_backward(x, weight, running_mean, running_var, save_mean, save_rstd, y)
        return y, running_mean_out, running_var_out, save_mean, save_rstd

    @staticmethod
    def backward(ctx, grad_out, grad_running_mean, grad_running_var, grad_save_mean, grad_save_rstd):
        x, weight, running_mean, running_var, save_mean, save_rstd, y = ctx.saved_tensors

        # mask 唯一口径：y > 0（等价于归一化输出 > 0）
        dz = torch.where(y > 0, grad_out, torch.zeros_like(grad_out))

        # 复用现成 BatchNorm 反向；训练/推理都支持（推理态用 save_mean/save_rstd 回传值）
        dx, dweight, dbias = torch.ops.aten.native_batch_norm_backward(
            dz, x, weight, running_mean, running_var, save_mean, save_rstd,
            ctx.is_training, ctx.epsilon, [True, True, True],
        )
        return dx, dweight, dbias, None, None, None, None, None


def batchnorm_relu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    epsilon: float = 1e-5,
    momentum: float = 0.1,
    is_training: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BatchNorm + ReLU 融合。

    Args:
        x: [N, C, ...]，fp32/fp16/bf16。
        weight / bias / running_mean / running_var: [C]，fp32。
        epsilon: BN eps，默认 1e-5。
        momentum: running 统计量 momentum，默认 0.1。
        is_training: 训练态开关，默认 True。

    Returns:
        (y, running_mean', running_var', save_mean, save_rstd)；后两者供反向与调试使用。
    """
    return BatchnormReluFunction.apply(
        x, weight, bias, running_mean, running_var, epsilon, momentum, is_training
    )


__all__ = ["BatchnormReluFunction", "batchnorm_relu"]
