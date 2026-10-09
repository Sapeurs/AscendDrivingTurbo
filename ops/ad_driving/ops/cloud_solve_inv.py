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
import torch

import ad_driving._C


class CloudSolveInv(torch.autograd.Function):
    """
    CloudSolveInv computes the inverse of square matrices y = inv(x).

    x: (*, N, N) with * zero or more batch dimensions, dtype float32/float16.
    y: (*, N, N), same shape and dtype as x, satisfying x @ y = I.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = ad_driving._C.npu_cloud_solve_inv(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # grad_x = -(y^T @ grad_out @ y^T), where y = inv(x)
        (y,) = ctx.saved_tensors
        y_t = y.transpose(-1, -2)
        grad_x = -torch.matmul(y_t @ grad_out, y_t)
        return grad_x


def cloud_solve_inv(x: torch.Tensor) -> torch.Tensor:
    x = CloudSolveInv.apply(x)
    return x
