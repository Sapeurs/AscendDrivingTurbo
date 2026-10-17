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
"""dot_prod_with_idx NPU 算子封装（Pointcept pointops.DotProdWithIdx v1 基础版同构迁移）。

API 形态与 Pointcept pointops.dot_prod_with_idx 一致：
  前向:  dot_prod_with_idx(q, index, table, rel_idx) -> output    # 4 输入 1 输出
         q: (N, h, hdim) float32, index: (M,) int32,
         table: (L, h, hdim, 3) float32, rel_idx: (M, 3) int32, output: (M, h) float32
  反向:  返回 (grad_q, None, grad_table, None)                    # index/rel_idx 无梯度
"""
from typing import Tuple

import torch

import ad_driving._C


class DotProdWithIdx(torch.autograd.Function):
    """dot_prod_with_idx：相对位置编码点积（q · table[rel_idx] 按通道求和）。"""

    @staticmethod
    def forward(ctx, q: torch.Tensor, index: torch.Tensor, table: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        assert q.is_contiguous(), "q must be contiguous"
        assert index.is_contiguous(), "index must be contiguous"
        assert table.is_contiguous(), "table must be contiguous"
        assert rel_idx.is_contiguous(), "rel_idx must be contiguous"
        output = ad_driving._C.npu_dot_prod_with_idx(q, index, table, rel_idx)
        ctx.save_for_backward(q, index, table, rel_idx)
        return output

    @staticmethod
    def backward(  # type: ignore[override]
        ctx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, torch.Tensor, None]:
        q, index, table, rel_idx = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_q, grad_table = ad_driving._C.npu_dot_prod_with_idx_backward(  # pylint: disable=unpacking-non-sequence
            grad_output, q, index, table, rel_idx
        )
        return grad_q, None, grad_table, None


def npu_dot_prod_with_idx(
    q: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    rel_idx: torch.Tensor,
) -> torch.Tensor:
    x = DotProdWithIdx.apply(q, index, table, rel_idx)
    return x
