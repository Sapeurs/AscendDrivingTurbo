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
"""dot_prod_with_idx_v3 NPU 算子封装（参考实现同构迁移）。

API 形态逐参一致：
  前向:  dot_prod_with_idx_v3(q, index_q_offsets, n_max, k, index_k, table_q, table_k, rel_idx) -> output
         q/k: (N, h, hdim) float32, index_q_offsets: (N+1,) int32, n_max: int（兼容保留）,
         index_k: (M,) int32, table_q/table_k: (L, h, hdim, 3) float32, rel_idx: (M, 3) int32
         output: (M, h) float32
  反向:  返回 (grad_q, None, None, grad_k, None, grad_table_q, grad_table_k, None)
         （逐位对齐：q/k/table_q/table_k 有梯度，其余无梯度）
"""
from typing import Tuple

import torch

import ad_driving._C


class DotProdWithIdxV3(torch.autograd.Function):
    """dot_prod_with_idx_v3：相对位置编码点积（q·tq + k·tk，table 按 rel_idx 三路合成）。"""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        q: torch.Tensor,
        index_q_offsets: torch.Tensor,
        n_max: int,
        k: torch.Tensor,
        index_k: torch.Tensor,
        table_q: torch.Tensor,
        table_k: torch.Tensor,
        rel_idx: torch.Tensor,
    ) -> torch.Tensor:
        assert q.is_contiguous(), "q must be contiguous"
        assert index_q_offsets.is_contiguous(), "index_q_offsets must be contiguous"
        assert k.is_contiguous(), "k must be contiguous"
        assert index_k.is_contiguous(), "index_k must be contiguous"
        assert table_q.is_contiguous(), "table_q must be contiguous"
        assert table_k.is_contiguous(), "table_k must be contiguous"
        assert rel_idx.is_contiguous(), "rel_idx must be contiguous"
        output = ad_driving._C.npu_dot_prod_with_idx_v3(
            q, index_q_offsets, n_max, k, index_k, table_q, table_k, rel_idx
        )
        # save_for_backward 七张量 + n_max（host int，ctx 直存）
        ctx.save_for_backward(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx)
        ctx.n_max = n_max
        return output

    @staticmethod
    def backward(  # type: ignore[override]
        ctx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, torch.Tensor, None, torch.Tensor, torch.Tensor, None]:
        q, index_q_offsets, k, index_k, table_q, table_k, rel_idx = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        # pylint: disable=unpacking-non-sequence
        grad_q, grad_k, grad_table_q, grad_table_k = ad_driving._C.npu_dot_prod_with_idx_v3_grad(
            grad_output, q, index_q_offsets, ctx.n_max, k, index_k, table_q, table_k, rel_idx
        )
        # 返回序与 forward 形参一一对应（逐位对齐）
        return grad_q, None, None, grad_k, None, grad_table_q, grad_table_k, None


def dot_prod_with_idx_v3(
    q: torch.Tensor,
    index_q_offsets: torch.Tensor,
    n_max: int,
    k: torch.Tensor,
    index_k: torch.Tensor,
    table_q: torch.Tensor,
    table_k: torch.Tensor,
    rel_idx: torch.Tensor,
) -> torch.Tensor:
    x = DotProdWithIdxV3.apply(q, index_q_offsets, n_max, k, index_k, table_q, table_k, rel_idx)
    return x
