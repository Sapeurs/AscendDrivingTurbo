# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""attention_step2：索引加权 value 散射聚合（参考实现同构迁移）。

API 形态（4 输入 1 输出，backward 返回
(grad_attn, grad_v, None, None)，返回序同构）。

N_q 语义（方案 A）：N_q = index0.max().item() + 1（同位同语义，
host 同步点保留）；⚠ N_q 是"输出行数"而非调用方 N——两者仅在最大索引 = N-1 时相等。
M=0：不显式短路，index0.max() 空张量异常路径同构（算子契约 M >= 1）。
"""
import torch

import ad_driving._C


class AttentionStep2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, v, index0, index1):
        """input: attn: (M, h), v: (N, h, C//h), index0: (M), index1: (M) -> output: (N_q, h, C//h)"""
        assert (
            attn.is_contiguous()
            and v.is_contiguous()
            and index0.is_contiguous()
            and index1.is_contiguous()
        )

        M, h = attn.shape
        N_q = index0.max().item() + 1  # host 同步点保持（M=0 空张量异常同构）
        N_v, h, C_div_h = v.shape
        C = int(C_div_h * h)

        output = ad_driving._C.npu_attention_step2(attn, v, index0, index1, N_q, M, h, C)
        ctx.M = M  # bwd 复用

        ctx.save_for_backward(attn, v, index0, index1)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """input: grad_output: (N_q, h, C//h) -> (grad_attn: (M, h), grad_v: (N, h, C//h), None, None)"""
        M = ctx.M
        attn, v, index0, index1 = ctx.saved_tensors
        N_v = v.shape[0]
        N_q, h, C_div_h = grad_output.shape  # bwd N_q 从 grad_output.shape 取，无 host 同步
        C = h * C_div_h

        grad_output = grad_output.contiguous()  # 桥接内再断言
        assert (
            attn.is_contiguous()
            and v.is_contiguous()
            and index0.is_contiguous()
            and index1.is_contiguous()
            and grad_output.is_contiguous()
        )

        grad_attn, grad_v = ad_driving._C.npu_attention_step2_backward(  # pylint: disable=unpacking-non-sequence
            grad_output, attn, v, index0, index1, N_q, M, h, C
        )

        return grad_attn, grad_v, None, None  # index0/index1 无梯度（返回序同构）


attention_step2 = AttentionStep2.apply  # 导出名
