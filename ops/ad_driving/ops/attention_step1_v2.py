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
"""attention_step1_v2：q·k 段定位点积注意力权重（参考实现同构迁移）。

API 形态（5 输入 1 输出：
attention_step1_v2(q, k, index1, index0_offsets, n_max) -> attn (M, h)；
backward 返回 (grad_q, grad_k, None, None, None)，返回序同构；
index1/index0_offsets/n_max 无梯度）。

n_max ≤ 1024 校验对齐参考实现 assert（NPU 侧 host Tiling GRAPH_FAILED 为双保险双道报错）。
零初始化：attn/grad_q/grad_k 在桥接层 at::zeros（零初始化行为同构）。

语义：N_q = len(index0_offsets) - 1；段 q = [offsets[q], offsets[q+1])；
attn[m, h] = Σ_i q[q_idx, h, i] * k[index1[m], h, i]。
"""
import torch

import ad_driving._C


class AttentionStep1V2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, index1, index0_offsets, n_max):
        """input: q: (N, h, C//h), k: (N, h, C//h), index1: (M), index0_offsets: (N+1) -> attn: (M, h)"""
        assert (
            q.is_contiguous()
            and k.is_contiguous()
            and index0_offsets.is_contiguous()
            and index1.is_contiguous()
        )
        assert n_max <= 1024  # 上限断言（>1024 由桥接层抛异常双保险）

        N_q, h, C_div_h = q.shape
        N_k = k.shape[0]
        M = index1.shape[0]
        C = int(C_div_h * h)

        attn = ad_driving._C.npu_attention_step1_v2(q, k, index1, index0_offsets, n_max)
        ctx.N_q = N_q  # bwd 复用
        ctx.N_k = N_k
        ctx.C = C
        ctx.n_max = n_max
        ctx.save_for_backward(q, k, index0_offsets, index1)
        return attn

    @staticmethod
    def backward(ctx, grad_output):
        """input: grad_output: (M, h) -> (grad_q: (N, h, C//h), grad_k: (N, h, C//h), None, None, None)"""
        n_max = ctx.n_max
        q, k, index0_offsets, index1 = ctx.saved_tensors
        grad_output = grad_output.contiguous()  # 桥接内再断言
        assert (
            q.is_contiguous()
            and k.is_contiguous()
            and index0_offsets.is_contiguous()
            and index1.is_contiguous()
            and grad_output.is_contiguous()
        )

        grad_q, grad_k = ad_driving._C.npu_attention_step1_v2_backward(  # pylint: disable=unpacking-non-sequence
            grad_output, index1, index0_offsets, q, k, n_max
        )

        return grad_q, grad_k, None, None, None  # index1/index0_offsets/n_max 无梯度（返回序同构）


attention_step1_v2 = AttentionStep1V2.apply  # 导出名
