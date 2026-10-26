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
"""attention_step2_with_rel_pos_value_v2：段定位相对位置编码 value 聚合（参考实现同构迁移）。

API 形态（7 输入 1 输出：
attention_step2_with_rel_pos_value_v2(attn, v, index0_offsets, n_max, index1, table, rel_idx)
-> output (N, h, hdim)；backward 返回 (grad_attn, grad_v, None, None, None, grad_table, None)，
返回序同构；index0_offsets/n_max/index1/rel_idx 无梯度）。

语义：N = len(index0_offsets) - 1（output 行数 = v
dim0 透传）；段 q = [offsets[q], offsets[q+1])；CSR 良构性（offsets[0]=0/offsets[N]=M 单调）
信任调用方（与参考实现同信任模型）。

零初始化：output/grad_attn/grad_v/grad_table 桥接层 at::zeros（行为同构）。

hdim∈{16,32} 硬约束：桥接层抛 "d != 16 and d != 32"（源码 throw 语义），⛔ 禁止
静默兜底成错误结果。
"""
import torch

import ad_driving._C


class AttentionStep2WithRelPosValueV2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, v, index0_offsets, n_max, index1, table, rel_idx):
        """input: attn: (M, h), v: (N, h, C//h), index0_offsets: (N+1), n_max: int, index1: (M),
        table: (L, h, C//h, 3), rel_idx: (M, 3) -> output: (N, h, C//h)"""
        assert (
            attn.is_contiguous()
            and v.is_contiguous()
            and index0_offsets.is_contiguous()
            and index1.is_contiguous()
            and table.is_contiguous()
            and rel_idx.is_contiguous()
        )

        output = ad_driving._C.npu_attention_step2_with_rel_pos_value_v2(  # pylint: disable=unpacking-non-sequence
            attn, v, index0_offsets, index1, table, rel_idx, n_max
        )
        ctx.n_max = n_max  # bwd 复用
        ctx.save_for_backward(attn, v, index0_offsets, index1, table, rel_idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """input: grad_output: (N, h, C//h)
        -> (grad_attn: (M, h), grad_v: (N, h, C//h), None, None, None, grad_table: (L, h, C//h, 3), None)"""
        n_max = ctx.n_max
        attn, v, index0_offsets, index1, table, rel_idx = ctx.saved_tensors
        grad_output = grad_output.contiguous()  # 桥接内再断言
        assert (
            attn.is_contiguous()
            and v.is_contiguous()
            and index0_offsets.is_contiguous()
            and index1.is_contiguous()
            and table.is_contiguous()
            and rel_idx.is_contiguous()
            and grad_output.is_contiguous()
        )

        grad_attn, grad_v, grad_table = (  # pylint: disable=unpacking-non-sequence
            ad_driving._C.npu_attention_step2_with_rel_pos_value_v2_backward(
                grad_output, attn, v, index0_offsets, index1, table, rel_idx, n_max
            )
        )

        # 返回序 (grad_attn, grad_v, None, None, None, grad_table, None)（返回序同构；
        # index0_offsets/n_max/index1/rel_idx 无梯度）
        return grad_attn, grad_v, None, None, None, grad_table, None


attention_step2_with_rel_pos_value_v2 = AttentionStep2WithRelPosValueV2.apply  # 导出名
