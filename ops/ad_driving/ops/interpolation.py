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
from ad_driving._C import npu_interpolation_forward
from ad_driving.ops.knn_query import knn_query

_C_ALIGN = 8


def _pad_channels(x):
    """通道对齐契约（design D4）: c % 8 != 0 时右侧零填充至 8 的倍数, 否则直通零拷贝。

    pad 通道贡献恒为零（fwd: weight * feat_pad = 0; bwd: grad_pad = 0）, 端到端 pad 域内
    计算后切片返回, 数学精确; 无跨行溢出/越界（grad_input GM 即 (m, c_pad)）。
    返回 (padded (..., c_pad) float32 contiguous, c_real)。
    """
    c_real = x.shape[-1]
    c_pad = (c_real + _C_ALIGN - 1) // _C_ALIGN * _C_ALIGN
    if c_pad == c_real:
        return x.contiguous(), c_real
    return torch.nn.functional.pad(x, (0, c_pad - c_real)).contiguous(), c_real


class Interpolation(torch.autograd.Function):
    """
    Interpolation adapts Pointcept pointops Interpolation Function for NPU.
    input: xyz (m, 3) float32, new_xyz (n, 3) float32, input/feat (m, c) float32,
           offset (b) int32, new_offset (b) int32, k int (default 3)
    output: (n, c) float32
    backward: grad wrt input/feat only —— grad_tuple = (None, None, grad_input, None, None, None)

    权重三步（recip → row_sum → normalize）在 torch 侧以 IEEE 正确舍入算子计算（TL-1:
    AscendC Div/Reciprocal 为 fast-rcp 型近似, Div(x,x)≠1, 禁在 kernel 内做权重归一化——
    NPU kernel 为纯 gather/scatter 载体, 零除法）; idx/dist 复用 ad_driving.ops.knn_query
    （1:1 语义: 距离升序, 未满位哨兵 idx=-1/dist=sqrt(1e10)）。

    双载体披露（design D3 安全超集）:
    - CUDA 载体: idx=-1（批内点数 < k 的未满位哨兵）域为 UB（v2 越界读 / v1 负索引回绕）,
      合法输入域之外无语义承诺;
    - NPU 载体: idx 全域良定义——idx ∈ (-inf, 0) ∪ [m, +inf)（含 -1 哨兵位与越界上界）一律
      贡献置零（fwd 跳过 gather 与累加 / bwd 跳过散射）;
    - 合法输入域（0 <= idx < m, undersize 批的哨兵位除外）内两载体数学一致;
      哨兵位差异为安全超集披露, 非精度缺陷。
    """

    @staticmethod
    def forward(ctx, xyz, new_xyz, input, offset, new_offset, k=None):
        k = 3 if k is None else int(k)
        assert xyz.is_contiguous() and new_xyz.is_contiguous() and input.is_contiguous()
        n, m, c_real = new_xyz.shape[0], input.shape[0], input.shape[1]
        if n == 0 or c_real == 0:
            # D6 空维度早退: n==0（knn 上游拒绝空查询点）/ c==0 不 launch——空域输出良定义,
            # backward 侧经保存的空 idx 走 kernel 零行循环 / 空通道早退, 语义一致
            idx = xyz.new_empty((0, k), dtype=torch.int32)
            weight = xyz.new_empty((0, k), dtype=torch.float32)
            ctx.save_for_backward(idx, weight)
            ctx.m, ctx.c_real = m, c_real
            return input.new_zeros((n, c_real))
        # (idx, dist) = knn_query(k, xyz, offset, new_xyz, new_offset): (n, k) int32 / (n, k) float32
        idx, dist = knn_query(k, xyz, offset, new_xyz, new_offset)
        # ── D1: 权重三步 torch 侧 IEEE 正确舍入（规格 §2 weight_formula; k=1 时 w≡1.0 精确成立）──
        dist_recip = 1.0 / (dist + 1e-8)
        norm = torch.sum(dist_recip, dim=1, keepdim=True)
        weight = dist_recip / norm
        feat_p, _ = _pad_channels(input)  # D4: c%8==0 直通 / 否则零填充
        out = ad_driving._C.npu_interpolation_forward(feat_p, idx, weight)
        ctx.save_for_backward(idx, weight)  # 规格 §4 saved_for_backward 同构
        ctx.m, ctx.c_real = m, c_real
        return out[..., :c_real]

    @staticmethod
    def backward(ctx, grad_output):
        idx, weight = ctx.saved_tensors
        m, c_real = ctx.m, ctx.c_real
        if c_real == 0:
            # D6: c==0 早退域（forward 未 launch）——梯度为空 (m, 0)
            return (None, None, grad_output.new_zeros((m, 0)), None, None, None)
        # grad_output 可能为切片视图, 先收敛 contiguous 再 pad
        g_p, _ = _pad_channels(grad_output.contiguous())
        # kernel 侧 SetAtomicAdd 原子散射累加, grad_input 由桥接 at::zeros 预零化
        grad_input = ad_driving._C.npu_interpolation_backward(g_p, idx, weight, m)
        return (None, None, grad_input[..., :c_real], None, None, None)  # 规格 grad_tuple 六元组


def interpolation(xyz, new_xyz, input, offset, new_offset, k=None):
    """v1 便捷函数（Pointcept 双轨表面对齐; k 缺省 3）: 见 Interpolation docstring。"""
    return Interpolation.apply(xyz, new_xyz, input, offset, new_offset, k)
