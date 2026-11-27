"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import math

import torch
import torch_npu
from torch.autograd import Function

import ad_driving._C


class Pos2posemb2dFunction(Function):
    @staticmethod
    # pylint: disable=huawei-too-many-arguments
    def forward(ctx, pos, num_pos_feats=128, temperature=20.0):
        if pos.dtype != torch.float32:
            raise TypeError(f"pos dtype must be float32, but got {pos.dtype}")
        if pos.dim() < 1 or pos.shape[-1] != 2:
            raise ValueError(f"pos.shape[-1] must be 2 (x/y), but got: dim={pos.dim()}, "
                             f"shape[-1]={pos.shape[-1] if pos.dim() >= 1 else None}")
        num_pos_feats = int(num_pos_feats)
        if not (2 <= num_pos_feats <= 1024) or num_pos_feats % 2 != 0:
            raise ValueError(f"num_pos_feats must be even in [2, 1024], but got: {num_pos_feats}")
        temperature = float(temperature)
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, but got: {temperature}")
        # Ensure pos is contiguous and on NPU
        pos = pos.contiguous()
        ctx.num_pos_feats = num_pos_feats
        ctx.temperature = temperature
        if pos.requires_grad:
            ctx.save_for_backward(pos)
        return ad_driving._C.npu_pos2posemb2d(pos, num_pos_feats, temperature)

    @staticmethod
    def backward(ctx, grad_out):
        pos = ctx.saved_tensors[0] if ctx.needs_input_grad[0] and ctx.saved_tensors else None
        if pos is None:
            return None, None, None
        num_pos_feats = ctx.num_pos_feats
        temperature = ctx.temperature
        # 复现 forward 内部量：dim_t / vx / vy
        dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
        dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / num_pos_feats)
        ref = pos * (2 * math.pi)
        vx = ref[..., 0, None] / dim_t
        vy = ref[..., 1, None] / dim_t
        # emb_c[j] = sin(vc[j] + (j mod 2)*π/2) → d emb_c[j]/d vc[j] = j 偶 ? cos : -sin
        j = torch.arange(num_pos_feats, device=pos.device)
        even = (j % 2 == 0)
        dcos_y = torch.where(even, vy.cos(), -vy.sin())
        dcos_x = torch.where(even, vx.cos(), -vx.sin())
        gy = grad_out[..., :num_pos_feats]
        gx = grad_out[..., num_pos_feats:]
        dvy = 2 * math.pi / dim_t
        d_l_dy = (gy * dcos_y * dvy).sum(-1)
        d_l_dx = (gx * dcos_x * dvy).sum(-1)
        grad_pos = torch.stack((d_l_dx, d_l_dy), dim=-1)
        return grad_pos, None, None


npu_pos2posemb2d = Pos2posemb2dFunction.apply
