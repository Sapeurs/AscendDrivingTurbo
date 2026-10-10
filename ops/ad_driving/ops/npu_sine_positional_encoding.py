"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch
import torch_npu
from torch.autograd import Function

import ad_driving._C


class SinePositionalEncodingFunction(Function):
    @staticmethod
    # pylint: disable=huawei-too-many-arguments
    def forward(ctx, mask, num_feats, temperature=10000, scale=2 * torch.pi,
                offset=0.0, eps=1e-6, normalize=True):
        if mask.dtype != torch.float32:
            raise TypeError(f"mask dtype must be float32, but got {mask.dtype}")
        if mask.dim() != 3:
            raise ValueError(f"mask.dim() must be 3, but got: {mask.dim()}")
        # Ensure mask is contiguous and on NPU
        mask = mask.contiguous()
        pos = ad_driving._C.npu_sine_positional_encoding(
            mask, num_feats, float(temperature), float(scale),
            float(offset), float(eps), normalize
        )
        return pos


npu_sine_positional_encoding = SinePositionalEncodingFunction.apply