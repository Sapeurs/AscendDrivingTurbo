"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch
from torch.autograd import Function
import torch.nn.functional as F
import torch_npu
import ad_driving._C


class PadReplicateFunction(Function):
    @staticmethod
    def forward(ctx, x, pad_h_l, pad_h_r, pad_w_l, pad_w_r):
        N, C1, H, W = x.shape[:4]
        y = ad_driving._C.npu_pad_replicate(x, pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        ctx.save_for_backward(x)
        ctx.pad_params = (N, C1, H, W, pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        N, C1, H, W, pad_h_l, pad_h_r, pad_w_l, pad_w_r = ctx.pad_params
        grad_x = ad_driving._C.npu_pad_replicate_backward(grad_y, N, C1, H, W,
                                                 pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        return grad_x, None, None, None, None


pad_replicate = PadReplicateFunction.apply
