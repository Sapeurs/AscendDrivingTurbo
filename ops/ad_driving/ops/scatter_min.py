"""
Copyright (c) OpenMMLab. All rights reserved.
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
 
import torch
import torch_npu
from torch.autograd import Function
 
import ad_driving._C
 
 
class ScatterMinFunction(Function):
    @staticmethod
    def forward(ctx, updates, indices, out=None):
        func = ad_driving._C.scatter_min
        out, argmin = func(updates, indices, out)
        ctx.save_for_backward(argmin, updates)
        return out, argmin
 
    @staticmethod
    def backward(ctx, grad_output, grad_argmin):
        argmin, updates = ctx.saved_tensors
 
        device = argmin.device
        grad_updates_index0 = argmin.unsqueeze(-1)
        grad_updates_index1 = (
            torch.tile(torch.arange(0, argmin.shape[1]), argmin.shape[0:1:1])
            .reshape(argmin.shape)
            .unsqueeze(-1)
            .to(device)
        )
        grad_updates_indices = torch.concat((grad_updates_index0, grad_updates_index1), -1).to(device)
        grad_updates_indices_uss = (
            grad_updates_indices[..., 0] * grad_updates_indices.shape[1] + grad_updates_indices[..., 1]
        )
        num_segments = torch.tensor(updates.shape[0] * updates.shape[1]).to(device)
 
        grad = ad_driving._C.scatter_min_backward(grad_output, grad_updates_indices_uss, num_segments)
 
        return grad.reshape(updates.shape), None, None
 
 
scatter_min = ScatterMinFunction.apply