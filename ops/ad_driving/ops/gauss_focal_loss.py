"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
Modification by: Huawei Developers
Modification date: 2026-07-06
Modification Description:
Modification 1. Add support for Ascend NPU
"""

import torch
import torch_npu
from torch.autograd import Function
from torch.autograd.function import once_differentiable

import ad_driving._C

class GaussFocalLossFunction(Function):
    @staticmethod
    def forward(
        ctx,
        pred: torch.Tensor,
        gaussian_target: torch.Tensor,
        alpha: float = 2.0,
        gamma: float = 4.0,
        pos_weight: float = 1.0,
        neg_weight: float = 1.0,
    ) -> torch.Tensor:
        if pred.shape != gaussian_target.shape:
            raise Exception(
                "pred and gaussian_target must have the same shape, got pred="
                + str(pred.shape)
                + " vs gaussian_target="
                + str(gaussian_target.shape)
            )
        if pred.dtype != gaussian_target.dtype:
            raise Exception(
                "pred and gaussian_target must have the same dtype, got pred="
                + str(pred.dtype)
                + " vs gaussian_target="
                + str(gaussian_target.dtype)
            )

        ctx.alpha = float(alpha)
        ctx.gamma = float(gamma)
        ctx.pos_weight = float(pos_weight)
        ctx.neg_weight = float(neg_weight)
        
        ctx.eps = 1e-7

        output = ad_driving._C.gauss_focal_loss(
            pred, gaussian_target, ctx.alpha, ctx.gamma,
            ctx.pos_weight, ctx.neg_weight, ctx.eps
        )
        ctx.save_for_backward(pred, gaussian_target)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        pred, gaussian_target = ctx.saved_tensors
        grad_pred = ad_driving._C.gauss_focal_loss_grad(
            pred, gaussian_target, grad_output.contiguous(),
            ctx.alpha, ctx.gamma, ctx.pos_weight, ctx.neg_weight, ctx.eps
        )
        return grad_pred, None, None, None, None, None


def gauss_focal_loss(
    pred: torch.Tensor,
    gaussian_target: torch.Tensor,
    alpha: float = 2.0,
    gamma: float = 4.0,
    reduction: str = 'mean',
    avg_factor: float = None,
    pos_weight: float = 1.0,
    neg_weight: float = 1.0,
    weight: torch.Tensor = None,  
) -> torch.Tensor:
    """Gauss Focal Loss 接口函数，完美对齐 mmdet 标准签名，支持空间/通道级加权。"""
    
    # 1. 以“位置参数”形式调用 Function.apply，规避 PyTorch 限制并传参给 C++ 侧
    # 注意：底层 C++ 算子依然只计算基本的 loss 矩阵
    loss = GaussFocalLossFunction.apply(
        pred, gaussian_target, alpha, gamma, pos_weight, neg_weight
    )
    
    # 2. 如果外部传入了 weight，进行逐元素/通道乘积加权
    if weight is not None:
        loss = loss * weight
    
    # 3. 在 Python 侧根据 mmdet 标准规范处理 reduction 和 avg_factor
    if avg_factor is not None:
        # mmdet 规范：如果传入了 avg_factor，则将 loss 先求和，再除以 avg_factor
        loss = loss.sum() / avg_factor
    elif reduction == 'mean':
        loss = loss.mean()
    elif reduction == 'sum':
        loss = loss.sum()
        
    return loss