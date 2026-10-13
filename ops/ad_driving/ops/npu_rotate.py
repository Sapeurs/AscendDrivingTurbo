"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch
 
import ad_driving._C
 
 
class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, angle):
        res_x, res_y = ad_driving._C.npu_rotate(x, y, angle)
        return res_x, res_y
 
    @staticmethod
    def backward(ctx, grad_res_x, grad_res_y):
        return None, None, None
 
 
def npu_rotate(x, y, angle):
    """
    Rotate 2D coordinates by a given angle.
 
    Args:
        x (torch.Tensor): Input tensor with shape (N,) containing x coordinates.
        y (torch.Tensor): Input tensor with shape (N,) containing y coordinates.
        angle (float): Rotation angle in radians.
 
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Rotated coordinates (res_x, res_y).
 
    Usage:
        >>> import torch
        >>> import ad_driving
        >>> x = torch.tensor([1.0, 0.0, 1.0])
        >>> y = torch.tensor([0.0, 1.0, 0.0])
        >>> angle = 3.14159265 / 2  # 90 degrees
        >>> res_x, res_y = ad_driving.npu_rotate(x, y, angle)
    """
    return Rotate.apply(x, y, angle)