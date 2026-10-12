"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
 
import torch
import torch_npu
from torch.autograd import Function
 
import ad_driving._C
 
 
class DVRRender(Function):
    @staticmethod
    def forward(ctx, sigma, origin, points, tindex, loss_name="l2"):
        sigma = sigma.contiguous()
        origin = origin.contiguous()
        points = points.contiguous()
        tindex = tindex.contiguous()
 
        pred_dist, gt_dist, path_buf = ad_driving._C.npu_dvr_render(
            sigma, origin, points, tindex)
        ctx.save_for_backward(sigma, path_buf, pred_dist, gt_dist)
        ctx.loss_name = loss_name
        return pred_dist, gt_dist
 
    @staticmethod
    def backward(ctx, grad_pred, grad_gt):
        sigma, path_buf, pred_dist, gt_dist = ctx.saved_tensors
        grad_sigma = ad_driving._C.npu_dvr_render_grad(
            sigma, path_buf, pred_dist, gt_dist, ctx.loss_name)
        return grad_sigma, None, None, None, None
 
 
def dvr_render(sigma, origin, points, tindex, loss_name="l2"):
    r"""
    Differentiable Volumetric Rendering (DVR) forward pass with gradient computation.
 
    Performs ray marching through a 3D voxel density field using the 3D DDA
    voxel traversal algorithm, computes the expected ray distance via the volume
    rendering equation, and also computes the gradient of the loss with respect
    to sigma (d(loss)/d(sigma)).
 
    The forward and backward are implemented as two separate NPU kernels:
    - DVRRender (forward): DDA traversal + volume rendering → pred_dist, gt_dist, path_buf
    - DVRRenderGrad (backward): reads path_buf trajectory + reverse scan → grad_sigma
 
    Uses standard PyTorch autograd: `forward()` returns (pred_dist, gt_dist),
    `backward()` receives upstream gradients and returns grad_sigma.
 
    Args:
        sigma (Tensor): Voxel density field of shape `[N, T, H, L, W]`, float32.
        origin (Tensor): Ray origins (camera positions) of shape `[N, T, 3]`, float32.
        points (Tensor): Ray end points of shape `[N, M, 3]`, float32.
        tindex (Tensor): Time index for each ray of shape `[N, M]`, int32. Values
            less than 0 indicate invalid (padded) points.
        loss_name (str): Loss function type for gradient computation. One of
            "l2" (default), "l1", "bce", or "absrel".
 
    Returns:
        Tuple[Tensor, Tensor]: A tuple of (pred_dist, gt_dist).
            - pred_dist: Expected ray distance of shape `[N, M]`, float32.
            - gt_dist: Ground truth depth of shape `[N, M]`, float32.
            grad_sigma is returned via autograd backward.
 
    Constraints:
        - All tensors must be on NPU.
        - tindex must be int32.
        - Single ray max steps DVR_MAX_D = 1446.
        - Supports static (T=1) and dynamic (T>1) scenes.
 
    Example:
        >>> import torch
        >>> import ad_driving
        >>> N, M, T, H, L, W = 2, 1000, 1, 200, 200, 200
        >>> sigma = torch.rand(N, T, H, L, W, dtype=torch.float32).npu()
        >>> origin = torch.rand(N, T, 3, dtype=torch.float32).npu()
        >>> points = torch.rand(N, M, 3, dtype=torch.float32).npu()
        >>> tindex = torch.zeros(N, M, dtype=torch.int32).npu()
        >>> pred_dist, gt_dist = ad_driving.dvr_render(sigma, origin, points, tindex, "l2")
    """
    return DVRRender.apply(sigma, origin, points, tindex, loss_name)