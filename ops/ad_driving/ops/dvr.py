"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
 
import torch
import torch_npu
from torch.autograd import Function
 
import ad_driving._C
 
 
class DVR(Function):
    @staticmethod
    def forward(ctx, sigma, origin, points, tindex, phase_name="train"):
        sigma = sigma.contiguous()
        origin = origin.contiguous()
        points = points.contiguous()
        tindex = tindex.contiguous()
 
        pred_dist, gt_dist = ad_driving._C.npu_dvr(
            sigma, origin, points, tindex, phase_name)
        return pred_dist, gt_dist
 
 
def dvr(sigma, origin, points, tindex, phase_name="train"):
    r"""
    Differentiable Volumetric Rendering (DVR) forward pass.
 
    Performs ray marching through a 3D voxel density field using the 3D DDA
    voxel traversal algorithm, and computes the expected ray distance via
    the volume rendering equation.
 
    Args:
        sigma (Tensor): Voxel density field of shape `[N, T, H, L, W]`, float32.
            N is batch size, T is the number of time steps (T=1 for static
            scenes), and H/L/W are the voxel grid dimensions.
        origin (Tensor): Ray origins (camera positions) of shape `[N, T, 3]`, float32.
        points (Tensor): Ray end points of shape `[N, M, 3]`, float32, where M
            is the number of rays per batch.
        tindex (Tensor): Time index for each ray of shape `[N, M]`, int32. Values
            less than 0 indicate invalid (padded) points.
        phase_name (str): "train" or "test". In train mode, ground truth distances
            are clipped to the voxel grid boundary.
 
    Returns:
        Tuple[Tensor, Tensor]: A tuple of (pred_dist, gt_dist), each of shape
        `[N, M]`, float32. pred_dist is the expected ray distance (predicted
        depth), gt_dist is the ground truth depth.
 
    Constraints:
        - All tensors must be on NPU.
        - tindex must be int32.
        - H + L + W <= 1446 (MAX_D).
        - Supports static (T=1) and dynamic (T>1) scenes.
 
    Example:
        >>> import torch
        >>> import ad_driving
        >>> N, M, T, H, L, W = 2, 1000, 1, 200, 200, 200
        >>> sigma = torch.rand(N, T, H, L, W, dtype=torch.float32).npu()
        >>> origin = torch.rand(N, T, 3, dtype=torch.float32).npu()
        >>> points = torch.rand(N, M, 3, dtype=torch.float32).npu()
        >>> tindex = torch.zeros(N, M, dtype=torch.int32).npu()
        >>> pred_dist, gt_dist = ad_driving.dvr(sigma, origin, points, tindex, "train")
    """
    return DVR.apply(sigma, origin, points, tindex, phase_name)