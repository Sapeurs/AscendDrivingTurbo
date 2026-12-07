"""
DynamicScatter for (z, y, x) voxel coordinates (the mmdet3d / mmcv convention).

All device work is done by kernels of this package that read the (z, y, x) coordinates directly,
so no column flip / permute of `coors` is needed on the host.
"""
import torch
from torch.autograd import Function

import ad_driving._C


class DynamicScatterZyxFunction(Function):
    @staticmethod
    # 'pylint: disable=too-many-arguments
    def forward(ctx, feats, coors, reduce_type):
        voxel_feats, voxel_coors, compare_mask, prefix_sum_point_per_voxel, argsort_coor = \
            ad_driving._C.dynamic_scatter_zyx(feats.contiguous(), coors.contiguous(), reduce_type)
        ctx.reduce_type = reduce_type
        ctx.feats_shape = feats.shape
        ctx.save_for_backward(prefix_sum_point_per_voxel, argsort_coor, compare_mask)
        ctx.mark_non_differentiable(voxel_coors)
        return voxel_feats, voxel_coors

    @staticmethod
    def backward(ctx, grad_voxel_feats, grad_voxel_coors=None):
        (prefix_sum_point_per_voxel, argsort_coor, compare_mask) = ctx.saved_tensors
        grad_point_feats = torch.zeros(ctx.feats_shape, dtype=grad_voxel_feats.dtype, device=grad_voxel_feats.device)
        ad_driving._C.dynamic_scatter_zyx_grad(
            grad_point_feats,
            grad_voxel_feats.contiguous(),
            prefix_sum_point_per_voxel,
            argsort_coor,
            compare_mask,
            ctx.reduce_type,
        )
        return grad_point_feats, None, None


def dynamic_scatter_zyx(feats, coors, reduce_type="max"):
    """
    Args:
        feats: [N, C] float32, per-point features.
        coors: [N, 3] int32 voxel coordinates ordered as (z, y, x), no batch index.
              Supported range: 0 <= x, y < 2048, 0 <= z < 512.
              Points with any negative coordinate are discarded (behaviour of AdDrivingUniqueVoxel).
        reduce_type: "max", "mean" or "sum".
    Returns:
        (voxel_feats [M, C] float32, voxel_coors [M, 3] int32 in (z, y, x) order), voxels sorted by (z, y, x).
    """
    if torch.numel(feats) == 0 or torch.numel(coors) == 0:
        raise Exception("Error! Input Tensor cannot be an empty tensor.\n")  # pylint: disable=broad-exception-raised
    if reduce_type not in ("max", "sum", "mean"):
        raise ValueError("reduce_type should be 'max', 'sum' or 'mean', but now is %s." % reduce_type)
    return DynamicScatterZyxFunction.apply(feats, coors, reduce_type)
