__all__ = [
    "dvr",
    "dvr_render",
    "npu_bbox_overlaps",
    "npu_rotate",
    "sigmoid_focal_loss",
    "SparseConv3d",
    "SparseMaxPool3d",
    "unique_voxel",
    "bev_pool_v3",
    "scatter_min",
    "npu_gru_forward",
    "cloud_solve_inv",
    "solve_triangular",
    "farthest_point_sampling",
    "npu_sine_positional_encoding",
    "npu_pos2posemb2d",
    "knn_query",
    "grouping",
    "kinectics",
    "collision_segment",
    "collision_segment_lane",
    "collision_segment_occ",
    "l2_distance",
    "nms_rotated",
    "nms_rotated_dist",
    "NmsRotatedDistModel",
    "batched_nms",
    "BatchedNmsModel",
    "npu_pad_replicate",
    "npu_max_pool2d",
    "npu_lmax",
    "npu_lmin",
    "npu_local_max_min",
    "in_group_inds",
    "gauss_focal_loss",
	"npu_dot_prod_with_idx",
    "bincount",
    "npu_fake_tensor_quant",
    "npu_fake_tensor_quant_inplace",
    "npu_fake_tensor_quant_with_axis",
	"interpolation",
    "npu_roi_align_rotated",
    "delta2bbox",
    "batch_norm_elemt_backward",
    "batchnorm_addrelu",
    "batchnorm_relu",
    "diff_giou_rotation",
    "get_valid_ratio",
    "_get_valid_ratio",
    "get_valid_ratio_ref",
    "loss_by_feat",
    "loss_by_feat_targets",
    "build_targets_for_loss",
    "is_supported",
    "LossByFeatOpConfig",
    "relugrad_batchnormgrad",
    "steer_acc_integrate",
    "sa_predict",
    "max_freespace_cal",
    "max_freespace_region_weights"
]

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                         Built-in Dependencies                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# Pre-import torch and torch_npu to ensure they are available for ad_driving.
# This prevents errors when users forget to import these modules before using ad_driving.
import torch  # noqa: F401
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401


import os
import warnings

from .get_chip_info import Dsmi_dc_Func

import ad_driving._C

from .ops.dvr import dvr
from .ops.dvr_render import dvr_render
from .ops.npu_bbox_overlaps import npu_bbox_overlaps
from .ops.npu_rotate import npu_rotate
from .ops.sigmoid_focal_loss import sigmoid_focal_loss
from .modules.sparse_pool import SparseMaxPool3d
from .modules.sparse_modules import SparseConvTensor, SparseModule, SparseSequential
from .modules.sparse_conv import SparseConv3d
from .ops.bev_pool_v3 import bev_pool_v3
from .ops.scatter_min import scatter_min
from .ops.gru import npu_gru_forward
from .ops.cloud_solve_inv import cloud_solve_inv
from .ops.solve_triangular import solve_triangular
from .ops.npu_sine_positional_encoding import npu_sine_positional_encoding
from .ops.npu_pos2posemb2d import npu_pos2posemb2d
from .ops.knn_query import knn_query
from .ops.grouping import grouping
from .ops.collision_segment import collision_segment, collision_segment_lane, collision_segment_occ
from .ops.l2_distance import l2_distance
from .ops.nms_rotated_dist import nms_rotated_dist, NmsRotatedDistModel
from .ops.nms_rotated import nms_rotated
from .ops.pad_replicate import pad_replicate
from .ops.max_pool2d import npu_max_pool2d, npu_lmax, npu_lmin, npu_local_max_min
from .ops.in_group_inds import in_group_inds
from .ops.gauss_focal_loss import gauss_focal_loss
from .ops.dot_prod_with_idx import npu_dot_prod_with_idx
from .ops.bincount import bincount
from .ops.fake_tensor_quant import npu_fake_tensor_quant, npu_fake_tensor_quant_inplace, npu_fake_tensor_quant_with_axis
from .ops.farthest_point_sampling import farthest_point_sampling
from .ops.batched_nms import batched_nms, BatchedNmsModel
from .ops.kinectics import kinectics
from .ops.interpolation import Interpolation, interpolation
from .ops.npu_roi_align_rotated import NpuRoIAlignRotatedFunction, npu_roi_align_rotated
from ._C import unique_voxel
from .ops.delta2bbox import delta2bbox
from .ops.bbox2delta import bbox2delta
from .ops.batch_norm_elemt_backward import batch_norm_elemt_backward
from .ops.batchnorm_addrelu import batchnorm_addrelu
from .ops.batchnorm_relu import batchnorm_relu
from .ops.diff_giou_rotation import diff_giou_rotation, rotated_iou_loss
from .ops.get_valid_ratio import get_valid_ratio, _get_valid_ratio, get_valid_ratio_ref  # noqa: F401
from .ops.loss_by_feat import (  # noqa: F401
    LossByFeatOpConfig,
    build_targets_for_loss,
    is_supported,
    loss_by_feat,
)

# Public entry used by the head's fused branch (same name as the reference
# package, so the call site does not change).
loss_by_feat_targets = build_targets_for_loss

from .ops.relugrad_batchnormgrad import relugrad_batchnormgrad
from .ops.steer_acc_integrate import steer_acc_integrate, sa_predict
from .ops.max_freespace_cal import max_freespace_cal, max_freespace_region_weights

def _set_env():
    ad_driving_root = os.path.dirname(os.path.abspath(__file__))

    # 默认配置
    customize = "customize"
    opapi_name = "libcust_opapi.so"

    try:
        dsmi = Dsmi_dc_Func()
        soc_version = dsmi.chip_version_h()
        # 判断是否为A5
        if soc_version and ("95" in soc_version or soc_version == "Ascend950PR"):
            # arch35 专用包缺失时回退通用 customize 包（dynamic TBE kernel 可跨架构执行）
            if os.path.exists(os.path.join(ad_driving_root, "packages", "vendors", "customize_arch35")):
                customize = "customize_arch35"
                opapi_name = "libcust_opapi_arch35.so"
    except Exception:
        warnings.warn("Failed to get chip version, falling back to default logic.")

    # 根据 customize 选择路径
    ad_driving_opp_path = os.path.join(ad_driving_root, "packages", "vendors", customize)

    ascend_custom_opp_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    if ascend_custom_opp_path:
        new_path = ad_driving_opp_path + ":" + ascend_custom_opp_path
    else:
        new_path = ad_driving_opp_path
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = new_path

    ad_driving_op_api_so_path = os.path.join(ad_driving_opp_path, "op_api", "lib", opapi_name)
    ad_driving._C._init_op_api_so_path(ad_driving_op_api_so_path)


_set_env()
