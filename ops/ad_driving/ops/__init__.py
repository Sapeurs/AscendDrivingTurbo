"""
MX Driving operators - Empty module
Add your custom operator Python interfaces here.
"""

# Example:
# from .your_operator import your_operator_func

from .cloud_solve_inv import cloud_solve_inv  # noqa: F401
from .delta2bbox import delta2bbox  # noqa: F401
from .bbox2delta import bbox2delta  # noqa: F401
from .bev_pool_v3 import bev_pool_v3  # noqa: F401
from .collision_segment import collision_segment, collision_segment_lane, collision_segment_occ # noqa: F401
from .grouping import grouping  # noqa: F401
from .knn_query_and_group import knn_query_and_group  # noqa: F401  (单 OpDef 融合 KNN+分组复合封装)
from .queryandgroup import queryandgroup  # noqa: F401
from .fake_tensor_quant import npu_fake_tensor_quant, npu_fake_tensor_quant_inplace, npu_fake_tensor_quant_with_axis  # noqa: F401

# 修复记录：函数与子模块同名——原 `from .dot_prod_with_idx_v3 import dot_prod_with_idx_v3`
# 以函数覆盖包属性、遮蔽同名子模块，使调用方 `ad_driving.ops.dot_prod_with_idx_v3.DotProdWithIdxV3`
# （tests/torch/test_dot_prod_with_idx_v3.py）抛 AttributeError。现保留子模块为包属性（类可达），
# 并以别名导出原函数 + 子模块 __call__ 委托，兼容既有两种姿势：
#   函数调用 ad_driving.ops.dot_prod_with_idx_v3(...)（同脚本 L78/L91）与别名 dot_prod_with_idx_v3_fn。
# knn_query 为同名函数/子模块，同款处理（clean code P0：补齐导出，两种访问姿势均可用）。
def _make_module_callable(mod, fn):
    class _CallableOpModule(type(mod)):
        """同名子模块可调用化：__call__ 委托原函数，保持 `ad_driving.ops.<mod>(...)` 调用姿势不变。"""

        def __call__(self, *args, **kwargs):
            return fn(*args, **kwargs)

    mod.__class__ = _CallableOpModule


from .knn_query import knn_query as knn_query_fn  # noqa: F401
from . import knn_query as _knn_query_mod
_make_module_callable(_knn_query_mod, knn_query_fn)
from .dot_prod_with_idx_v3 import dot_prod_with_idx_v3 as dot_prod_with_idx_v3_fn  # noqa: F401
from . import dot_prod_with_idx_v3 as _dot_prod_with_idx_v3_mod
_make_module_callable(_dot_prod_with_idx_v3_mod, dot_prod_with_idx_v3_fn)
from .attention_step2 import attention_step2  # noqa: F401
from .attention_step1_v2 import attention_step1_v2  # noqa: F401
from .attention_step2_with_rel_pos_value_v2 import attention_step2_with_rel_pos_value_v2  # noqa: F401
from .furthestsampling import FurthestSampling, furthestsampling  # noqa: F401
from .max_pool2d import npu_max_pool2d, npu_lmax, npu_lmin, npu_local_max_min  # noqa: F401
from .npu_roi_align_rotated import NpuRoIAlignRotatedFunction, npu_roi_align_rotated  # noqa: F401
from .batch_norm_elemt_backward import batch_norm_elemt_backward  # noqa: F401
from .sigmoid_focal_loss import sigmoid_focal_loss, SigmoidFocalLossFunction  # noqa: F401
from .batchnorm_addrelu import batchnorm_addrelu, BatchnormAddreluFunction  # noqa: F401
from .batchnorm_relu import batchnorm_relu, BatchnormReluFunction  # noqa: F401
from .diff_giou_rotation import diff_giou_rotation, rotated_iou_loss, DiffGiouRotationFunction  # noqa: F401
from .get_valid_ratio import get_valid_ratio, _get_valid_ratio, get_valid_ratio_ref  # noqa: F401
from .loss_by_feat import (  # noqa: F401
    LossByFeatOpConfig,
    build_targets_for_loss,
    is_supported,
    loss_by_feat,
)

loss_by_feat_targets = build_targets_for_loss
from .relugrad_batchnormgrad import relugrad_batchnormgrad, RelugradBatchnormgradFunction  # noqa: F401
from .steer_acc_integrate import steer_acc_integrate, sa_predict, SteerAccIntegrateFunction  # noqa: F401
from .max_freespace_cal import (  # noqa: F401
    max_freespace_cal,
    max_freespace_region_weights,
    op_stage,
    op_dump_mode,
    op_impl,
    set_impl,
    set_torch_fallback,
)
from .nms_rotated import nms_rotated  # noqa: F401
from .dynamic_scatter_zyx import dynamic_scatter_zyx  # noqa: F401
