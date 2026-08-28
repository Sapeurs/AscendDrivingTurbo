from torch_npu.contrib import transfer_to_npu

# MSDA算子替换
from mx_driving import MultiScaleDeformableAttnFunction
# 包装 forward（参数对齐）
def apply_mxdriving_msda_forward_param(function):
    def wrapper(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=None):
        return function(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights)
    return wrapper

from mmcv.ops import multi_scale_deform_attn as mmcv_msda_fn
target_class = mmcv_msda_fn.MultiScaleDeformableAttnFunction
target_class.forward = apply_mxdriving_msda_forward_param(MultiScaleDeformableAttnFunction.forward)
target_class.backward = apply_mxdriving_msda_backward_param(MultiScaleDeformableAttnFunction.backward)

import torch_npu
torch_npu.npu.set_compile_mode(jit_compile=False)
torch_npu.npu.config.allow_internal_format = False
