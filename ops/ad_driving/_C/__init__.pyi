# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
from typing import List, Optional, Tuple

import torch

def _init_op_api_so_path(so_path: str) -> None: ...
def npu_dvr(
    sigma: torch.Tensor,
    origin: torch.Tensor,
    points: torch.Tensor,
    tindex: torch.Tensor,
    phase_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:...
def npu_dvr_render(
    sigma: torch.Tensor,
    origin: torch.Tensor,
    points: torch.Tensor,
    tindex: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:...
def npu_dvr_render_grad(
    sigma: torch.Tensor,
    path_buf: torch.Tensor,
    pred_dist: torch.Tensor,
    gt_dist: torch.Tensor,
    loss_name: str,
) -> torch.Tensor:...
def npu_bbox_overlaps(
    boxes_a: torch.Tensor,
    boxes_b: torch.Tensor,
    mode_flag: int,
    is_aligned: bool,
    eps: float
) -> torch.Tensor: ...
def npu_rotate(
    x: torch.Tensor, 
    y: torch.Tensor, 
    angle: float
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def unique_voxel(voxels: torch.Tensor) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
def npu_sparse_conv3d(
    indices: torch.Tensor,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    out_channel: int,
    outSpatialShape: Tuple[int, int, int],
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def npu_sparse_max(
    features: torch.Tensor,
    unique_indices_offset: torch.Tensor,
    sorted_idx_to_former_indices: torch.Tensor,
    kernel_size: Tuple[int, int, int],
) -> torch.Tensor:...
def npu_bev_pool_v3(
    depth: Optional[torch.Tensor],
    feat: torch.Tensor,
    ranks_depth: Optional[torch.Tensor],
    ranks_feat: Optional[torch.Tensor],
    ranks_bev: torch.Tensor,
    B: int,
    D: int,
    H: int,
    W: int,
) -> torch.Tensor: ...
def npu_bev_pool_v3_backward(
    grad_out: torch.Tensor,
    depth: Optional[torch.Tensor],
    feat: torch.Tensor,
    ranks_depth: Optional[torch.Tensor],
    ranks_feat: Optional[torch.Tensor],
    ranks_bev: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]: ...
def scatter_min_backward(
    x: torch.Tensor, segment_ids: torch.Tensor, num_segments: torch.Tensor
) -> torch.Tensor: ...
def scatter_min(
    src: torch.Tensor, index: torch.Tensor, out: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def gru_forward(
    input: torch.Tensor,
    h0: torch.Tensor,
    ih_weight: torch.Tensor,
    hh_weight: torch.Tensor,
    ih_bias: torch.Tensor,
    hh_bias: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def gru_backward(
    grad_output: torch.Tensor,
    grad_hn: torch.Tensor,
    input: torch.Tensor,
    h0: torch.Tensor,
    ih_weight: torch.Tensor,
    hh_weight: torch.Tensor,
    ih_bias: torch.Tensor,
    hh_bias: torch.Tensor,
    h_prev: torch.Tensor, z: torch.Tensor, r: torch.Tensor, n: torch.Tensor,n2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
def npu_cloud_solve_inv(x: torch.Tensor) -> torch.Tensor: ...
def solve_triangular(
    A: torch.Tensor,
    B: torch.Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool
) -> torch.Tensor: ...
def npu_sine_positional_encoding(
    mask: torch.Tensor, num_feats: int, temperature: double, scale: double,
    offset: double, eps: double, normalize: bool
) -> torch.Tensor: ...
def npu_pos2posemb2d(
    pos: torch.Tensor, num_pos_feats: int = ..., temperature: double = ...
) -> torch.Tensor: ...
def npu_farthest_point_sampling(xyz: torch.Tensor, offset: torch.Tensor, new_offset: torch.Tensor) -> torch.Tensor: ...
def npu_knn_query(
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    offset: torch.Tensor,
    new_offset: torch.Tensor,
    nsample: int,
    pad_start: bool = ...,
) -> Tuple[torch.Tensor, torch.Tensor]: ...

def npu_knn_query_and_group(
    feat: torch.Tensor,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    offset: torch.Tensor,
    new_offset: torch.Tensor,
    nsample: int,
    with_xyz: bool,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def npu_query_and_group_forward(
    nsample: int,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    feat: torch.Tensor,
    offset: torch.Tensor,
    new_offset: torch.Tensor,
    with_xyz: bool,
    return_idx: bool,
    xyz_plane: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]: ...
def npu_kinectics(
    x: torch.Tensor, y: torch.Tensor, theta: torch.Tensor,
    v_r: torch.Tensor, a_steer: torch.Tensor,
    a_accl: torch.Tensor, dt: torch.Tensor,
    eps: float, l_whl: float, spd_min: float, spd_max: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
def npu_l2_distance(x1: torch.Tensor, x2: torch.Tensor,) -> torch.Tensor: ...
def npu_grouping(
    idx: torch.Tensor,
    feat: torch.Tensor,
    xyz: Optional[torch.Tensor],
    new_xyz: Optional[torch.Tensor],
    with_xyz: bool,
) -> torch.Tensor: ...
def npu_pad_replicate(
    x: torch.Tensor,
    pad_h_l: int,
    pad_h_r: int,
    pad_w_l: int,
    pad_w_r: int,
) -> torch.Tensor: ...
def npu_max_pool2d(
    self: torch.Tensor,
    kernel_size_h: int,
    kernel_size_w: int,
    stride_h: int,
    stride_w: int,
) -> torch.Tensor: ...
def npu_pad_replicate_backward(
    grad_y: torch.Tensor,
    N: int,
    C1: int,
    H: int,
    W: int,
    pad_h_l: int,
    pad_h_r: int,
    pad_w_l: int,
    pad_w_r: int,
) -> torch.Tensor: ...
def npu_in_group_inds(
    group_inds: torch.Tensor,
    N: int,
    max_group_id: int
) -> torch.Tensor: ...
def npu_interpolation_forward(
    feat: torch.Tensor,
    idx: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor: ...
def npu_interpolation_backward(
    grad_out: torch.Tensor,
    idx: torch.Tensor,
    weight: torch.Tensor,
    m: int,
) -> torch.Tensor: ...
def npu_dot_prod_with_idx(
    q: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    rel_idx: torch.Tensor,
) -> torch.Tensor: ...
def npu_dot_prod_with_idx_backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    rel_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def npu_dot_prod_with_idx_v3(
    q: torch.Tensor,
    index_q_offsets: torch.Tensor,
    n_max: int,
    k: torch.Tensor,
    index_k: torch.Tensor,
    table_q: torch.Tensor,
    table_k: torch.Tensor,
    rel_idx: torch.Tensor,
) -> torch.Tensor: ...
def npu_dot_prod_with_idx_v3_grad(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    index_q_offsets: torch.Tensor,
    n_max: int,
    k: torch.Tensor,
    index_k: torch.Tensor,
    table_q: torch.Tensor,
    table_k: torch.Tensor,
    rel_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
def npu_attention_step2(
    attn: torch.Tensor,
    v: torch.Tensor,
    index0: torch.Tensor,
    index1: torch.Tensor,
    n_q: int,
    m: int,
    h: int,
    c: int,
) -> torch.Tensor: ...
def npu_attention_step2_backward(
    grad_output: torch.Tensor,
    attn: torch.Tensor,
    v: torch.Tensor,
    index0: torch.Tensor,
    index1: torch.Tensor,
    n_q: int,
    m: int,
    h: int,
    c: int,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def npu_attention_step1_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    index1: torch.Tensor,
    index0_offsets: torch.Tensor,
    n_max: int,
) -> torch.Tensor: ...
def npu_attention_step1_v2_backward(
    grad_out: torch.Tensor,
    index1: torch.Tensor,
    index0_offsets: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    n_max: int,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
def npu_attention_step2_with_rel_pos_value_v2(
    attn: torch.Tensor,
    v: torch.Tensor,
    index0_offsets: torch.Tensor,
    index1: torch.Tensor,
    table: torch.Tensor,
    rel_idx: torch.Tensor,
    n_max: int,
) -> torch.Tensor: ...
def npu_attention_step2_with_rel_pos_value_v2_backward(
    grad_output: torch.Tensor,
    attn: torch.Tensor,
    v: torch.Tensor,
    index0_offsets: torch.Tensor,
    index1: torch.Tensor,
    table: torch.Tensor,
    rel_idx: torch.Tensor,
    n_max: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
def gauss_focal_loss(
    pred: torch.Tensor,
    gaussian_target: torch.Tensor,
    alpha: float,
    gamma: float,
    pos_weight: float,
    neg_weight: float,
    eps: float,
) -> torch.Tensor:...
def gauss_focal_loss_grad(
    pred: torch.Tensor,
    gaussian_target: torch.Tensor,
    grad_output: torch.Tensor,
    alpha: float,
    gamma: float,
    pos_weight: float,
    neg_weight: float,
    eps: float,
) -> torch.Tensor:...
def npu_scatter_add(
    src: torch.Tensor,
    indices: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    dim: Optional[int] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor: ...
def npu_fake_tensor_quant(inputs: torch.Tensor, amax: torch.Tensor,
    num_bits: int, is_unsigned: bool, narrow_range: bool) -> torch.Tensor: ...
def npu_fake_tensor_quant_inplace(inputs: torch.Tensor, amax: torch.Tensor,
    num_bits: int, is_unsigned: bool, narrow_range: bool) -> torch.Tensor: ...
def npu_fake_tensor_quant_with_axis(inputs: torch.Tensor, amax: torch.Tensor,
    axis: int, num_bits: int, is_unsigned: bool, narrow_range: bool) -> torch.Tensor: ...
def npu_roi_align_rotated_forward(
    input: torch.Tensor,
    rois_map: torch.Tensor,
    output: torch.Tensor,
    spatial_scale: float,
    sampling_ratio: int,
    pooled_height: int,
    pooled_width: int,
    aligned: bool,
    clockwise: bool,
) -> None: ...
def npu_roi_align_rotated_grad(
    input: torch.Tensor,
    rois: torch.Tensor,
    grad_output: torch.Tensor,
    pooled_height: int,
    pooled_width: int,
    spatial_scale: float,
    sampling_ratio: int,
    aligned: bool,
    clockwise: bool,
) -> torch.Tensor: ...
def npu_batchnorm_addrelu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    identity: torch.Tensor,
    epsilon: float,
    momentum: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
def npu_batchnorm_relu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    epsilon: float,
    momentum: float,
    is_training: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

def npu_diff_giou_rotation(
    pred: torch.Tensor,
    target: torch.Tensor,
    mode: int,
    eps: float,
    gt_swap_xy: int,
) -> torch.Tensor: ...
def npu_get_valid_ratio(mask: torch.Tensor) -> torch.Tensor: ...

def npu_loss_by_feat(
    cls: torch.Tensor,
    obj: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    dw: torch.Tensor,
    dh: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    sw: torch.Tensor,
    sh: torch.Tensor,
    gt_const: torch.Tensor,
    ign_const: torch.Tensor,
) -> List[torch.Tensor]: ...

def npu_loss_by_feat_contract() -> int: ...
def npu_relugrad_batchnormgrad(
    grad_relu_out: torch.Tensor,
    relu_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    save_mean: torch.Tensor,
    save_rstd: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

def npu_steer_acc_integrate(
    steer_acc: torch.Tensor,
    gt_ts: torch.Tensor,
    init_state: torch.Tensor,
    gt_loc: Optional[torch.Tensor] = ...,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

__all__ = [
    "dvr",
    "dvr_render",
    "npu_bbox_overlaps",
    "npu_rotate",
    "npu_sparse_conv3d",
    "npu_sparse_max",
    "unique_voxel",
    "npu_bev_pool_v3",
    "npu_bev_pool_v3_backward",
    "scatter_min",
    "scatter_min_backward",
    "gru_forward",
    "gru_backward",
    "npu_cloud_solve_inv",
    "solve_triangular",
    "npu_sine_positional_encoding",
    "npu_pos2posemb2d",
    "npu_farthest_point_sampling",
    "npu_knn_query",
    "npu_kinectics",
    "npu_l2_distance",
    "npu_grouping",
    "npu_grouping_grad",
    "npu_knn_query_and_group",
    "npu_query_and_group_forward",
    "npu_pad_replicate",
    "npu_pad_replicate_backward",
    "npu_max_pool2d",
    "npu_in_group_inds",
    "npu_dot_prod_with_idx",
    "npu_dot_prod_with_idx_backward",
    "npu_dot_prod_with_idx_v3",
    "npu_dot_prod_with_idx_v3_grad",
    "npu_attention_step2",
    "npu_attention_step2_backward",
    "npu_attention_step1_v2",
    "npu_attention_step1_v2_backward",
    "npu_attention_step2_with_rel_pos_value_v2",
    "npu_attention_step2_with_rel_pos_value_v2_backward",
    "gauss_focal_loss",
    "gauss_focal_loss_grad",
    "npu_scatter_add",
    "npu_fake_tensor_quant",
    "npu_fake_tensor_quant_inplace",
    "npu_fake_tensor_quant_with_axis",
    "npu_interpolation_forward",
    "npu_roi_align_rotated_forward",
    "npu_roi_align_rotated_grad",
    "npu_batchnorm_addrelu",
    "npu_batchnorm_relu",
    "npu_diff_giou_rotation",
    "npu_get_valid_ratio",
    "npu_loss_by_feat",
    "npu_loss_by_feat_contract",
    "npu_relugrad_batchnormgrad",
    "npu_steer_acc_integrate",
]
