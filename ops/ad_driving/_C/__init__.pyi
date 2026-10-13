from typing import List, Optional, Tuple

import torch

def _init_op_api_so_path(so_path: str) -> None: ...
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
def npu_knn_query(
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    offset: torch.Tensor,
    new_offset: torch.Tensor,
    nsample: int,
    pad_start: bool = ...,
) -> Tuple[torch.Tensor, torch.Tensor]: ...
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

__all__ = [
    "npu_bev_pool_v3",
    "npu_bev_pool_v3_backward",
    "npu_cloud_solve_inv",
    "solve_triangular",
    "npu_sine_positional_encoding",
    "npu_knn_query",
    "npu_kinectics",
    "npu_l2_distance",
    "npu_grouping",
]
