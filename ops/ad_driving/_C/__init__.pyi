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

__all__ = [
    "npu_bev_pool_v3",
    "npu_bev_pool_v3_backward",
    "npu_cloud_solve_inv",
    "solve_triangular",
]
