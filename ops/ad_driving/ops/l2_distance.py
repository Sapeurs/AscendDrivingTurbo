
from typing import Optional

import torch
import torch_npu
from torch.autograd import Function

import ad_driving._C


class L2Distance(Function):
    @staticmethod
    def forward(
        ctx, x1: torch.Tensor, x2: torch.Tensor,
    ) -> torch.Tensor:
        l = ad_driving._C.npu_l2_distance(x1, x2)
        return l

def l2_distance(x1: torch.Tensor, x2: torch.Tensor, **kwargs):
    if x2.size(2) > 960:
        return torch.cdist(x1, x2)
    else:
        return L2Distance.apply(x1, x2)


