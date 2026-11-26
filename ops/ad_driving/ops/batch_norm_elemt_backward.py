# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
import torch

import ad_driving._C


def batch_norm_elemt_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    weight: torch.Tensor,
    sum_dy: torch.Tensor,
    sum_dy_xmu: torch.Tensor,
    count: torch.Tensor,
) -> torch.Tensor:
    """Custom BN element-wise backward that replaces aclnnBatchNormElemtBackward.

    Uses AscendC kernel with UB tiling to eliminate the large workspace
    of the official operator. Pre-divides sum_dy/sum_dy_xmu by count using
    PyTorch ops before passing to the NPU kernel.
    """
    return ad_driving._C.batch_norm_elemt_backward(
        grad_output, input, mean, invstd, weight,
        sum_dy, sum_dy_xmu, count)
