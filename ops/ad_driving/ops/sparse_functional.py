# Copyright (c) 2026, Huawei Technologies.All rights reserved.
# Copyright 2019 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
 
from typing import Any
import torch
import torch_npu
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from ad_driving._C import (
    npu_sparse_conv3d,
    unique_voxel,
    npu_sparse_max,
    npu_scatter_add,
)
 
class SparseMaxPoolFunction(Function):
    @staticmethod
    def forward(
        ctx: Any,
        features,
        indices,
        out_spatial_shape,
        batch_size,
        kernel_size,
        stride,
        padding,
        dilation,
    ) -> torch.Tensor:
        # calculate the index pair
        # pylint: disable=unpacking-non-sequence
        out_channels = features.shape[1]
        outidx_pair, ouidx_offset = npu_sparse_conv3d(
            indices, kernel_size, stride, padding, out_channels, out_spatial_shape, batch_size
        )
        # sort and nonezero
        # pylint: disable=unpacking-non-sequence
        num_voxels_, uni_voxels, unique_indices_offset, sorted_idx_to_former_indices, uni_argsort_indices = (
            unique_voxel(ouidx_offset)
        )
        indices_last = torch.tensor(ouidx_offset.shape, dtype=torch.int32).to(unique_indices_offset.device)
        unique_indices_offset = torch.cat((unique_indices_offset, indices_last), dim=0)
 
        # index_put and matmul
        # pylint: disable=unpacking-non-sequence
        out_features = npu_sparse_max(
            features, unique_indices_offset.int(), sorted_idx_to_former_indices.int(), kernel_size
        )
 
        # 预计算反向所需 (rows=输入行, out_row=输出行) 对并保存，避免反向重算
        # searchsorted / arange / 解码 / D2H 同步，从而显著降低反向耗时。
        k_total = 1
        for _k in kernel_size:
            k_total *= _k
        off = unique_indices_offset.to(torch.long)  # [M+1] CSR 偏移
        start = int(off[0].item())                   # 跳过无效 (-1) pair 区间
        total = int(off[-1].item())
        if total > start:
            p_idx = torch.arange(start, total, device=features.device, dtype=torch.long)
            # 每个 sorted 位置 p -> 所属输出体素行号 (CSR 反查)
            out_row = torch.searchsorted(off, p_idx, right=True) - 1  # [n_pairs]
            # sorted_idx_to_former_indices[p] = input_row * k_total + kernel_offset -> 输入特征行
            rows = sorted_idx_to_former_indices[p_idx].to(torch.long) // k_total  # [n_pairs]
        else:
            out_row = torch.empty(0, dtype=torch.long, device=features.device)
            rows = torch.empty(0, dtype=torch.long, device=features.device)
 
        ctx.save_for_backward(features, out_features, rows, out_row)
        return (
            out_features,
            outidx_pair.int()[uni_argsort_indices],
            unique_indices_offset,
            sorted_idx_to_former_indices,
            outidx_pair,
        )
 
    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_out_features: torch.Tensor,
        grad_outidx=None,
        grad_unique_indices_offset=None,
        grad_sorted_idx_to_former_indices=None,
        grad_outidx_pair=None,
    ) -> tuple:
        # (rows, out_row) 已在正向预计算并保存，反向无需重算 searchsorted/解码。
        # 逐通道 argmax 等值路由: din[in] += grad_out[out] * (features[in]==out_features[out])。
        # 正向累加器初值 0，故全负窗口 out=0 时无输入匹配 -> 不回传梯度。
        features, out_features, rows, out_row = ctx.saved_tensors
        if features.shape[0] == 0 or grad_out_features.shape[0] == 0 or rows.numel() == 0:
            return torch.zeros_like(features), None, None, None, None, None, None, None
        feat_at_in = features[rows]                       # [n_pairs, C]
        out_at_row = out_features[out_row]                # [n_pairs, C]
        mask = (feat_at_in == out_at_row)                 # 逐通道等值 (argmax) 判定
        contrib = grad_out_features[out_row] * mask.to(grad_out_features.dtype)
        # 使用 ad_driving npu_scatter_add (aclnnScatterAddV1 内核) 按 rows 聚合梯度到输入行。
        grad_in = npu_scatter_add(contrib.float(), rows.int(), None, 0,
                                  features.shape[0]).to(features.dtype)
        return grad_in, None, None, None, None, None, None, None
 
 
indice_max_pool = SparseMaxPoolFunction.apply