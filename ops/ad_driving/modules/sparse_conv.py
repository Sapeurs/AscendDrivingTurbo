import math

import numpy as np
import torch
from torch import nn

from .sparse_modules import SparseModule
from .sparse_structure import SparseConvTensor


class SparseConvolution(SparseModule):
    def __init__(
        self,
        ndim,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        subm=False,
        output_padding=0,
        transposed=False,
        inverse=False,
        indice_key=None,
        fused_bn=False,
    ):
        super().__init__()
        if not isinstance(kernel_size, (list, tuple)):
            kernel_size = [kernel_size] * ndim
        if not isinstance(stride, (list, tuple)):
            stride = [stride] * ndim
        if not isinstance(padding, (list, tuple)):
            padding = [padding] * ndim
        if not isinstance(dilation, (list, tuple)):
            dilation = [dilation] * ndim

        self.ndim = ndim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.subm = subm
        self.transposed = transposed
        self.inverse = inverse
        self.output_padding = output_padding
        self.indice_key = indice_key
        self.fused_bn = fused_bn

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, *kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_channels * np.prod(self.kernel_size)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        if not isinstance(x, SparseConvTensor):
            raise RuntimeError("input must be SparseConvTensor")
        features = x.features
        indices = x.indices.int()
        spatial_shape = x.spatial_shape
        batch_size = x.batch_size

        out_spatial_shape = [
            (spatial_shape[i] + 2 * self.padding[i] - self.kernel_size[i])
            // self.stride[i]
            + 1
            for i in range(self.ndim)
        ]

        from ad_driving._C import npu_sparse_conv3d, unique_voxel

        outidx_pair, ouidx_offset = npu_sparse_conv3d(
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            self.out_channels,
            out_spatial_shape,
            batch_size,
        )

        (
            num_voxels,
            uni_voxels,
            unique_indices_offset,
            sorted_idx_to_former_indices,
            uni_argsort_indices,
        ) = unique_voxel(ouidx_offset)

        k_total = int(np.prod(self.kernel_size))
        indices_last = torch.tensor(
            [ouidx_offset.shape[0]], dtype=torch.int32, device=features.device
        )
        unique_indices_offset = torch.cat(
            (unique_indices_offset, indices_last), dim=0
        )

        out_length = unique_indices_offset.shape[0] - 1
        counts = (
            unique_indices_offset[1:].long() - unique_indices_offset[:-1].long()
        )
        total_valid = int(counts.sum().item())
        start_valid = int(unique_indices_offset[0].item())

        arange_idx = torch.repeat_interleave(
            torch.arange(out_length, device=features.device, dtype=torch.int32),
            counts.int(),
        )

        sorted_idx = sorted_idx_to_former_indices[start_valid:start_valid + total_valid].long()
        k_pos = sorted_idx % k_total
        input_idx = sorted_idx // k_total

        in_channels = features.shape[-1]
        img2col_mat = torch.zeros(
            (out_length, k_total, in_channels),
            device=features.device,
            dtype=features.dtype,
        )
        img2col_mat[arange_idx.long(), k_pos] = features[input_idx]

        out_features = (
            img2col_mat.reshape(out_length, -1).float()
            @ self.weight.reshape(-1, self.out_channels).float()
        )

        if self.bias is not None:
            out_features = out_features + self.bias

        out_features = out_features.to(features.dtype)

        out_indices = outidx_pair[
            sorted_idx_to_former_indices[
                unique_indices_offset[:-1].long()
            ].long()
        ].int()

        return SparseConvTensor(
            out_features, out_indices, out_spatial_shape, batch_size
        )


class SparseConv3d(SparseConvolution):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        subm=False,
        indice_key=None,
    ):
        super().__init__(
            3,
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            subm=subm,
            indice_key=indice_key,
        )
