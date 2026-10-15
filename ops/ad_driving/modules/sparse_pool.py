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
 
import math
 
import numpy as np
import torch
 
from ..ops import sparse_functional as Fsp
from .sparse_modules import SparseModule
from .sparse_structure import SparseConvTensor, IndiceData
 
 
def get_conv_output_size(input_size, kernel_size, stride, padding, dilation):
    ndim = len(input_size)
    output_size = []
    for i in range(ndim):
        size = (input_size[i] + 2 * padding[i] - dilation[i] * (kernel_size[i] - 1) - 1) // stride[i] + 1
        if kernel_size[i] == -1:
            output_size.append(1)
        else:
            output_size.append(size)
    return output_size
 
class SparseMaxPool(SparseModule):
    # pylint: disable=too-many-arguments,huawei-too-many-arguments
    def __init__(
        self,
        ndim,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        indice_key=None,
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
 
        for d, s in zip(dilation, stride):
            if not any([s == 1, d == 1]):
                raise RuntimeError("do not support s == 1, d == 1")
 
        self.ndim = ndim
        self.kernel_size = kernel_size
        self.conv1x1 = np.prod(kernel_size) == 1
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.indice_key = indice_key
 
    def forward(self, input_):
        if not isinstance(input_, SparseConvTensor):
            raise RuntimeError("input_ is not SparseConvTensor")
        out_spatial_shape = get_conv_output_size(
            input_.spatial_shape, self.kernel_size, self.stride, self.padding, self.dilation
        )
        out_spatial_shape = [int(i) for i in out_spatial_shape]
        if not isinstance(out_spatial_shape, list):
            out_spatial_shape = out_spatial_shape.tolist()
        out_features, outidx, unique_indices_offset, sorted_idx_to_former_indices, outidx_pair = Fsp.indice_max_pool(
            input_.features,
            input_.indices,
            out_spatial_shape,
            input_.batch_size,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
        )
        if self.indice_key is not None:
            indice_data = IndiceData(
                input_.spatial_shape,
                input_.indices,
                unique_indices_offset,
                sorted_idx_to_former_indices,
                outidx_pair,
                False,
            )
            if hasattr(input_, 'indice_dict'):
                input_.indice_dict[self.indice_key] = indice_data
        out_tensor = SparseConvTensor(out_features, outidx, out_spatial_shape, input_.batch_size)
        if input_ is not None and hasattr(input_, 'indice_dict'):
            out_tensor.indice_dict = input_.indice_dict.copy()
        return out_tensor
 
 
class SparseMaxPool3d(SparseMaxPool):
    def __init__(
        self,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        indice_key=None,
    ):
        super().__init__(
            3,
            kernel_size,
            stride,
            padding,
            dilation,
            indice_key=indice_key,
        )