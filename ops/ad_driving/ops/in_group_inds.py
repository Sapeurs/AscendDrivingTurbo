# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
from torch.autograd import Function

import torch_npu
import ad_driving._C


class InGroupIndsFunction(Function):
    @staticmethod
    def forward(ctx, group_inds, N, max_group_id):
        return ad_driving._C.npu_in_group_inds(group_inds, N, max_group_id)


in_group_inds=InGroupIndsFunction.apply
