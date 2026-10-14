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

import ad_driving._C


class FarthestPointSampling(torch.autograd.Function):
    """
    FarthestPointSampling adapts Pointcept pointops.farthest_point_sampling for NPU.
    input: xyz (n, 3) float32, offset (b) int32, new_offset (b) int32
    output: idx (m) int32, m = new_offset[-1]
    """

    @staticmethod
    def forward(ctx, xyz: torch.Tensor, offset: torch.Tensor, new_offset: torch.Tensor) -> torch.Tensor:
        assert xyz.is_contiguous()
        # 转置为 (3, n) 连续布局：kernel 侧三坐标分量各自 1D 连续搬运（本机 MTE2 不支持 2D 跨块 stride）
        # NPU Transpose 算子在动态 shape 下缺少 kernel，回退 CPU 转置再搬回 NPU
        xyz_t = xyz.cpu().t().contiguous().to(xyz.device)
        # 对齐 pointops py:21 入口 .int() 口径；offset/new_offset 允许 CPU 侧构造，此处收拢到 xyz 设备
        offset = offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        new_offset = new_offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        return ad_driving._C.npu_farthest_point_sampling(xyz_t, offset, new_offset)


def farthest_point_sampling(xyz: torch.Tensor, offset: torch.Tensor, new_offset: torch.Tensor) -> torch.Tensor:
    return FarthestPointSampling.apply(xyz, offset, new_offset)
