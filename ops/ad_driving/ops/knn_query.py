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


class KNNQuery(torch.autograd.Function):
    """
    KNNQuery adapts Pointcept pointops KNNQuery Function for NPU.
    input: nsample int, xyz (n, 3) float32, offset (b) int32, new_xyz (m, 3) float32, new_offset (b) int32
    output: idx (m, nsample) int32 (-1 is placeholder), dist (m, nsample) float32 (sqrt of dist2)
    未满位（batch 点数 < nsample）保留哨兵 idx=-1 / dist=sqrt(1e10)，以 idx 哨兵判别（dist 数值不可作判别依据）。
    """

    @staticmethod
    def forward(ctx, nsample, xyz: torch.Tensor, offset: torch.Tensor, new_xyz=None, new_offset=None):
        # 兼容 Pointcept KNNQuery(nsample, xyz, offset, new_xyz=None, new_offset=None) 参数序
        if new_xyz is None or new_offset is None:
            new_xyz = xyz
            new_offset = offset
        assert xyz.is_contiguous() and new_xyz.is_contiguous()
        # 转置为 (3, n)/(3, m) 连续布局：kernel 侧三坐标分量各自 1D 连续搬运（同 farthest_point_sampling）
        xyz_t = xyz.t().contiguous()
        new_xyz_t = new_xyz.t().contiguous()
        # 对齐 pointops 入口 .int() 口径；offset/new_offset 允许 CPU 侧构造，此处收拢到 xyz 设备
        offset = offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        new_offset = new_offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        idx, dist2 = ad_driving._C.npu_knn_query(xyz_t, new_xyz_t, offset, new_offset, int(nsample))
        return idx, torch.sqrt(dist2)


def knn_query(nsample, xyz, offset, new_xyz=None, new_offset=None):
    return KNNQuery.apply(nsample, xyz, offset, new_xyz, new_offset)
