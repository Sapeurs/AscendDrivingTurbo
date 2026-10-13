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


class Grouping(torch.autograd.Function):
    """
    Grouping adapts Pointcept pointops composite grouping() for NPU (forward only).
    input: idx (m, nsample) int32/int64, feat (n, c) float32, xyz (n, 3) float32,
           new_xyz (m, 3) float32 or None, with_xyz bool
    output: grouped_feat (m, nsample, c), or (m, nsample, 3 + c) when with_xyz=true
            （相对坐标 3 通道在前、特征 c 通道在后, 坐标 = 邻居 − 中心）
    无效 idx（j<0 含 -1 哨兵, 或 j>=n 越界）输出行静默置零（安全超集契约, T2 design_plan §g;
    区别于复合层 torch 硬错误 / CUDA 载体 UB）。
    backward（scatter-add 累加, OD-2 非确定）本轮不实现（T2 §b 范围决策）, 扩展时升级
    autograd.Function 补 backward（grad_idx=None / grad_feat=scatter-add / golden 强制 CPU）。
    """

    @staticmethod
    def forward(ctx, idx: torch.Tensor, feat: torch.Tensor, xyz=None, new_xyz=None, with_xyz=False):
        # 兼容 Pointcept 复合 API grouping(idx, feat, xyz, new_xyz=None, with_xyz=False) 参数序
        assert idx.is_contiguous() and feat.is_contiguous()
        # 对齐 pointops 入口 idx int 口径（复合层 .long() / CUDA 载体 data_ptr<int32>;
        # 点云 n << 2^31, cast 无损, 避免 kernel 双 dtype 分支）
        idx = idx.to(dtype=torch.int32).contiguous()
        feat = feat.contiguous()
        if with_xyz:
            assert xyz is not None and xyz.is_contiguous()
            if new_xyz is None:
                new_xyz = xyz  # 自分组回退（相对坐标 = 邻居 − 自身）
            else:
                assert new_xyz.is_contiguous()
            xyz = xyz.contiguous()
            new_xyz = new_xyz.contiguous()
        return ad_driving._C.npu_grouping(
            idx, feat, xyz if with_xyz else None, new_xyz if with_xyz else None, bool(with_xyz))


def grouping(idx, feat, xyz=None, new_xyz=None, with_xyz=False):
    return Grouping.apply(idx, feat, xyz, new_xyz, with_xyz)
