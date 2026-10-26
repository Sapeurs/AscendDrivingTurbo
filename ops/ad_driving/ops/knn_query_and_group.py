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

from .grouping import grouping


class KnnQueryAndGroup(torch.autograd.Function):
    """
    KnnQueryAndGroup NPU 封装（复合语义, forward only, 参考实现同构迁移）。
    input: feat (n, c) float32, xyz (n, 3) float32, offset (b,) int32/int64, new_xyz (m, 3) or None,
           new_offset (b,) or None, idx (m, nsample) or None, nsample int or None, with_xyz bool
    output: grouped_feat (m, nsample, c) or (m, nsample, c+3)（相对坐标 3 通道在前、特征 c 通道在后,
            坐标 = 邻居 − 中心）, idx (m, nsample) int32（未满槽位 -1 哨兵）
    融合路径: 单 kernel 启动（KNN 段 + 分组段融合, idx 中间量不落 GM）; xyz 侧 t().contiguous() 一次性转置。
    idx≠None 短路路径: KNN 段整体跳过, 路由至仓内 npu_grouping（row-major 原生布局, 复用已入库算子）;
    调用面 K/V 注意力复用 Q 路 KNN 索引依赖此通路。
    backward 本轮不实现（grouping 先例同款范围决策）。
    """

    @staticmethod
    def forward(ctx, feat, xyz, offset, new_xyz=None, new_offset=None, idx=None, nsample=None, with_xyz=False):
        # 复合 API 参数序: knn_query_and_group(feat, xyz, offset, ...)
        # ① 缺省回退（v1 语义: new_xyz/new_offset 任一缺失即整体回退 xyz/offset）
        if new_xyz is None or new_offset is None:
            new_xyz = xyz
            new_offset = offset
        if not (feat.is_contiguous() and xyz.is_contiguous()):
            raise ValueError("feat and xyz must be contiguous")
        if idx is None:
            # ② 融合单启动路径（idx is None → 校验 nsample 非空）
            if nsample is None:
                raise ValueError("nsample must not be None when idx is None")
            # ③ 转置为 (3, n)/(3, m) 连续布局: kernel 侧三坐标分量各自 1D 连续搬运（knn_query 先例同款）
            xyz_t = xyz.t().contiguous()
            new_xyz_t = new_xyz.t().contiguous()
            # ④ 入口 .int() 口径; offset/new_offset 收拢到 xyz 设备
            offset = offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
            new_offset = new_offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
            grouped_feat, idx = ad_driving._C.npu_knn_query_and_group(
                feat, xyz_t, new_xyz_t, offset, new_offset, int(nsample), bool(with_xyz))
        else:
            # ⑤ idx 非 None → 路由至仓内 npu_grouping（每次调用恰走一个分支, xyz 转置只发生一次）
            grouped_feat = grouping(idx, feat, xyz, new_xyz, with_xyz)
        return grouped_feat, idx


def knn_query_and_group(feat, xyz, offset=None, new_xyz=None, new_offset=None, idx=None, nsample=None, with_xyz=False):
    return KnnQueryAndGroup.apply(feat, xyz, offset, new_xyz, new_offset, idx, nsample, with_xyz)
