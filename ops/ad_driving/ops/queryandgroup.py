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


class QueryAndGroup(torch.autograd.Function):
    """
    QueryAndGroup adapts Pointcept pointops composite queryandgroup() for NPU
    （T2 design.md D1 裁决: 拆分组合 — npu_knn_query v2 padding 扩展 + npu_grouping 既有复用
    + Python 组合层; OD-6 融合策略由 grouping kernel 内部融合 4/5 步承载）.
    input: nsample int, xyz (n, 3) float32, new_xyz (m, 3) float32 or None, feat (n, c) float32,
           idx (m, nsample) int32/int64 or None, offset (b,) int32, new_offset (b,) int32,
           use_xyz bool, return_indx bool
    output: new_feat (m, nsample, 3+c) when use_xyz=true else (m, nsample, c)
            （⛔ 布局代码真值 = 相对坐标 3 通道在前、特征 c 通道后, cat 沿 -1, D3 裁决;
            源 docstring "(m, c+3, nsample)" 为陈旧错写, 已排除）
            + idx (m, nsample) int32 when return_indx=true（v2 padding=批首索引, D4）
    forward: idx=None → 内部 npu_knn_query（pad_start=true → v2, D4; dist2 丢弃, 源 L983 同口径;
            idx int32 直通 grouping, F7 标量 .long() 消除）; idx 非 None → 跳过 knn 直调 grouping（E10 对偶）。
    backward（D2 闭合, Python 原生 scatter-add, OD-2 原子累加非确定）:
      grad_feat = index_add_（重复索引累加 = grouping bwd atomicAdd 同语义;
              padding 槽 idx=start 梯度累加至批首点 = 源语义逐位一致）;
      grad_xyz / grad_new_xyz 仅 use_xyz=true 活跃（E3 别名链合并; E7 越界域掩码防御）;
      grad_idx / grad_offset / grad_new_offset / nsample = None（int 不回流）; KNN 无梯度。
    """

    @staticmethod
    def forward(ctx, nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True, return_indx=False):
        # 兼容 Pointcept 复合 API 参数序（源 pointops.py L964-971）
        assert xyz.is_contiguous() and feat.is_contiguous()  # 源 L979 同口径
        if new_xyz is None:
            new_xyz = xyz  # 自分组别名退化（源 L980-981, E3）
            new_xyz_is_alias = True
        else:
            assert new_xyz.is_contiguous()
            new_xyz_is_alias = False
        if idx is None:
            # 主调用方常态（E10 对偶）: 内部先 knn
            # 转置为 (3, n)/(3, m) 连续布局（kernel 三坐标分量各自 1D 连续搬运, 同 knn_query.py 先例）
            xyz_t = xyz.t().contiguous()
            new_xyz_t = new_xyz.t().contiguous()
            # offset/new_offset 允许 CPU 侧构造，收拢到 xyz 设备（knn_query.py 同口径）
            offset = offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
            new_offset = new_offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
            # pad_start=true → v2: 未满位 idx=批首全局索引 start（D4）; dist2 丢弃（源 L983 同口径）
            idx, _ = ad_driving._C.npu_knn_query(xyz_t, new_xyz_t, offset, new_offset, int(nsample), True)
        else:
            # grouping int32 载体契约（同 grouping.py 入口 .int() 口径; n << 2^31 cast 无损）
            idx = idx.to(dtype=torch.int32).contiguous()
        # grouping kernel 输出布局 = 坐标前特征后（grouping.cpp 实码注释）= D3 布局真值, 零转置集成;
        # use_xyz=false → WITH_XYZ=false 模板纯 gather（F4 死计算跳过）
        out = ad_driving._C.npu_grouping(
            idx, feat.contiguous(), xyz if use_xyz else None, new_xyz if use_xyz else None, bool(use_xyz))
        ctx.idx = idx
        ctx.use_xyz = bool(use_xyz)
        ctx.new_xyz_is_alias = new_xyz_is_alias
        ctx.n = xyz.shape[0]
        ctx.c = feat.shape[1]
        ctx.nsample = int(nsample)
        if return_indx:
            ctx.mark_non_differentiable(idx)  # idx int32 不回流（T1 B4）
        return (out, idx) if return_indx else out

    @staticmethod
    def backward(ctx, grad_out, grad_idx=None):
        # grad_idx 恒 None（idx 已 mark_non_differentiable; int 不回流）
        idx = ctx.idx
        n, c, nsample = ctx.n, ctx.c, ctx.nsample
        # E7 越界域防御（源=UB, NPU 定义=forward grouping 置零）: 掩码过滤后 index_add_（D2 范围表）。
        # v2 padding 槽 idx=start ∈ [0, n) 恒通过掩码 → 其梯度累加至批首点 = golden 语义（F8）
        valid = (idx >= 0) & (idx < n)
        idxv = idx.view(-1).to(dtype=torch.int64)  # backward 唯一 .long()（F13: index_add_ 要求 int64）
        vmask = valid.view(-1)
        if ctx.use_xyz:
            # D3 布局真值切分（B5: cat 反向 = 坐标前 3 通道 / 特征后 c 通道）
            grad_rel = grad_out[..., :3].reshape(-1, 3)
            grad_f = grad_out[..., 3:].reshape(-1, c)
        else:
            grad_f = grad_out.reshape(-1, c)
        grad_feat = torch.zeros((n, c), dtype=grad_out.dtype, device=grad_out.device)
        grad_feat.index_add_(0, idxv[vmask], grad_f[vmask])  # B2: scatter-add（重复索引累加, OD-2）
        if ctx.use_xyz:
            grad_xyz = torch.zeros((n, 3), dtype=grad_out.dtype, device=grad_out.device)
            grad_xyz.index_add_(0, idxv[vmask], grad_rel[vmask])  # B3①: grad_xyz[idx] += grad_rel
            # B3②: grad_new_xyz = -Σ_k grad_rel（design d.2 口径: sum 不乘 valid 掩码——
            # 仅 E7 域与"真 NPU autograd"有差（forward 置零行）, §f E7 不做数值对拍; 合法域逐位一致）
            grad_new_xyz = -grad_rel.view(-1, nsample, 3).sum(dim=1)
            if ctx.new_xyz_is_alias:
                grad_xyz = grad_xyz + grad_new_xyz  # E3: new_xyz=xyz 别名链合并（两路之和）
            # 9 元梯序 = (nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz, return_indx)
            return None, grad_xyz, (None if ctx.new_xyz_is_alias else grad_new_xyz), grad_feat, \
                None, None, None, None, None
        return None, None, None, grad_feat, None, None, None, None, None


def queryandgroup(nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True, return_indx=False):
    return QueryAndGroup.apply(nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz, return_indx)
