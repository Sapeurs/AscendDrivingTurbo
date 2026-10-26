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
    QueryAndGroup NPU 封装（复合语义; idx=None 主路径切 npu_query_and_group_forward 单 kernel——KNN 段+分组段单 OpDef,
    原 npu_knn_query + npu_grouping 4 次启动 → 1 次; idx≠None 保持 npu_grouping 短路复用）.
    input: nsample int, xyz (n, 3) float32, new_xyz (m, 3) float32 or None, feat (n, c) float32,
           idx (m, nsample) int32/int64 or None, offset (b,) int32, new_offset (b,) int32,
           use_xyz bool, return_indx bool
    output: new_feat (m, nsample, 3+c) when use_xyz=true else (m, nsample, c)
            （⛔ 布局代码真值 = 相对坐标 3 通道在前、特征 c 通道后, cat 沿 -1）
            + idx (m, nsample) int32 when return_indx=true（v2 padding=批首索引, D4）
    forward: idx=None → 融合单 kernel（xyz 预转置 (n,3)→(3,n) 分量平面连续（独立 Transpose
            kernel 承担, knn_query.py 同款姿势, 40 连跑确定性 gate）, kernel 侧平面直载
            消除 GatherMask 解交织——scan 段 1.85x 回归优化; xyz_plane=false 行主兼容路径
            保留（attr 默认 false = ROW_MAJOR_DIRECT 原行为）;
            v2 padding=批首 start; dist2 复合中即刻丢弃; idx 输出 OPTIONAL:
            推理 no_grad 时桥接不产出/省 m×nsample×4B GM 写, autograd 活跃时必产出供 backward 消费,
            契约解耦）;
            idx 非 None → 跳过融合直调 grouping（E10 对偶）。
    backward（Python 原生 scatter-add, 原子累加非确定）:
      grad_feat = index_add_（重复索引累加 = grouping bwd atomicAdd 同语义;
              padding 槽 idx=start 梯度累加至批首点 = 源语义逐位一致）;
      grad_xyz / grad_new_xyz 仅 use_xyz=true 活跃（E3 别名链合并; E7 越界域掩码防御）;
      grad_idx / grad_offset / grad_new_offset / nsample = None（int 不回流）; KNN 无梯度。
    """

    @staticmethod
    def forward(ctx, nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True,
                return_indx=False, caller_grad_enabled=True):
        # caller_grad_enabled: Function.apply 的 forward 运行于 no-grad 模式（PyTorch 框架
        # 行为, forward 内 torch.is_grad_enabled() 恒 False）——
        # caller grad 态由模块级入口 queryandgroup() 在 apply 之前采样传入
        # 兼容复合 API 参数序
        assert xyz.is_contiguous() and feat.is_contiguous()  # 参考实现同口径
        if new_xyz is None:
            new_xyz = xyz  # 自分组别名退化（E3）
            new_xyz_is_alias = True
        else:
            assert new_xyz.is_contiguous()
            new_xyz_is_alias = False
        if idx is None:
            # 主路径: 原生融合单 kernel（knn+grouping 4 次启动 → 1 次）
            # offset/new_offset 允许 CPU 侧构造，收拢到 xyz 设备（knn_query.py 同口径）
            offset = offset.to(device=xyz.device, dtype=torch.int32).contiguous()
            new_offset = new_offset.to(device=xyz.device, dtype=torch.int32).contiguous()
            # 扫描段布局优化（基线: 融合 scan 段比 KnnQuery 慢 1.85x, vec 0.412 vs 0.253）:
            # xyz 预转置 (n,3)→(3,n) 分量平面连续, 融合 kernel 侧 3 次平面连续载入直取代
            # GatherMask mod-3 解交织全链（预期 fwd −45%）; 转置由独立 Transpose kernel 承担
            # （~13.5us 占 0.14%, knn_query.py 同款现行姿势——独立 kernel + 同流序; KAG 竞态
            # 放行义务 = 40 连跑确定性 gate 履约; 转置结果赋局部变量驻留至
            # 调用完成, 非内联临时）。new_xyz 恒行主 (m,3)（查询点标量读, 无转置收益）;
            # xyz_plane=false 行主兼容路径保留（attr 默认 false, ROW_MAJOR_DIRECT 原行为）
            xyz_t = xyz.t().contiguous()
            # idx 输出 OPTIONAL: return_indx=true 恒产出（backward 消费）;
            # return_indx=false 时仅 caller autograd 活跃下产出（backward 唯一消费
            # forward 产物 = idx）, 纯推理 no_grad
            # 下裁剪 m×nsample×4B GM 写
            return_idx = bool(return_indx) or bool(caller_grad_enabled)
            # 融合 kernel: v2 padding=批首全局索引 start（padMode=1, D4）; dist2 复合中即刻丢弃（源 L983）
            ctx.idx_from_kernel = True  # ★H3: backward 掩码域判定源标记（kernel 产 idx 声明域恒合法）
            out, idx = ad_driving._C.npu_query_and_group_forward(
                int(nsample), xyz_t, new_xyz, feat.contiguous(), offset, new_offset, bool(use_xyz), return_idx,
                True)
            ctx.offset = offset  # 已收拢 device int32（★H3 域判定消费; 短路分支不设, 慢路径不读）
        else:
            ctx.idx_from_kernel = False  # ★H3: 外传 idx（含防御越界行）→ backward 走掩码慢路径
            # grouping int32 载体契约（同 grouping.py 入口 .int() 口径; n << 2^31 cast 无损）
            idx = idx.to(dtype=torch.int32).contiguous()
            # idx 外传短路: npu_grouping 既有复用（E10 对偶, 不值单 kernel 双入口复杂化）;
            # grouping kernel 输出布局 = 坐标前特征后（grouping.cpp 实码注释）= D3 布局真值, 零转置集成;
            # use_xyz=false → WITH_XYZ=false 模板纯 gather（死计算跳过）
            out = ad_driving._C.npu_grouping(
                idx, feat.contiguous(), xyz if use_xyz else None, new_xyz if use_xyz else None, bool(use_xyz))
        ctx.idx = idx
        ctx.use_xyz = bool(use_xyz)
        ctx.new_xyz_is_alias = new_xyz_is_alias
        ctx.n = xyz.shape[0]
        ctx.c = feat.shape[1]
        ctx.nsample = int(nsample)
        if return_indx:
            ctx.mark_non_differentiable(idx)  # idx int32 不回流
        return (out, idx) if return_indx else out

    @staticmethod
    def backward(ctx, grad_out, grad_idx=None):
        # grad_idx 恒 None（idx 已 mark_non_differentiable; int 不回流）
        idx = ctx.idx
        n, c, nsample = ctx.n, ctx.c, ctx.nsample
        if ctx.use_xyz:
            # D3 布局真值切分（B5: cat 反向 = 坐标前 3 通道 / 特征后 c 通道）
            grad_rel = grad_out[..., :3].reshape(-1, 3)
            grad_f = grad_out[..., 3:].reshape(-1, c)
        else:
            grad_f = grad_out.reshape(-1, c)
        # 掩码链消除（profiling 依据: fused bwd W1 中 NonZero 117.3 + Index 191.3
        # + Slice 68.3 + GreaterEqual 8.1 + Less 12.0 + LogicalAnd 2.2 + Cast 11.5 = 410.7us 占 75.7%
        # vs 实际散射 InplaceScatterAdd 64.3us; W2 Index 单项 1122.3us 占 71.4%）:
        # 融合 kernel 产 idx 在声明域内恒合法——v2 padding 槽 idx=批首 start ∈ [0,n)（padding 语义
        # 声明）, 邻居槽 idx ∈ [start,end) ⊆ [0,n)（offset 累计 off[-1] ≤ n 契约）,
        # E7 越界防御已在 forward 侧完成（分组段分支置零）→ valid=(idx>=0)&(idx<n) 恒全真, 掩码链
        # （2 比较 + LogicalAnd + NonZero + 3×boolean Index + Slice）为纯开销 → 快路径免掩码直
        # index_add_; 声明域外才走掩码慢路径（防御保留, 行为零变化）。
        # 域判定（host 侧, 零额外大 kernel）:
        #   b==1 单批 start=0<n 恒成立（n≥1 桥接防护）→ 快路径零同步;
        #   b>1 多批融合 idx 唯一越界源 = 尾部空批 start==n（v2 padding）——offset 值域
        #   判定（单次 .item() 同步, 吸收 host 提前量不增墙钟; start==n ⟺ off[:-1] 存在 ==n,
        #   累计非递减契约下仅尾批可能; off[-1]≤n 同检防御契约外输入→慢路径兜底）;
        #   idx 外传短路（ctx.idx_from_kernel=False, 含 -1/==n 防御行）恒慢路径。
        idxv = idx.view(-1).to(dtype=torch.int64)  # backward 唯一 .long()（F13: index_add_ 要求 int64）
        fast = False
        if ctx.idx_from_kernel:
            off = ctx.offset
            b = off.shape[0]
            if b == 1:
                fast = True
            else:
                guard = (off[: b - 1].max() < n) & (off[b - 1] <= n)
                fast = bool(guard.item())
        if fast:
            grad_feat = torch.zeros((n, c), dtype=grad_out.dtype, device=grad_out.device)
            grad_feat.index_add_(0, idxv, grad_f)  # scatter-add（重复索引累加）
            if ctx.use_xyz:
                grad_xyz = torch.zeros((n, 3), dtype=grad_out.dtype, device=grad_out.device)
                grad_xyz.index_add_(0, idxv, grad_rel)  # grad_xyz[idx] += grad_rel
                # grad_new_xyz = -Σ_k grad_rel（sum 不乘 valid 掩码——
                # 仅 E7 域与"真 NPU autograd"有差（forward 置零行）, E7 不做数值对拍; 合法域逐位一致）
                grad_new_xyz = -grad_rel.view(-1, nsample, 3).sum(dim=1)
                if ctx.new_xyz_is_alias:
                    grad_xyz = grad_xyz + grad_new_xyz  # E3: new_xyz=xyz 别名链合并（两路之和）
                # 10 元梯序 = (nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz,
                #             return_indx, caller_grad_enabled)
                return None, grad_xyz, (None if ctx.new_xyz_is_alias else grad_new_xyz), grad_feat, \
                    None, None, None, None, None, None
            return None, None, None, grad_feat, None, None, None, None, None, None
        # E7 越界域防御慢路径（参考实现=UB, NPU 定义=forward grouping 置零）: 掩码过滤后 index_add_。
        # v2 padding 槽 idx=start ∈ [0, n) 恒通过掩码 → 其梯度累加至批首点 = golden 语义
        valid = (idx >= 0) & (idx < n)
        vmask = valid.view(-1)
        if not ctx.use_xyz:
            grad_feat = torch.zeros((n, c), dtype=grad_out.dtype, device=grad_out.device)
            grad_feat.index_add_(0, idxv[vmask], grad_f[vmask])  # scatter-add（重复索引累加）
            return None, None, None, grad_feat, None, None, None, None, None, None
        grad_feat = torch.zeros((n, c), dtype=grad_out.dtype, device=grad_out.device)
        grad_feat.index_add_(0, idxv[vmask], grad_f[vmask])  # scatter-add（重复索引累加）
        grad_xyz = torch.zeros((n, 3), dtype=grad_out.dtype, device=grad_out.device)
        grad_xyz.index_add_(0, idxv[vmask], grad_rel[vmask])  # grad_xyz[idx] += grad_rel
        # grad_new_xyz = -Σ_k grad_rel（sum 不乘 valid 掩码——
        # 仅 E7 域与"真 NPU autograd"有差（forward 置零行）, E7 不做数值对拍; 合法域逐位一致）
        grad_new_xyz = -grad_rel.view(-1, nsample, 3).sum(dim=1)
        if ctx.new_xyz_is_alias:
            grad_xyz = grad_xyz + grad_new_xyz  # E3: new_xyz=xyz 别名链合并（两路之和）
        # 10 元梯序 = (nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz,
        #             return_indx, caller_grad_enabled)
        return None, grad_xyz, (None if ctx.new_xyz_is_alias else grad_new_xyz), grad_feat, \
            None, None, None, None, None, None


def queryandgroup(nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True, return_indx=False):
    # caller 上下文采样 grad 态后传入 apply（⛔ forward 内 torch.is_grad_enabled() 恒 False
    # ——Function.apply 的 forward 运行于 no-grad 模式, 禁在 forward 内判定）
    return QueryAndGroup.apply(nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                               use_xyz, return_indx, torch.is_grad_enabled())
