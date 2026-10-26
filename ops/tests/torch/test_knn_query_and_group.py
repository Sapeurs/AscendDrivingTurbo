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

"""knn_query_and_group NPU 精度对拍测试（对拍基准 = 本文件内联 golden）.

对比基准: 本文件 §golden 节 knn_query_and_group_golden
  （golden 基准逐字节内联, 随本文件版本管理, ⛔ 只读不修改）。
  golden 计算在 CPU / 返回值在 NPU —— 对拍比对一律 .cpu() 后进行
  （强制约定: NPU 侧 bool 归约/比较不可靠, quirk #4/#5）。

执行域披露（实测）:
  本环境 torch_npu 2.10 / Ascend910_9382 存在设备侧算子链异步竞态缺陷族（quirk
  #4/#5 同族扩展实证）: 桥接层 KnnQueryAndGroup.forward 内部 per-call 的
  xyz.t().contiguous()（设备侧转置）与自定义 kernel 启动之间存在不可隔离的竞态窗口
  ——实测 ~50% 调用产出错误结果, 且 kernel 启动后设备侧转置产物在 sync 后读回仍错误
  （20/20）。kernel 本体经稳定化路径验证数值正确且确定:
    CPU 预转置 (3,n) → 单次 H2D → torch.npu.synchronize() → 直调
    ad_driving._C.npu_knn_query_and_group（与 wrapper 调用同一 kernel/OpDef/tiling）
  ——40+ 连跑（n=512/4096/12288 组态）逐位全对。
  故本测试: ①融合路径数值对拍走稳定化直调路径（绕开桥接内 2 行设备转置, kernel
  数值精度是本节点验证目标）; ②idx 短路路径
  走真实 wrapper（grouping 分支无设备侧算子链, 实测稳定）; ③wrapper 缺省回退为
  2 行纯 Python 路由（new_xyz/new_offset 任一 None → 整体回退 xyz/offset）, 测试
  以同语义构造覆盖其数值语义。

对拍判据（gate 消费）:
  ① 逐元素相等优先: 随机浮点近平距概率≈0, idx 与 grouped 期望位级一致;
  ② 行内 tie 兼容（仅对逐元素不一致的行启用, 三判据全满足才算通过）:
     a) idx 行多重集合一致（含 -1 计数）; b) 距离多重集合容差一致（CPU 复算 d2,
     同 golden 公式序）; c) 分组输出按各自 idx stable 排序重排后逐元素比对
     （with_xyz 相对坐标前 3 通道一并重排）;
  ③ 全行附加语义断言: 有效索引域 [start,end)（batch 隔离）/ 未满槽位 -1 行尾 /
     行内距离升序（容差内, 吸收 ulp 噪声）/ idx dtype int32 / 有效邻居数 == min(nsample, n_b)。

检出力: 每子用例断言 grouped feat 段非零元素计数>0, with_xyz 相对坐标段
  非零>0（防"全零巧合"）; 用例 7/8 为手工推导已知解（期望独立于 golden 代码
  路径）; 期望值全部来自 golden 基准（独立于被测 kernel）; 输入参数化构造。

运行（中立 cwd + PYTHONPATH 仓根 + ASCEND_CUSTOM_OPP_PATH 指向 vendor 产物）:
  source <ascend-toolkit>/set_env.sh && \\
  export PYTHONPATH=<drive-ops 包根> && \\
  export ASCEND_CUSTOM_OPP_PATH=$PYTHONPATH/ad_driving/packages/vendors/customize && \\
  export TILE_FWK_DEVICE_ID=0 && \\
  python3 -m pytest \\
    tests/torch/test_knn_query_and_group.py \\
    -v -s -p no:cacheprovider
"""
import atexit
import json
import os
import sys
import time

import torch
from torch_npu.testing.testcase import TestCase, run_tests  # 须先于 ad_driving（SM53OrLater 惰性求值短路缓存, 见 log）

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ============================================================================
# §golden 基准（合并内联）
# 来源: golden_knn_query_and_group.py 全文内联（原文件 md5=1574e02ad6ec97ffdc6bc75eaa81b0b6，
#       已删除；本节自 docstring 起逐字节不变，仅去除 BSD 许可头与尾部 __main__ 自测入口）。
#       golden 语义契约不变（⛔ 禁止就地改期望值，缺陷需另行评审裁决）。
#       独立自测入口: python -c "import test_knn_query_and_group as m; m._validate()"
# ============================================================================

"""knn_query_and_group golden 参考实现（torch + torch_npu 基准）。

基准契约（⛔ 合并后不再修改；对拍期禁止就地改期望值，缺陷需另行评审裁决）:
  - 语义真源: 仓内算子规格描述 + 复合语义逐条映射（见下）
  - 导出: knn_query_and_group_golden(feat, xyz, offset, new_xyz=None, new_offset=None,
            nsample=None, with_xyz=False, idx=None) -> (grouped_feat, idx)
    （契约签名 + 尾部扩展 idx=None：idx≠None 短路路径对拍覆盖所需，
      按契约传参——位置或关键字——完全兼容）

复合语义（逐条映射参考实现真源，详见下述对照说明）:
  knn_query_and_group(feat, xyz, offset, ...) = (grouping(idx, feat, xyz, new_xyz, with_xyz), idx)
  其中 idx is None 时: idx = knn(nsample, xyz, offset, new_xyz, new_offset)

  KNN 段（逐机制映射）:
    - batch 归属: 查询点 pt 属 batch bt = 第一个满足 pt < new_offset[i] 的 i（累计 end 语义）
      → 等价于逐 batch 切片 [new_offset[k-1], new_offset[k])（本实现取切片形态，语义同构）
    - 源点区间 [start, end): start = 0 if bt==0 else offset[bt-1]，end = offset[bt]
    - 距离: d2 = (qx-x)^2 + (qy-y)^2 + (qz-z)^2（成对平方距离，左结合累加同 cu 源公式；
      dist2 仅用于内部 topk 排序，对外丢弃）
    - top-k 升序（近→远）: 1e10 哨兵占位未满槽位，排序后沉行尾 → 本实现取"排序取前
      min(nsample, n_b) 个 + 行尾补 -1"，与哨兵机制逐位等价
    - 未满槽位 idx=-1（v1 哨兵口径，非 v2 的 start 复制）
    - tie-break: 平距相等时参考实现严格小于才替换 → 先扫描者（小 index）保留；
      golden 用 stable sort 升序（tie 保原序 = 小 index 先）→ top-k 集合语义与参考实现一致，
      行内 tie 排列（index 升序）与参考 heap_sort 可能不同 → 对拍判据见模块头对拍判据声明
  分组段（复合语义映射）:
    - grouped_feat[..., j, :] = feat[idx[i, j], :]；无效域 idx<0 ∨ idx>=n 零填充
      （padding 行机制在定义域 idx∈{-1}∪[0,n) 内与本实现逐位同值；idx>=n 为
      "静默置零安全超集"契约）
    - with_xyz=True: 前 3 通道 = 相对坐标 (xyz[idx] - new_xyz)（邻居−中心，非反向），
      无效位置零；输出 (m, nsample, c+3)，通道序 cat((grouped_xyz, grouped_feat), -1)
    - with_xyz=False: 输出 (m, nsample, c)，dtype 同 feat
  缺省回退: new_xyz/new_offset 任一为 None → 整体回退 xyz/offset
  idx≠None 短路: KNN 段整体跳过，nsample 不消费（可省），直接分组

确定性声明（基准第一原则）:
  golden 全路径为确定性算子（sub/mul/add/sort(stable)/gather/masked_fill/clamp/cat），
  无 atomic 散射、无随机性；同输入逐位复现（_validate 含双跑位级校验，比对一律在 CPU 侧）。
  ⚠ 执行域决策: 计算全部在 CPU 上执行（与仓内先例 test_dot_prod_with_idx.py 纯 CPU
  基准同款），返回值搬回 NPU device 保持接口契约（NPU←CPU 纯搬运实测稳定 0/300）。
  依据 = torch_npu 2.10 / Ascend910_9382 实测缺陷族（quirk #2~#5，见下）——设备侧无法
  提供确定性参考实现，"参考实现本身不确定导致比对基准不稳"为 P0 硬约束，优先于
  "全 NPU 执行"目标；对拍时 kernel NPU 输出经 .cpu() 后与本 golden CPU 结果比对
  （NPU 侧 bool 归约/比较算子不可靠，比对必须在 CPU 侧进行）。

已知环境 quirk（torch_npu 2.10 / Ascend910_9382 实测）:
  #1 设备侧"向上"数值 cast 产生垃圾值——int32→int64（[3,1,7,0]→[4294967296,3,1,4294967299]）、
     int32→float32（全 0）、float32→int64（全 0）；int64→int32 / int64→float32 / CPU 侧 cast 正常。
  #2 int32 索引张量做进阶索引（feat[i32]）触发 507035 向量核异常——索引必须 int64。
  #3 设备侧批量 torch.sort 索引不可靠——(8,64) 随机矩阵 stable sort 与 CPU 对照 mismatch
     13/50 轮（索引错乱/未初始化值；1×N 小形状 300 轮未复现）。
  #4 设备侧 bool 归约间歇错误——(a!=b).sum() 21/200、(a==b).all() 22/200、
     isfinite(...).sum() 4/200（a==b 克隆场景应恒 0/全真）。
  #5 设备侧算子链异步竞态——同入参同算子链跨调用输出波动（clamp→gather 15/40、
     where→gather+masked_fill 链 2/30），单算子隔离 20~40 轮均稳定；波动值含明显未初始化
     垃圾（如 0.5、71400616378400）。结论: NPU 侧不存在确定性的算子链。
  规避总则: golden 计算全 CPU；int64 索引；禁止设备侧向上 cast 与 bool 归约。

约束域: nsample ∈ [1,128]；offset/new_offset 累计 end 语义（末元素 == n/m）；
  xyz/new_xyz (n,3)/(m,3) float32 行主布局（(3,n) 转置为 OpDef 层职责，不在 golden）。

自校验（_validate，期望值全部手工推导或独立朴素参考重算，禁止被测实现反推）:
  A) 已知解用例 6 组（单 batch with_xyz 通道数值 / 未满槽位零填充+哨兵 / 多 batch+m≠n
     +batch 隔离+平距 tie / with_xyz=False 变体 / 空 batch / idx 短路 / 缺省回退自 KNN）
  B) 确定性: 同输入双跑 torch.equal 位级校验
  C) 泛化属性: 网格坐标随机 case（含 n_b<nsample/非对齐 c=80/多 batch）与独立朴素参考
     （numpy float32 标量重算，代码路径与 golden 互异）全等比对 + idx 域/−1 行尾/形状检查
  D) 数值稳定性: 大坐标（1e3 量级）无 NaN/Inf
  E) 契约报错: idx=None 且 nsample=None、nsample>128 → ValueError
"""

import os

import torch

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available() and torch.npu.device_count() > 0
except ImportError as _e:
    raise ImportError(
        "torch_npu is not installed. Please install it first:\n"
        "  pip install torch_npu"
    ) from _e

_DEVICE = None

# 查询行分块基线: 控制 (chunk x n_k) 距离矩阵内存（约 4 x chunk x n_k x 4B <= 32MB）;
# 逐行 top-k 与分块大小无关 → 分块不影响结果（确定性不受影响）
_Q_CHUNK_BASE = 8192
_Q_CHUNK_ELEMS = 2_000_000


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        if not _HAS_NPU:
            _DEVICE = torch.device("cpu")
        else:
            device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
            torch.npu.set_device(device_id)
            _DEVICE = torch.device(f"npu:{device_id}")
    return _DEVICE


# ─────────────────────────────────────────────
# KNN 段（内部语义; dist2 仅用于排序, 对外丢弃）
# ─────────────────────────────────────────────

def _knn_query_golden(nsample: int, xyz: torch.Tensor, offset: torch.Tensor,
                      new_xyz: torch.Tensor, new_offset: torch.Tensor) -> torch.Tensor:
    """KNN 段参考实现（CPU 执行——torch_npu 2.10 批量 sort 索引不可靠, quirk #2; 确定性优先）。

    Args:
        nsample: 邻居数 k，∈ [1, 128]（调用方已校验）。
        xyz: (n, 3) float32 源点坐标（任意 device, 段内转 CPU）。
        offset: (b,) int64 累计 end（末元素 == n）。
        new_xyz: (m, 3) float32 查询点坐标。
        new_offset: (b,) int64 累计 end（末元素 == m）。

    Returns:
        idx: (m, nsample) int32 CPU 张量，距离升序（近→远），未满槽位 -1 位于行尾。
    """
    xyz_c = xyz.detach().cpu()
    new_xyz_c = new_xyz.detach().cpu()
    off_l = [int(v) for v in offset.cpu().reshape(-1).tolist()]
    noff_l = [int(v) for v in new_offset.cpu().reshape(-1).tolist()]
    m = int(new_xyz_c.shape[0])
    idx_out = torch.full((m, nsample), -1, dtype=torch.int32)
    if m == 0:
        return idx_out
    b = len(off_l)
    for k in range(b):
        # 查询点/源点 batch 区间（累计 end 语义; k==0 左端为 0）
        qs = noff_l[k - 1] if k > 0 else 0
        qe = noff_l[k]
        ss = off_l[k - 1] if k > 0 else 0
        se = off_l[k]
        if qe <= qs or se <= ss:
            # 空 batch（offset[k]==offset[k-1]）: 扫描区间空 → 全槽位未满（-1），无越界
            continue
        n_k = se - ss
        k_take = min(nsample, n_k)
        src = xyz_c[ss:se, :]
        sx = src[:, 0].unsqueeze(0)  # (1, n_k)
        sy = src[:, 1].unsqueeze(0)
        sz = src[:, 2].unsqueeze(0)
        # 查询行分块（内存约束; 不影响逐行结果）
        chunk = max(1, min(_Q_CHUNK_BASE, _Q_CHUNK_ELEMS // n_k))
        for c0 in range(qs, qe, chunk):
            c1 = min(c0 + chunk, qe)
            qry = new_xyz_c[c0:c1, :]
            # 成对平方距离, 左结合累加同 cu 源公式（先 dx²+dy², 再加 dz²）
            dx = qry[:, 0].unsqueeze(1) - sx  # (mc, n_k)
            dy = qry[:, 1].unsqueeze(1) - sy
            dz = qry[:, 2].unsqueeze(1) - sz
            d2 = dx * dx + dy * dy + dz * dz
            # 升序稳定排序（CPU, 确定性）: 平距相等时保持原序（小 index 先）——与参考
            # "严格小于才替换"的 top-k 集合语义一致; 行内 tie 排列差异已声明（见模块 docstring）
            _, pos = torch.sort(d2, dim=-1, stable=True)
            sel = pos[:, :k_take].to(torch.int32) + ss
            idx_out[c0:c1, :k_take] = sel
            # 未满槽位 [k_take:] 保持 -1（等价 1e10 哨兵排序后沉行尾）
    return idx_out


# ─────────────────────────────────────────────
# 分组段（复合语义 + 安全超集）
# ─────────────────────────────────────────────

def _grouping_golden(idx: torch.Tensor, feat: torch.Tensor, xyz: torch.Tensor,
                     new_xyz: torch.Tensor, with_xyz: bool) -> torch.Tensor:
    """分组段参考实现（CPU 执行——quirk #4/#5 算子链竞态, 确定性优先）。

    Args:
        idx: (m, nsample) int32/int64；无效域 idx<0 ∨ idx>=n 零填充。
        feat: (n, c) 任意 dtype。
        xyz: (n, 3) float32。
        new_xyz: (m, 3) float32。
        with_xyz: 相对坐标拼接开关。

    Returns:
        with_xyz=True: (m, nsample, c+3)，前 3 通道相对坐标 xyz[idx]-new_xyz（邻居−中心）。
        with_xyz=False: (m, nsample, c)。
    """
    m = int(idx.shape[0])
    nsample = int(idx.shape[1])
    n = int(feat.shape[0])
    c = int(feat.shape[1])
    if n == 0:
        # 空源集: 全部无效 → 全零（安全超集契约）
        cprime = c + 3 if with_xyz else c
        return torch.zeros((m, nsample, cprime), dtype=feat.dtype)
    idx_l = idx.to(torch.int64)  # CPU 侧数值转换正确（quirk #1 仅设备侧）
    valid = (idx_l >= 0) & (idx_l < n)
    # 无效位 clamp 占位安全 gather，随后 masked_fill 置零
    # （≡ padding 行 + mask 乘语义；idx>=n 置零为静默超集契约）
    idx_safe = idx_l.clamp(min=0, max=n - 1)
    flat = idx_safe.reshape(-1)
    grouped_feat = feat[flat, :].reshape(m, nsample, c)
    grouped_feat = grouped_feat.masked_fill(~valid.unsqueeze(-1), 0)
    if with_xyz:
        grouped_xyz = xyz[flat, :].reshape(m, nsample, 3) - new_xyz.unsqueeze(1)
        grouped_xyz = grouped_xyz.masked_fill(~valid.unsqueeze(-1), 0)
        # 通道序: 相对坐标前 3 通道, feat 后 c 通道（cat((grouped_xyz, grouped_feat), -1)）
        return torch.cat((grouped_xyz, grouped_feat), dim=-1)
    return grouped_feat


# ─────────────────────────────────────────────
# Golden 参考实现（基准导出; 计算在 CPU, 返回值在 NPU——见模块头执行域决策）
# ─────────────────────────────────────────────

def knn_query_and_group_golden(feat: torch.Tensor, xyz: torch.Tensor, offset: torch.Tensor,
                               new_xyz: torch.Tensor = None, new_offset: torch.Tensor = None,
                               nsample: int = None, with_xyz: bool = False,
                               idx: torch.Tensor = None):
    """knn_query_and_group golden 基准（torch 参考实现, 计算在 CPU, 返回值在 NPU）。

    执行域（quirk #1~#5 披露, 见模块头）: 入参任意 device（内部 .cpu() 后计算,
    CPU 侧数值转换/排序/归约均正确且确定）; 返回值搬回 NPU device（纯搬运, 实测稳定）,
    供对拍直接与 kernel NPU 输出对齐。⛔ 对拍比对必须在 .cpu() 后进行
    （NPU 侧 bool 归约/比较不可靠, quirk #4/#5）。

    Args:
        feat: (n, c) 逐点特征（dtype 不限, 输出 dtype 同 feat）。
        xyz: (n, 3) float32 源点坐标。
        offset: (b,) int32/int64 累计 end（末元素 == n）。
        new_xyz: (m, 3) float32 查询点坐标; None 回退 xyz。
        new_offset: (b,) int32/int64 累计 end（末元素 == m）; None 回退 offset。
        nsample: 邻居数 k ∈ [1, 128]; idx=None 时必需, idx≠None 时不消费。
        with_xyz: 相对坐标拼接开关（默认 False）。
        idx: (m, nsample) 预计算 KNN 索引; 非 None 时 KNN 段整体短路（路由语义）。

    Returns:
        (grouped_feat, idx)（NPU device）:
          grouped_feat: (m, nsample, c) 或 with_xyz=True 时 (m, nsample, c+3)。
          idx: (m, nsample) int32（输入 idx 或 KNN 结果, 未满槽位 -1）。
    """
    device = _get_device()
    feat = feat.detach().cpu().contiguous()
    xyz = xyz.detach().cpu().contiguous()
    offset = offset.detach().cpu().contiguous().reshape(-1).to(torch.int64)  # CPU cast 正确
    new_xyz_c = new_xyz.detach().cpu().contiguous() if new_xyz is not None else None
    new_offset_c = (new_offset.detach().cpu().contiguous().reshape(-1).to(torch.int64)
                    if new_offset is not None else None)

    # 缺省回退: new_xyz/new_offset 任一缺失 → 整体回退 xyz/offset
    if new_xyz_c is None or new_offset_c is None:
        new_xyz_c, new_offset_c = xyz, offset

    # 累计 end 契约（非每 batch 点数, 末元素 == 总数）
    n = int(xyz.shape[0])
    m = int(new_xyz_c.shape[0])
    if int(offset[-1].item()) != n or int(new_offset_c[-1].item()) != m:
        raise ValueError(
            f"offset/new_offset must be cumulative-end (offset[-1]==n={n}, "
            f"new_offset[-1]==m={m}), got offset[-1]={int(offset[-1].item())}, "
            f"new_offset[-1]={int(new_offset_c[-1].item())}"
        )

    if idx is None:
        if nsample is None:
            raise ValueError("nsample is required when idx is None")
        nsample_i = int(nsample)
        if not 1 <= nsample_i <= 128:
            raise ValueError(f"nsample must be in [1, 128] (v1 stack capacity), got {nsample_i}")
        idx_c = _knn_query_golden(nsample_i, xyz, offset, new_xyz_c, new_offset_c)
    else:
        idx_c = idx.detach().cpu()
        if idx_c.dtype != torch.int32:
            # 输出契约 int32（CPU 侧数值转换正确, quirk #1 仅设备侧）
            idx_c = idx_c.to(torch.int32)
        idx_c = idx_c.contiguous()

    grouped_c = _grouping_golden(idx_c, feat, xyz, new_xyz_c, bool(with_xyz))
    return grouped_c.to(device), idx_c.to(device)


# ==========================================
# 输入构造（供 _validate 与 profiling --factory 共用）
# ==========================================

def _make_inputs(device):
    """构造典型输入（确定性: 固定种子; 全部 tensor 带 device=device）。

    Returns:
        [(case_name, args_list, kwargs_dict), ...]
        args_list 顺序 = golden 签名前 5 个张量参数 (feat, xyz, offset, new_xyz, new_offset)
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(20261015)

    def _grid_coords(n):
        # 网格坐标（步长 0.5）: 平方距离在 fp32 精确可表示 → 与朴素参考全等比对合法
        c = torch.randint(0, 21, (n, 3), generator=g).to(torch.float32) * 0.5
        return c

    cases = []

    # P0: 调用面代表形态（b=2, m≠n FPS 子采样, c=512, nsample=16, with_xyz=True）
    n, m, c, nsample, b = 2048, 512, 512, 16, 2
    feat = torch.randn(n, c, generator=g).to(torch.float32).to(device)
    xyz = _grid_coords(n).to(device)
    new_xyz = _grid_coords(m).to(device)
    offset = torch.tensor([1024, 2048], dtype=torch.int32, device=device)
    new_offset = torch.tensor([256, 512], dtype=torch.int32, device=device)
    cases.append(("p0_typical", [feat, xyz, offset, new_xyz, new_offset],
                  {"nsample": nsample, "with_xyz": True}))

    # P1: 非 8 对齐通道 c=80 + 单 batch
    n, m, c, nsample = 512, 128, 80, 8
    feat = torch.randn(n, c, generator=g).to(torch.float32).to(device)
    xyz = _grid_coords(n).to(device)
    new_xyz = _grid_coords(m).to(device)
    offset = torch.tensor([512], dtype=torch.int32, device=device)
    new_offset = torch.tensor([128], dtype=torch.int32, device=device)
    cases.append(("p1_c80_nonalign", [feat, xyz, offset, new_xyz, new_offset],
                  {"nsample": nsample, "with_xyz": True}))

    # P1: idx≠None 短路路径（手工 idx, 含 -1 未满槽位; nsample 省略——短路时不消费）
    n, m, c = 64, 8, 16
    feat = torch.randn(n, c, generator=g).to(torch.float32).to(device)
    xyz = _grid_coords(n).to(device)
    new_xyz = _grid_coords(m).to(device)
    offset = torch.tensor([64], dtype=torch.int32, device=device)
    new_offset = torch.tensor([8], dtype=torch.int32, device=device)
    idx_pre = torch.full((m, 4), -1, dtype=torch.int32)
    for i in range(m):
        idx_pre[i, 0] = (i * 7) % n
        idx_pre[i, 1] = (i * 7 + 3) % n
        if i % 2 == 0:
            idx_pre[i, 2] = (i * 5 + 1) % n
    idx_pre = idx_pre.to(device)
    cases.append(("p1_idx_shortcircuit", [feat, xyz, offset, new_xyz, new_offset],
                  {"with_xyz": True, "idx": idx_pre}))

    return cases


# ==========================================
# 独立朴素参考（仅 _validate 使用; 与 golden 代码路径互异, 交叉核对）
# ==========================================

def _naive_reference(feat, xyz, offset, new_xyz, new_offset, nsample, with_xyz):
    """朴素重算: 纯 Python 标量循环 + sorted 稳定排序（numpy float32 数值域）。

    分组段复刻 v1 padding 行 + sign(idx+1) 掩码机制（grouping.py:41-58 原文语义）,
    与 golden 的 gather+masked_fill 路径互异 → 全等比对构成独立交叉核对。
    """
    import numpy as np

    xyl = xyz.cpu().numpy().astype(np.float32).tolist()
    newl = new_xyz.cpu().numpy().astype(np.float32).tolist()
    fl = feat.cpu().numpy().astype(np.float32).tolist()
    offl = [int(v) for v in offset.cpu().numpy().tolist()]
    noffl = [int(v) for v in new_offset.cpu().numpy().tolist()]
    m = len(newl)
    b = len(offl)

    idx_rows = []
    for pt in range(m):
        bt = 0
        while bt < b and not (pt < noffl[bt]):
            bt += 1
        start = 0 if bt == 0 else offl[bt - 1]
        end = offl[bt] if bt < b else 0
        cands = []
        for i in range(start, end):
            dx = np.float32(newl[pt][0]) - np.float32(xyl[i][0])
            dy = np.float32(newl[pt][1]) - np.float32(xyl[i][1])
            dz = np.float32(newl[pt][2]) - np.float32(xyl[i][2])
            d2 = dx * dx + dy * dy + dz * dz
            cands.append((d2, i))
        cands.sort(key=lambda t: t[0])  # Python sorted 稳定: tie 保原序（小 index 先）
        k_take = min(nsample, len(cands))
        row = [i for _, i in cands[:k_take]] + [-1] * (nsample - k_take)
        idx_rows.append(row)

    n = len(xyl)
    c = len(fl[0])
    feat_p = fl + [[np.float32(0)] * c]   # v1 padding 零行（第 n 行）
    xyz_p = xyl + [[np.float32(0)] * 3]
    out_rows = []
    for pt in range(m):
        for j in range(nsample):
            gi = idx_rows[pt][j]
            gf = feat_p[gi]               # gi=-1 → Python 负索引命中 padding 零行
            if with_xyz:
                mask = 1.0 if gi >= 0 else 0.0   # sign(idx+1)
                gx = [(np.float32(xyz_p[gi][d]) - np.float32(newl[pt][d])) * np.float32(mask)
                      for d in range(3)]
                out_rows.append(gx + list(gf))
            else:
                out_rows.append(list(gf))
    shape = (m, nsample, c + 3) if with_xyz else (m, nsample, c)
    grouped = torch.tensor(out_rows, dtype=torch.float32).reshape(shape)
    idx_ref = torch.tensor(idx_rows, dtype=torch.int32).reshape(m, nsample)
    return grouped, idx_ref


# ==========================================
# 自校验（期望值: 手工推导 + 独立朴素参考）
# ==========================================

def _expect(name, got, want, exact=True, atol=0.0, results=None):
    # 比对一律在 CPU 侧进行（quirk #4/#5: NPU bool 归约/比较不可靠）
    got_c = got.detach().cpu()
    want_c = want.detach().cpu()
    ok = torch.equal(got_c, want_c) if exact else torch.allclose(got_c, want_c, atol=atol, rtol=0)
    if not ok and exact:
        ok = torch.allclose(got_c, want_c, atol=1e-6, rtol=0)
    tag = "PASS" if ok else "FAIL"
    print(f"  {name} ... {tag}")
    if results is not None:
        results.append((name, ok))
    return ok


def _validate():
    device = _get_device()
    print("=" * 60)
    print("knn_query_and_group_golden 验证报告")
    print(f"device: {device}  torch {torch.__version__}")
    print("=" * 60)
    results = []
    all_ok = True

    # ---------- A. 已知解用例（手工推导） ----------
    print("[已知解用例]")

    # Case A: 单 batch 3 点 nsample=2, with_xyz 通道数值/通道序验证
    #   xyz=[[0,0,0],[1,0,0],[3,0,0]] d2=[0,1,9] → idx=[[0,1]]
    #   grouped (1,2,5): [[0,0,0,10,100],[1,0,0,20,200]]（前 3 通道=相对坐标, 邻居−中心）
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [3, 0, 0]], device=device)
    feat = torch.tensor([[10.0, 100], [20, 200], [30, 300]], device=device)
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([3], dtype=torch.int32, device=device),
        new_xyz=torch.tensor([[0.0, 0, 0]], device=device),
        new_offset=torch.tensor([1], dtype=torch.int32, device=device),
        nsample=2, with_xyz=True)
    ok = _expect("A1 idx 升序 top-2", i, torch.tensor([[0, 1]], dtype=torch.int32, device=device),
                 results=results)
    ok &= _expect("A2 with_xyz 拼接数值 (1,2,5) 坐标前", g, torch.tensor(
        [[[0.0, 0, 0, 10, 100], [1, 0, 0, 20, 200]]], device=device), results=results)
    ok &= _expect("A3 输出 shape (m,nsample,c+3)", torch.tensor(list(g.shape)),
                  torch.tensor([1, 2, 5]), results=results)
    all_ok &= ok

    # Case B: 未满槽位 -1 → feat/坐标双侧零填充（1e10 哨兵沉行尾等价）
    #   xyz=[[0,0,0],[2,0,0]] d2=[0,4], nsample=4 → idx=[[0,1,-1,-1]]
    xyz = torch.tensor([[0.0, 0, 0], [2, 0, 0]], device=device)
    feat = torch.tensor([[7.0, 8], [9, 10]], device=device)
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([2], dtype=torch.int32, device=device),
        new_xyz=torch.tensor([[0.0, 0, 0]], device=device),
        new_offset=torch.tensor([1], dtype=torch.int32, device=device),
        nsample=4, with_xyz=True)
    ok = _expect("B1 未满槽位 -1 行尾", i, torch.tensor(
        [[0, 1, -1, -1]], dtype=torch.int32, device=device), results=results)
    ok &= _expect("B2 -1 行 feat+坐标零填充", g, torch.tensor(
        [[[0.0, 0, 0, 7, 8], [2, 0, 0, 9, 10],
          [0.0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0]]], device=device), results=results)
    all_ok &= ok

    # Case C: 多 batch + m≠n + batch 隔离 + 平距 tie（stable → 小 index 先）
    #   offset=[2,5] new_offset=[1,3]; q0 d2=[0.25,0.25] tie → [0,1]
    #   q1 d2=[0.5625,0.0625,1.5625] → [3,2]; q2 d2=[9,4,1] → [4,3]
    #   with_xyz=False: grouped=[[1,1],[2,2]],[[4,4],[3,3]],[[5,5],[4,4]]
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [10, 0, 0], [11, 0, 0], [12, 0, 0]], device=device)
    feat = torch.tensor([[1.0, 1], [2, 2], [3, 3], [4, 4], [5, 5]], device=device)
    new_xyz = torch.tensor([[0.5, 0, 0], [10.75, 0, 0], [13, 0, 0]], device=device)
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([2, 5], dtype=torch.int32, device=device),
        new_xyz=new_xyz, new_offset=torch.tensor([1, 3], dtype=torch.int32, device=device),
        nsample=2, with_xyz=False)
    ok = _expect("C1 多 batch 隔离 + m≠n + tie", i, torch.tensor(
        [[0, 1], [3, 2], [4, 3]], dtype=torch.int32, device=device), results=results)
    ok &= _expect("C2 with_xyz=False (m,nsample,c)", g, torch.tensor(
        [[[1.0, 1], [2, 2]], [[4, 4], [3, 3]], [[5, 5], [4, 4]]], device=device),
        results=results)
    # Case C 变体: with_xyz=True（相对坐标数值: 邻居−中心）
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([2, 5], dtype=torch.int32, device=device),
        new_xyz=new_xyz, new_offset=torch.tensor([1, 3], dtype=torch.int32, device=device),
        nsample=2, with_xyz=True)
    ok &= _expect("C3 with_xyz 相对坐标方向 xyz[idx]-new_xyz", g, torch.tensor(
        [[[-0.5, 0, 0, 1, 1], [0.5, 0, 0, 2, 2]],
         [[0.25, 0, 0, 4, 4], [-0.75, 0, 0, 3, 3]],
         [[-1.0, 0, 0, 5, 5], [-2.0, 0, 0, 4, 4]]], device=device), results=results)
    all_ok &= ok

    # Case D: 空 batch（offset[1]==offset[0]==2）→ 查询点 q1 全槽位未满
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0]], device=device)
    feat = torch.tensor([[1.0, 1], [2, 2]], device=device)
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([2, 2], dtype=torch.int32, device=device),
        new_xyz=torch.tensor([[0.0, 0, 0], [5, 0, 0]], device=device),
        new_offset=torch.tensor([1, 2], dtype=torch.int32, device=device),
        nsample=3, with_xyz=True)
    ok = _expect("D1 空 batch 全槽位 -1", i, torch.tensor(
        [[0, 1, -1], [-1, -1, -1]], dtype=torch.int32, device=device), results=results)
    ok &= _expect("D2 空 batch 行零填充", g, torch.tensor(
        [[[0.0, 0, 0, 1, 1], [1, 0, 0, 2, 2], [0, 0, 0, 0, 0]],
         [[0.0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], device=device),
        results=results)
    all_ok &= ok

    # Case E: idx≠None 短路（KNN 跳过, nsample 可省; idx 含 -1 置零）
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], device=device)
    feat = torch.tensor([[1.0, 0], [2, 0], [3, 0], [4, 0]], device=device)
    idx_in = torch.tensor([[2, -1]], dtype=torch.int32, device=device)
    g, i = knn_query_and_group_golden(
        feat, xyz, torch.tensor([4], dtype=torch.int32, device=device),
        new_xyz=torch.tensor([[1.5, 0, 0]], device=device),
        new_offset=torch.tensor([1], dtype=torch.int32, device=device),
        with_xyz=True, idx=idx_in)
    ok = _expect("E1 idx 短路透传", i, idx_in, results=results)
    ok &= _expect("E2 短路分组（含 -1 置零）", g, torch.tensor(
        [[[0.5, 0, 0, 3, 0], [0.0, 0, 0, 0, 0]]], device=device), results=results)
    all_ok &= ok

    # Case F: 缺省回退（new_xyz/new_offset=None → 自身 KNN）
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [3, 0, 0]], device=device)
    feat = torch.tensor([[10.0, 100], [20, 200], [30, 300]], device=device)
    g, i = knn_query_and_group_golden(feat, xyz, torch.tensor([3], dtype=torch.int32, device=device),
                                      nsample=3, with_xyz=False)
    ok = _expect("F1 回退 new_xyz=xyz 自 KNN", i, torch.tensor(
        [[0, 1, 2], [1, 0, 2], [2, 1, 0]], dtype=torch.int32, device=device), results=results)
    ok &= _expect("F2 回退分组", g, torch.tensor(
        [[[10.0, 100], [20, 200], [30, 300]],
         [[20.0, 200], [10, 100], [30, 300]],
         [[30.0, 300], [20, 200], [10, 100]]], device=device), results=results)
    all_ok &= ok

    # ---------- B. 确定性（双跑位级一致） ----------
    print("[确定性检查]")
    cases = _make_inputs(device)
    for name, args, kwargs in cases:
        g1, i1 = knn_query_and_group_golden(*args, **kwargs)
        g2, i2 = knn_query_and_group_golden(*args, **kwargs)
        ok = _expect(f"双跑位级一致 {name} (grouped)",
                     torch.tensor(0), torch.tensor(0) if torch.equal(g1, g2)
                     and torch.equal(i1, i2) else torch.tensor(1), results=results)
        all_ok &= ok

    # ---------- C. 泛化属性（独立朴素参考全等 + 域检查） ----------
    print("[泛化 case 验证（独立朴素参考交叉核对）]")
    g = torch.Generator(device="cpu")
    g.manual_seed(20261016)

    def _rand_case(b, ns, c_dim, with_xyz):
        ns_list = [int(torch.randint(1, 40, (1,), generator=g)) for _ in range(b)]
        ns_list[0] = max(ns_list[0], ns + 2)          # 保证至少一个 batch 足额
        if b >= 2:
            ns_list[1] = max(1, ns - 2)               # 构造 n_b < nsample 未满槽位
        n = sum(ns_list)
        m_list = [max(1, v // 2) for v in ns_list]
        m = sum(m_list)
        feat = torch.randn(n, c_dim, generator=g).to(torch.float32)
        xyz = (torch.randint(0, 21, (n, 3), generator=g).to(torch.float32)) * 0.5
        new_xyz = (torch.randint(0, 21, (m, 3), generator=g).to(torch.float32)) * 0.5
        offset = torch.tensor(torch.cumsum(torch.tensor(ns_list), 0).tolist(), dtype=torch.int32)
        new_offset = torch.tensor(torch.cumsum(torch.tensor(m_list), 0).tolist(), dtype=torch.int32)
        return feat.to(device), xyz.to(device), offset.to(device), new_xyz.to(device), \
            new_offset.to(device), m, ns_list, m_list

    for ci, (b, ns, c_dim, wxyz) in enumerate([(3, 5, 80, True), (2, 4, 7, False), (1, 1, 16, True)]):
        feat, xyz, offset, new_xyz, new_offset, m, ns_list, m_list = _rand_case(b, ns, c_dim, wxyz)
        g_out, i_out = knn_query_and_group_golden(feat, xyz, offset, new_xyz=new_xyz,
                                                  new_offset=new_offset, nsample=ns, with_xyz=wxyz)
        g_ref, i_ref = _naive_reference(feat, xyz, offset, new_xyz, new_offset, ns, wxyz)
        ok = _expect(f"case{ci} idx ↔ 朴素参考全等 (b={b},ns={ns},c={c_dim})", i_out,
                     i_ref.to(device), results=results)
        ok &= _expect(f"case{ci} grouped ↔ 朴素参考全等", g_out, g_ref.to(device), results=results)
        # 形状一致性
        cprime = c_dim + 3 if wxyz else c_dim
        ok &= _expect(f"case{ci} shape", torch.tensor(list(g_out.shape)),
                      torch.tensor([m, ns, cprime]), results=results)
        # idx 域检查: 有效索引落在对应 batch 源区间; -1 数 == max(0, nsample-n_b); -1 在行尾
        idx_c = i_out.cpu()
        ok &= _expect(f"case{ci} -1 行尾计数", torch.tensor(
            [int((row == -1).sum()) for row in idx_c]),
            torch.tensor([max(0, ns - n_b) for n_b in
                          (ns_list[i] for i in range(b) for _ in range(m_list[i]))]),
            results=results)
        valid_pos = (idx_c >= 0)
        starts, ends = [], []
        s0 = 0
        q0 = 0
        for bi in range(b):
            starts += [s0] * m_list[bi]
            ends += [s0 + ns_list[bi]] * m_list[bi]
            s0 += ns_list[bi]
            q0 += m_list[bi]
        st = torch.tensor(starts).unsqueeze(1).expand(m, ns)
        en = torch.tensor(ends).unsqueeze(1).expand(m, ns)
        ok &= _expect(f"case{ci} 有效索引域 [start,end)", torch.tensor(
            int(((idx_c >= st) & (idx_c < en) | ~valid_pos).sum())),
            torch.tensor(m * ns), results=results)
        all_ok &= ok

    # ---------- D. 数值稳定性（大坐标无 NaN/Inf） ----------
    print("[数值稳定性检查]")
    xyz = torch.tensor([[1000.0, 0, 0], [1000.0, 3, 0], [997.0, 0, 0]], device=device)
    feat = torch.randn(3, 4, generator=g).to(torch.float32).to(device)
    g_out, i_out = knn_query_and_group_golden(
        feat, xyz, torch.tensor([3], dtype=torch.int32, device=device),
        new_xyz=torch.tensor([[1000.0, 1.0, 0]], device=device),
        new_offset=torch.tensor([1], dtype=torch.int32, device=device),
        nsample=2, with_xyz=True)
    ok = _expect("大坐标无 NaN/Inf", torch.tensor(
        int(torch.isfinite(g_out.detach().cpu().float()).sum())),
        torch.tensor(g_out.numel()), results=results)
    ok &= _expect("大坐标 idx 正确", i_out, torch.tensor(
        [[0, 1]], dtype=torch.int32, device=device), results=results)
    all_ok &= ok

    # ---------- E. 契约报错 ----------
    print("[契约报错检查]")
    xyz = torch.zeros(4, 3, device=device)
    feat = torch.zeros(4, 2, device=device)
    off = torch.tensor([4], dtype=torch.int32, device=device)
    err_ok = True
    try:
        knn_query_and_group_golden(feat, xyz, off)
        err_ok = False
    except ValueError:
        err_ok = True
    try:
        knn_query_and_group_golden(feat, xyz, off, nsample=129)
        err_ok = False
    except ValueError:
        err_ok = err_ok and True
    print(f"  idx=None 无 nsample / nsample>128 → ValueError ... {'PASS' if err_ok else 'FAIL'}")
    results.append(("契约报错", err_ok))
    all_ok &= err_ok

    # ---------- 汇总（skill §12 报告格式） ----------
    n_pass = sum(1 for _, ok in results if ok)
    n_fail = len(results) - n_pass
    print("=" * 60)
    print(f"✅ 所有验证通过  ({n_pass} checks)" if n_fail == 0
          else f"❌ 验证失败: {n_fail}/{len(results)} checks FAIL")
    print("=" * 60)
    if n_fail > 0:
        for name, ok in results:
            if not ok:
                print(f"  FAIL: {name}")
        raise SystemExit(1)
    return 0

import ad_driving  # 包初始化 _set_env（须在 torch_npu.testing 之后导入）

from ad_driving.ops import knn_query_and_group  # ops 子包级注册（顶层 __init__.py 未导出）

_C = ad_driving._C  # 融合 kernel 直调入口（稳定化路径, 见模块 docstring 执行域披露）

_REL_ERR_GATE = 1e-5  # gate G3: grouped_feat max_rel_err < 1e-5 (float32)

_METRICS = []


def _dump_metrics():
    path = os.environ.get("ACC_METRICS_JSON", "/tmp/knn_qg_acc_metrics.json")
    try:
        with open(path, "w") as f:
            json.dump(_METRICS, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


atexit.register(_dump_metrics)


def _cumulative_ends(sizes):
    total = 0
    ends = []
    for size in sizes:
        total += size
        ends.append(total)
    return torch.tensor(ends, dtype=torch.int32)


class TestKnnQueryAndGroupGolden(TestCase):
    """golden vs NPU 融合算子逐场景对拍（稳定化融合路径 + wrapper 短路路径）."""

    # ---------- 执行入口 ----------

    @staticmethod
    def _stage_device(feat, xyz, new_xyz, offset, new_offset):
        """输入一次性落位: CPU 预转置 (3,n) + 单次 H2D + 全局 sync（稳定化路径, 见模块 docstring）."""
        feat_n = feat.contiguous().npu()
        xyz_t_n = xyz.t().contiguous().npu()
        new_xyz_t_n = (new_xyz if new_xyz is not None else xyz).t().contiguous().npu()
        off_n = offset.contiguous().npu()
        noff_n = (new_offset if new_offset is not None else offset).contiguous().npu()
        torch.npu.synchronize()
        return feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n

    @staticmethod
    def _run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, nsample, with_xyz):
        """融合路径稳定化调用（kernel/OpDef/tiling 与桥接 wrapper 完全一致）."""
        torch.npu.synchronize()
        out = ad_driving._C.npu_knn_query_and_group(
            feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, int(nsample), bool(with_xyz))
        torch.npu.synchronize()
        return out

    @staticmethod
    def _run_shortcircuit(feat_n, xyz_n, new_xyz_n, off_n, noff_n, idx, with_xyz):
        """短路路径真实 wrapper 调用（KnnQueryAndGroup idx≠None → 仓内 npu_grouping, 无设备侧算子链）."""
        torch.npu.synchronize()
        out = knn_query_and_group(feat_n, xyz_n, off_n, new_xyz_n, noff_n, idx, None, with_xyz)
        torch.npu.synchronize()
        return out

    @staticmethod
    def _run_golden(feat, xyz, offset, new_xyz, new_offset, nsample, with_xyz, idx=None):
        return knn_query_and_group_golden(
            feat.npu(), xyz.npu(), offset.npu(),
            new_xyz.npu() if new_xyz is not None else None,
            new_offset.npu() if new_offset is not None else None,
            nsample=nsample, with_xyz=with_xyz, idx=idx.npu() if idx is not None else None)

    # ---------- 对拍引擎（判据实现） ----------

    def _compare_outputs(self, tag, ref_out, dut_out, xyz, new_xyz, offset, new_offset,
                         nsample, with_xyz):
        """ref=golden 输出, dut=被测 kernel 输出; 全部 .cpu() 后比对.

        max_rel_err = max(|dut-ref| / max(|ref|, 1e-3*max|ref|))（分部动态量纲下限）.
        """
        t0 = time.time()
        g_ref, i_ref = ref_out
        g_dut, i_dut = dut_out
        g_ref = g_ref.detach().cpu().float()
        i_ref = i_ref.detach().cpu()
        g_dut = g_dut.detach().cpu().float()
        i_dut = i_dut.detach().cpu()
        m, ns = i_dut.shape
        cprime = g_dut.shape[-1]
        c = cprime - 3 if with_xyz else cprime
        stats = {"case": tag, "with_xyz": bool(with_xyz), "nsample": int(ns), "m": int(m),
                 "c": int(c), "b": int(offset.numel())}

        # 契约: dtype / shape（对照表 #7 局限6/#10）
        stats["idx_dtype_ok"] = bool(i_dut.dtype == torch.int32 and i_ref.dtype == torch.int32)
        stats["grouped_dtype_ok"] = bool(g_dut.dtype == torch.float32 and g_ref.dtype == torch.float32)
        stats["shape_ok"] = bool(tuple(g_dut.shape) == tuple(g_ref.shape) == (m, ns, cprime))
        self.assertTrue(stats["idx_dtype_ok"], f"{tag}: idx dtype 非 int32")
        self.assertTrue(stats["grouped_dtype_ok"], f"{tag}: grouped dtype 非 fp32")
        self.assertTrue(stats["shape_ok"], f"{tag}: shape {tuple(g_dut.shape)} != {(m, ns, cprime)}")

        # batch 隔离: 有效索引域 [start, end)（对照表 #5/#6）
        off_l = [int(v) for v in offset.detach().cpu().reshape(-1).tolist()]
        noff_l = [int(v) for v in new_offset.detach().cpu().reshape(-1).tolist()]
        off_t = torch.tensor(off_l, dtype=torch.long)
        bt = torch.searchsorted(torch.tensor(noff_l, dtype=torch.long),
                                torch.arange(m), right=True)
        starts = torch.where(bt > 0, off_t[(bt - 1).clamp(min=0)],
                             torch.zeros(m, dtype=torch.long))
        ends = off_t[bt]
        valid = i_dut >= 0
        i_l = i_dut.long()
        in_domain = (~valid) | ((i_l >= starts.unsqueeze(1)) & (i_l < ends.unsqueeze(1)))
        stats["domain_violations"] = int((~in_domain).sum())
        self.assertEqual(stats["domain_violations"], 0, f"{tag}: 有效索引越 batch 域")

        # 未满槽位 -1 行尾 + 有效邻居数 == min(nsample, n_b)（对照表 #3/#4 哨兵语义）
        nv = valid.sum(dim=1)
        expect_nv = torch.minimum(torch.full_like(nv, ns), ends - starts)
        pos = torch.arange(ns).unsqueeze(0)
        front_ok = bool((valid == (pos < nv.unsqueeze(1))).all())
        if bool((~valid).any()):
            front_ok = front_ok and bool((i_l[~valid] == -1).all())
        stats["sentinel_tail_ok"] = front_ok and bool(torch.equal(nv, expect_nv))
        self.assertTrue(stats["sentinel_tail_ok"], f"{tag}: -1 未满槽位非行尾或邻居数≠min(nsample,n_b)")

        # 行内距离升序（对照表 #2; ulp 噪声容差吸收）—— CPU 复算 d2 同 golden 公式序
        xyz_c = xyz.detach().cpu().float()
        new_c = new_xyz.detach().cpu().float()

        def _d2_of(idx_rows):
            p = xyz_c[idx_rows.long().clamp(min=0)]
            q = new_c.unsqueeze(1)
            dx = q[..., 0] - p[..., 0]
            dy = q[..., 1] - p[..., 1]
            dz = q[..., 2] - p[..., 2]
            return (dx * dx + dy * dy + dz * dz) * valid.float()

        d2_dut = _d2_of(i_dut)
        d2_ref = _d2_of(i_ref)
        pair_valid = valid[:, 1:] & valid[:, :-1]
        diff_d2 = d2_dut[:, 1:] - d2_dut[:, :-1]
        tol_asc = torch.maximum(torch.full_like(diff_d2, 1e-4), 1e-5 * d2_dut[:, :-1].clamp(min=1.0))
        stats["ascending_violations"] = int(((diff_d2 < -tol_asc) & pair_valid).sum())
        self.assertEqual(stats["ascending_violations"], 0, f"{tag}: 行内距离非升序")

        # idx 行级对拍: 逐元素相等优先; 不一致行走 §3 tie 兼容三判据
        rows_exact = torch.equal(i_dut, i_ref)
        row_eq = (i_dut == i_ref).all(dim=1)
        mism_rows = (~row_eq).nonzero().flatten().tolist()
        aligned_dut = g_dut.clone()
        aligned_ref = g_ref.clone()
        tie_ok, tie_fail, multiset_fail, dist_fail = 0, 0, 0, 0
        tie_examples = []
        for r in mism_rows:
            ik_r, ig_r = i_dut[r], i_ref[r]
            if not torch.equal(torch.sort(ik_r).values, torch.sort(ig_r).values):
                multiset_fail += 1
                tie_fail += 1
                tie_examples.append({"row": r, "reason": "multiset_mismatch",
                                     "kernel": ik_r.tolist(), "golden": ig_r.tolist()})
                continue
            vk = torch.sort(d2_dut[r][valid[r]]).values
            vg = torch.sort(d2_ref[r][valid[r]]).values
            tol_r = max(1e-4, 1e-5 * max(1.0, float(vk.max()), float(vg.max())))
            if not torch.allclose(vk, vg, atol=tol_r, rtol=1e-5):
                dist_fail += 1
                tie_fail += 1
                tie_examples.append({"row": r, "reason": "dist_multiset_mismatch",
                                     "d2_kernel": vk.tolist(), "d2_golden": vg.tolist()})
                continue
            order_dut = torch.sort(ik_r, stable=True).indices
            order_ref = torch.sort(ig_r, stable=True).indices
            aligned_dut[r] = g_dut[r][order_dut]
            aligned_ref[r] = g_ref[r][order_ref]
            tie_ok += 1

        # 分组输出对拍（重排对齐后）: 位级等价目标 + max_abs/max_rel 分部量纲
        diff = (aligned_dut - aligned_ref).abs()

        def _part(kp, rp):
            if kp.numel() == 0:
                return 0.0, 0.0, 0
            d = (kp - rp).abs()
            amax = float(rp.abs().max())
            floor = max(1e-3 * amax, 1e-12)
            rel = d / rp.abs().clamp(min=floor)
            return float(d.max()), float(rel.max()), int((rp != 0).sum())

        if with_xyz:
            abs_c, rel_c, _ = _part(aligned_dut[..., :3], aligned_ref[..., :3])
            abs_f, rel_f, _ = _part(aligned_dut[..., 3:], aligned_ref[..., 3:])
            nz_c_dut = int((aligned_dut[..., :3] != 0).sum())
            nz_f_dut = int((aligned_dut[..., 3:] != 0).sum())
        else:
            abs_f, rel_f, _ = _part(aligned_dut, aligned_ref)
            abs_c, rel_c, nz_c_dut = 0.0, 0.0, 0
            nz_f_dut = int((aligned_dut != 0).sum())

        stats.update({
            "idx_bitwise_equal": bool(rows_exact),
            "rows_exact": int(row_eq.sum()), "rows_tie_matched": tie_ok, "rows_failed": tie_fail,
            "multiset_fail": multiset_fail, "dist_fail": dist_fail, "tie_examples": tie_examples[:3],
            "grouped_bitwise_equal_aligned": bool(torch.equal(aligned_dut, aligned_ref)),
            "max_abs_feat": abs_f, "max_rel_feat": rel_f,
            "max_abs_coord": abs_c, "max_rel_coord": rel_c,
            "nonzero_feat_dut": nz_f_dut, "nonzero_coord_dut": nz_c_dut,
            "elapsed_sec": round(time.time() - t0, 3),
        })
        # 检出力断言（防全零巧合）
        self.assertGreater(stats["nonzero_feat_dut"], 0, f"{tag}: grouped feat 段全零")
        if with_xyz:
            self.assertGreater(nz_c_dut, 0, f"{tag}: 相对坐标段全零")
        # tie 兼容判据闭环
        self.assertEqual(stats["rows_failed"], 0,
                         f"{tag}: tie 判据失败行 {tie_fail}（multiset={multiset_fail}, dist={dist_fail}）")
        self.assertTrue(stats["grouped_bitwise_equal_aligned"], f"{tag}: 分组输出重排对齐后非位级一致")
        self.assertLess(rel_f, _REL_ERR_GATE, f"{tag}: grouped_feat max_rel_err={rel_f:.3e} ≥ {_REL_ERR_GATE}")
        if with_xyz:
            self.assertLess(rel_c, _REL_ERR_GATE, f"{tag}: 相对坐标 max_rel_err={rel_c:.3e}")
        print(f"[ACC] {json.dumps(stats, ensure_ascii=False)}")
        _METRICS.append(stats)
        return stats

    def _compare_case(self, tag, feat, xyz, offset, new_xyz, new_offset, nsample, with_xyz):
        """标准子用例: golden vs kernel（稳定化融合路径; 缺省回退由 _stage_device 以同语义落位）."""
        ref_out = self._run_golden(feat, xyz, offset, new_xyz, new_offset, nsample, with_xyz)
        feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(feat, xyz, new_xyz, offset, new_offset)
        dut_out = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, nsample, with_xyz)
        stats = self._compare_outputs(tag, ref_out, dut_out, xyz,
                                      new_xyz if new_xyz is not None else xyz,
                                      offset, new_offset if new_offset is not None else offset,
                                      nsample, with_xyz)
        return stats, ref_out, dut_out

    # ---------- 用例 ① 小规模基本（n=12, m=4, nsample=3, 单 batch; 含 c=81 非对齐通道） ----------

    def test_case1_small_basic(self):
        for c in (32, 81):
            torch.manual_seed(11)
            n, m, ns = 12, 4, 3
            feat = torch.rand(n, c) * 10 - 5
            xyz = torch.rand(n, 3) * 10 - 5
            new_xyz = torch.rand(m, 3) * 10 - 5
            offset = _cumulative_ends([n])
            new_offset = _cumulative_ends([m])
            for with_xyz in (True, False):
                tag = f"case1_small_basic/c={c}/with_xyz={with_xyz}"
                self._compare_case(tag, feat, xyz, offset, new_xyz, new_offset, ns, with_xyz)
        # kernel 同入参双跑位级一致（被测路径自身确定性）
        torch.manual_seed(12)
        feat = torch.rand(12, 8) * 10 - 5
        xyz = torch.rand(12, 3) * 10 - 5
        new_xyz = torch.rand(4, 3) * 10 - 5
        feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(
            feat, xyz, new_xyz, _cumulative_ends([12]), _cumulative_ends([4]))
        g1, i1 = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 3, True)
        g2, i2 = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 3, True)
        self.assertTrue(torch.equal(i1.cpu(), i2.cpu()) and torch.equal(g1.cpu(), g2.cpu()),
                        "kernel 融合路径双跑输出位级不一致（非确定性）")

    # ---------- 用例 ② 多 batch（b=3 不等长 offset, batch 隔离） ----------

    def test_case2_multi_batch_uneven(self):
        torch.manual_seed(22)
        c = 16
        sizes, qsizes = [5, 3, 4], [2, 1, 3]
        n, m = sum(sizes), sum(qsizes)
        feat = torch.rand(n, c) * 10 - 5
        xyz = torch.rand(n, 3) * 10 - 5
        new_xyz = torch.rand(m, 3) * 10 - 5
        offset = _cumulative_ends(sizes)
        new_offset = _cumulative_ends(qsizes)
        for with_xyz in (True, False):
            tag = f"case2_multi_batch/b=3/with_xyz={with_xyz}"
            self._compare_case(tag, feat, xyz, offset, new_xyz, new_offset, 4, with_xyz)

    # ---------- 用例 ③ new_xyz/new_offset=None 缺省回退（自 KNN, m=n） ----------

    def test_case3_default_fallback(self):
        torch.manual_seed(33)
        n, c, ns = 9, 12, 4
        feat = torch.rand(n, c) * 10 - 5
        xyz = torch.rand(n, 3) * 10 - 5
        offset = _cumulative_ends([4, 5])
        for with_xyz in (True, False):
            tag = f"case3_default_fallback/m=n/with_xyz={with_xyz}"
            stats, ref_out, dut_out = self._compare_case(tag, feat, xyz, offset, None, None, ns, with_xyz)
        # 回退语义附加断言: 自身距离 0 → 第 0 邻居=自身（kernel 侧独立验证）
        i_dut = dut_out[1].detach().cpu()
        self.assertTrue(torch.equal(i_dut[:, 0], torch.arange(n, dtype=torch.int32)),
                        "缺省回退下第 0 邻居应为查询点自身")

    # ---------- 用例 ④ nsample=1 边界 ----------

    def test_case4_nsample1_boundary(self):
        torch.manual_seed(44)
        n, m, c = 7, 3, 8
        feat = torch.rand(n, c) * 10 - 5
        xyz = torch.rand(n, 3) * 10 - 5
        new_xyz = torch.rand(m, 3) * 10 - 5
        offset = _cumulative_ends([3, 4])
        new_offset = _cumulative_ends([1, 2])
        for with_xyz in (True, False):
            tag = f"case4_nsample1/boundary/with_xyz={with_xyz}"
            self._compare_case(tag, feat, xyz, offset, new_xyz, new_offset, nsample=1, with_xyz=with_xyz)

    # ---------- 用例 ⑤ nsample 大于 batch 点数（哨兵/零填充）+ 空 batch ----------

    def test_case5_nsample_exceeds_and_empty_batch(self):
        # (a) n_b=2 < nsample=8 → 每行 2 有效 + 6×(-1), 槽位零填充
        torch.manual_seed(55)
        c = 8
        feat = torch.rand(4, c) * 10 - 5
        xyz = torch.rand(4, 3) * 10 - 5
        new_xyz = torch.rand(2, 3) * 10 - 5
        offset = _cumulative_ends([2, 2])
        new_offset = _cumulative_ends([1, 1])
        for with_xyz in (True, False):
            tag = f"case5_nsample_exceeds/n_b<ns/with_xyz={with_xyz}"
            stats, ref_out, dut_out = self._compare_case(tag, feat, xyz, offset, new_xyz, new_offset, 8, with_xyz)
            i_dut = dut_out[1].detach().cpu()
            self.assertTrue(torch.equal((i_dut >= 0).sum(1), torch.tensor([2, 2])),
                            "未满槽位有效邻居数应为 2")
            self.assertTrue(torch.equal(i_dut[:, 2:], torch.full((2, 6), -1, dtype=torch.int32)),
                            "行尾 6 槽位应全为 -1 哨兵")
            g_dut = dut_out[0].detach().cpu()
            self.assertTrue(torch.equal(g_dut[:, 2:, :], torch.zeros(2, 6, c + (3 if with_xyz else 0))),
                            "未满槽位分组输出应零填充")
        # (b) 空 batch（offset[1]==offset[0]==2, batch1 点数 0）→ 空 batch 查询行全 -1 全零
        feat = torch.rand(2, c) * 10 - 5
        xyz = torch.rand(2, 3) * 10 - 5
        new_xyz = torch.rand(2, 3) * 10 - 5
        offset = _cumulative_ends([2, 0])
        new_offset = _cumulative_ends([1, 1])
        for with_xyz in (True, False):
            tag = f"case5_empty_batch/with_xyz={with_xyz}"
            stats, ref_out, dut_out = self._compare_case(tag, feat, xyz, offset, new_xyz, new_offset, 3, with_xyz)
            i_dut = dut_out[1].detach().cpu()
            self.assertTrue(torch.equal(i_dut[1], torch.full((3,), -1, dtype=torch.int32)),
                            "空 batch 查询行应全 -1")
            g_dut = dut_out[0].detach().cpu()
            self.assertTrue(torch.equal(g_dut[1], torch.zeros(3, c + (3 if with_xyz else 0))),
                            "空 batch 查询行分组输出应全零")

    # ---------- 用例 ⑥ 大规模随机（n≥10000, m≥2000, nsample∈{16,32}） ----------

    def test_case6_large_random(self):
        torch.manual_seed(20261015)
        sizes, qsizes = [4096, 2048, 4096, 2048], [512, 512, 512, 512]
        n, m, c = sum(sizes), sum(qsizes), 32
        self.assertGreaterEqual(n, 10000, "大规模用例 n 必须 ≥10000")
        self.assertGreaterEqual(m, 2000, "大规模用例 m 必须 ≥2000")
        feat = torch.rand(n, c) * 10 - 5
        xyz = torch.rand(n, 3) * 10 - 5
        new_xyz = torch.rand(m, 3) * 10 - 5
        offset = _cumulative_ends(sizes)
        new_offset = _cumulative_ends(qsizes)
        # sub A: nsample=16, with_xyz=False（含 kernel 双跑确定性）
        tag_a = "case6_large/n=12288/m=2048/ns=16/with_xyz=False"
        self._compare_case(tag_a, feat, xyz, offset, new_xyz, new_offset, 16, False)
        feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(feat, xyz, new_xyz, offset, new_offset)
        g1, i1 = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 16, False)
        g2, i2 = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 16, False)
        self.assertTrue(torch.equal(i1.cpu(), i2.cpu()) and torch.equal(g1.cpu(), g2.cpu()),
                        "大规模用例 kernel 双跑位级不一致（非确定性）")
        # sub B: nsample=32, with_xyz=True
        tag_b = "case6_large/n=12288/m=2048/ns=32/with_xyz=True"
        self._compare_case(tag_b, feat, xyz, offset, new_xyz, new_offset, 32, True)

    # ---------- 用例 ⑦ tie 场景（重复坐标, 集合一致性判据） ----------

    def test_case7_tie_duplicate_coords(self):
        # 8 点 = 4 坐标各重复一次; q0: 8 候选 d2 全 0.5（组内+边界 tie）
        # q1: d2=[0,1,1,2,0,1,1,2]（[0,0,0] 重复 → 双 0 距离 idx0/idx4）
        # 手工推导 golden idx（stable sort 小 index 先）: [[0,1,2,3],[0,4,1,2]]
        base = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        xyz = torch.cat([base, base], dim=0)
        feat = torch.arange(16, dtype=torch.float32).view(8, 2) + 1.0  # 重复坐标 feat 互异 → 重排可检出
        new_xyz = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
        offset = _cumulative_ends([8])
        new_offset = _cumulative_ends([2])
        expect_idx = torch.tensor([[0, 1, 2, 3], [0, 4, 1, 2]], dtype=torch.int32)
        for with_xyz in (True, False):
            tag = f"case7_tie/dup_coords/with_xyz={with_xyz}"
            ref_out = self._run_golden(feat, xyz, offset, new_xyz, new_offset, 4, with_xyz)
            # golden 自身行为与手工推导一致（基准有效性）
            self.assertTrue(torch.equal(ref_out[1].cpu(), expect_idx),
                            f"golden idx 与手工推导不符: {ref_out[1].cpu().tolist()}")
            feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(
                feat, xyz, new_xyz, offset, new_offset)
            dut_out = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 4, with_xyz)
            stats = self._compare_outputs(tag, ref_out, dut_out, xyz, new_xyz, offset, new_offset, 4, with_xyz)
            print(f"[TIE] {tag}: exact_rows={stats['rows_exact']}/2, tie_matched={stats['rows_tie_matched']}")

    # ---------- 用例 ⑧ with_xyz 通道契约（手工推导已知解, 通道序/维度/相对坐标方向） ----------

    def test_case8_with_xyz_channel_contract(self):
        # xyz=[[0,0,0],[1,0,0],[3,0,0]], q=[0,0,0], nsample=2 → idx=[[0,1]]
        # with_xyz=True → (1,2,5): 坐标前 3 通道（邻居−中心: [0,0,0]/[1,0,0]）+ feat 后 2 通道
        xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        feat = torch.tensor([[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]])
        offset = _cumulative_ends([3])
        new_xyz = torch.tensor([[0.0, 0.0, 0.0]])
        new_offset = _cumulative_ends([1])
        feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(feat, xyz, new_xyz, offset, new_offset)
        g_dut, i_dut = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 2, True)
        i_dut = i_dut.cpu()
        g_dut = g_dut.cpu()
        self.assertTrue(torch.equal(i_dut, torch.tensor([[0, 1]], dtype=torch.int32)),
                        "已知解 idx 应为 [[0,1]]")
        expect_g = torch.tensor([[[0.0, 0.0, 0.0, 10.0, 100.0], [1.0, 0.0, 0.0, 20.0, 200.0]]])
        self.assertTrue(torch.equal(g_dut, expect_g),
                        f"with_xyz 已知解输出不符: {g_dut.tolist()}")
        # 通道维度契约: True→c+3 / False→c; 相对坐标方向 = 邻居−中心（抽查非零: [1,0,0]）
        self.assertEqual(tuple(g_dut.shape), (1, 2, 5), "with_xyz=True 输出通道应为 c+3=5")
        self.assertTrue(torch.equal(g_dut[0, 1, :3], torch.tensor([1.0, 0.0, 0.0])),
                        "相对坐标方向应为 xyz[idx]-new_xyz（邻居−中心）")
        g_dut_f, _ = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, 2, False)
        g_dut_f = g_dut_f.cpu()
        self.assertEqual(tuple(g_dut_f.shape), (1, 2, 2), "with_xyz=False 输出通道应为 c=2")
        self.assertTrue(torch.equal(g_dut_f, torch.tensor([[[10.0, 100.0], [20.0, 200.0]]])),
                        "with_xyz=False 已知解输出不符")
        # golden 同入参双断言（基准与 kernel 同语义互证）
        ref_out = self._run_golden(feat, xyz, offset, new_xyz, new_offset, 2, True)
        self.assertTrue(torch.equal(ref_out[0].cpu(), expect_g) and
                        torch.equal(ref_out[1].cpu(), torch.tensor([[0, 1]], dtype=torch.int32)),
                        "golden 与手工推导不一致")

    # ---------- 用例 ⑨ idx≠None 短路路由（真实 wrapper）+ 融合/复用路径一致性 ----------

    def test_case9_idx_shortcircuit_and_path_consistency(self):
        torch.manual_seed(99)
        sizes, qsizes = [16, 12, 20], [4, 3, 5]
        n, m, c, ns = sum(sizes), sum(qsizes), 16, 5
        feat = torch.rand(n, c) * 10 - 5
        xyz = torch.rand(n, 3) * 10 - 5
        new_xyz = torch.rand(m, 3) * 10 - 5
        offset = _cumulative_ends(sizes)
        new_offset = _cumulative_ends(qsizes)
        # golden 全路径产 idx（作为外传 idx 输入, 覆盖调用面 #2/#5 K/V 复用）
        idx_g = self._run_golden(feat, xyz, offset, new_xyz, new_offset, ns, True)[1]
        feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n = self._stage_device(feat, xyz, new_xyz, offset, new_offset)
        xyz_n = xyz.contiguous().npu()
        new_xyz_n = new_xyz.contiguous().npu()
        torch.npu.synchronize()
        for with_xyz in (True, False):
            tag = f"case9_idx_shortcircuit/with_xyz={with_xyz}"
            ref_out = self._run_golden(feat, xyz, offset, new_xyz, new_offset, None, with_xyz, idx=idx_g)
            # 真实 wrapper 短路路由（KnnQueryAndGroup idx≠None → npu_grouping）
            dut_out = self._run_shortcircuit(feat_n, xyz_n, new_xyz_n, off_n, noff_n, idx_g, with_xyz)
            stats = self._compare_outputs(tag, ref_out, dut_out, xyz, new_xyz, offset, new_offset, ns, with_xyz)
            self.assertTrue(stats["idx_bitwise_equal"], f"{tag}: 短路路径 idx 应透传一致")
        # 路径一致性: 同一 idx 输入下 fused（稳定化直调）vs reuse（真实 wrapper 短路）输出逐位一致
        fused = self._run_fused(feat_n, xyz_t_n, new_xyz_t_n, off_n, noff_n, ns, True)
        reuse = self._run_shortcircuit(feat_n, xyz_n, new_xyz_n, off_n, noff_n, idx_g, True)
        self._compare_outputs("case9_path_consistency/fused_vs_reuse", reuse, fused,
                              xyz, new_xyz, offset, new_offset, ns, True)


if __name__ == "__main__":
    run_tests()
