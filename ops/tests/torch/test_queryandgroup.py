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

"""queryandgroup NPU 组合层精度测试（E1-E10 用例矩阵 + grad 对拍, 边界矩阵口径;
golden 参考实现已并入本文件）。

════ 测试契约 ════:
  - 参考实现 = 下方 golden 参考实现区段（已并入本文件;
    ⛔ golden 本体为对拍唯一锚点, 禁被测路径反推期望值）。golden 契约:
      queryandgroup_golden(nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                           use_xyz=True, return_indx=False)
      CPU float32 确定性执行; knn 三语义显式复刻（禁 torch.cdist/topk
      原生行为）: ① 距离升序 ② tie 严格小于保最小索引 ③ 未满位 padding=批首全局索引 start
      （dist2=1e10, D4）; 输出布局真值 (m, nsample, 3+c | c)（D3, cat 沿 -1）;
      Python 原生 autograd 可反传（D2: golden = 组合原生 autograd 自动产生 grad 参考）。
    原 golden 文件的 md5 动态上报随合并废止; golden 自校验以 test_golden_self_validation 常驻。
  - 布局真值 (m, nsample, 3+c)（D3 裁决, 禁沿源 docstring 误写 (m, c+3, nsample)）。
  - 前向 gather/relpos/cat 为精确搬运与确定型算术 → rtol=1e-6/atol=1e-7 紧容差;
    idx 逐位对拍（int 恒等, 禁以"顺序差异"放宽）。
  - grad 对拍: allclose + 多次运行峰值误差记录（原子累加非确定;
    实测峰值 ≤5.9e-5 前例, 取 rtol=1e-4/atol=1e-4 + 3 轮峰值打印）。
  - E7（空批, start 可能 = n）声明口径: 不做数值对拍（§f Q2）, 断言不崩溃 + 越界槽行全零
    （forward grouping 防御置零）+ 合法槽非零; E9 nsample=128 冒烟不崩溃（不做数值对拍, §f Q3）。
  - v1 回归: 既有 tests/torch/test_knn_query.py（pad_start=false 路径）保持不动,
    本文件不重复 v1 knn 单算子用例（design §e#10）。

════ golden 参考实现说明 ════（精度对拍与优化回归唯一锚点）:
  算子: queryandgroup（Python 级五步组合; idx=None 依赖 knn_query,
  距离比较采用平方距离（无 sqrt 漂移））。

  公式（布局真值 D3 = (m, nsample, 3+c); 源 docstring "(m, c+3, nsample)" 为陈旧错写）:
    new_xyz=None → new_xyz = xyz（E3 别名）
    idx=None     → idx, _ = knn_query(nsample, xyz, new_xyz, offset, new_offset)
    grouped_xyz  = xyz[idx.view(-1).long(), :].view(m, nsample, 3)
    grouped_xyz -= new_xyz.unsqueeze(1)     # relpos = 邻居 − 中心
    grouped_feat = feat[idx.view(-1).long(), :].view(m, nsample, c)
    use_xyz=True  → cat((grouped_xyz, grouped_feat), dim=-1) → (m, nsample, 3+c)
    use_xyz=False → grouped_feat                             → (m, nsample, c)
    return_indx=True → (out, idx)

  KNN 三语义显式复刻（⛔ torch.cdist/topk 原生行为不满足, 须自实现）:
    1. 距离升序: d2 = ((dx*dx + dy*dy) + dz*dz), float32 全程（平方距离比较, 无 sqrt 漂移）;
       输出槽按 d2 升序（heap_sort 复刻）。
    2. tie→最小索引: 堆插入判定严格小于（d2 < 堆根才入堆）→ 等距点先到先留
       （索引升序遍历 ⇒ 保留最小索引）。
    3. 批首索引 padding: 批内点数 < nsample 时未满槽 = (idx=批首全局索引 start, dist2=1e10),
       非 -1; padding 槽 d2 最大经升序排尾 ⇒ "padding 槽=后缀"为解析不变式。
    ⚠️ 等距输出顺序与等距点驱逐归属 = 非稳定堆逐位复刻: 3000 组随机 tie 实验中
       216 组堆序 ≠ 稳定排序 (d2,idx) 序（例: 全 tie 三点 k=3 输出 [s1,s2,s0]）;
       200 组压力实验再证等距点被严格更小点驱逐时, 牺牲者是堆根处的等距点而非最大
       索引者（例: d=[5,5,3], k=2 → 堆保 {p1,p2}, 字典序选择保 {p0,p2}）→ golden 采用
       精确堆模拟（严格<插入 + 同款 reheap/heap_sort 交换序列）, 禁稳定排序/字典序
       选择替代。可证明不变式 = 距离值多重集为 k 最小值集合 + 槽位值-索引自洽
       （I2: dist2[slot] == d2[idx[slot]]）; 等距索引归属由堆序列唯一确定。

  载体声明:
    纯 torch CPU 确定性执行（⛔ 参考路径禁 NPU; golden 区段禁止 import
    torch_npu; 输入任意设备自动迁移 CPU, 返回 CPU 张量）。距离矩阵 = torch float32
    逐元素向量化（无跨元素归约, 多线程安全确定）; 堆选择 = 标量精确复刻（固定遍历序
    [start,end), 纯标量比较, 零并行歧义）→ 确定性成立。1e10 在 float32 精确可表示
    （1e10 = 2^10 × 9765625, 9765625 < 2^24）, 哨兵比较无漂移。
    越界 idx 防御（E7 声明口径）: j<0 或 j≥n 的行置零（NPU grouping 无效 idx 守卫同款
    安全超集; 源该域为 UB）——合法定义域内逐位等于源语义。
    梯度: 组合层原生 autograd（与源同构, 无自定义 backward）, 对 xyz/new_xyz/feat 求导
    自动可用（grad 对拍参考; E3 别名链两路之和由 autograd 自动合并）。
    E3 micro-divergence 披露: 参考实现 assert 含 new_xyz.is_contiguous() → new_xyz=None
    时 AttributeError（该处为死代码; 主调用方恒传 n_xyz）;
    golden 按意图语义实现（assert 仅 xyz/feat + 别名退化）。
    knnquery_golden 返回平方距离 dist2（kernel 级真值）; Python 包装层额外
    sqrt, 组合层恒丢弃 → 对 queryandgroup 语义无影响。

  置信度: 高——组合链逐行锚定参考语义; KNN 三语义逐行锚定;
    堆序非稳定性由 3000 组实验判定; 4 组解析已知解 + 7 核心用例（边界矩阵 1:1）
    + 5 扩展检查自校验实跑通过。

  自校验入口（原 python golden_queryandgroup.py, exit code 0 = 通过）:
    python3 test_queryandgroup.py TestQueryAndGroupAccuracy.test_golden_self_validation

基类说明: 离线缺 expecttest（同 test_grouping.py 结论）, stdlib unittest.TestCase;
pytest 8.3.2 原生收集, 零 expecttest 专有 API。

运行（中立 cwd + PYTHONPATH 仅含仓根, NPU 实跑收尾）:
  cd <中立临时目录>
  export ASCEND_CUSTOM_OPP_PATH=<仓根>/ad_driving/packages/vendors/customize
  PYTHONPATH=<仓根> python3 -m pytest \
      tests/torch/test_queryandgroup.py -v -s
"""
import os
import sys
import unittest

import torch
# ★SM53OrLater 惰性求值陷阱防御（test_knn_query_and_group.py:66 同款纪律）:
# torch_npu.testing 须先于 ad_driving 导入——ad_driving 初始化 NPU 补丁后,
# opinfo/common_cuda 的 get_device_capability() 返回 None → None >= (5,3) TypeError
# （多文件 pytest 收集序敏感, 单文件不受影响）
try:
    from torch_npu.testing.testcase import TestCase, run_tests  # noqa: E402,F401
except Exception:  # pragma: no cover - 纯 CPU 环境降级
    TestCase = unittest.TestCase
    run_tests = None

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ad_driving  # noqa: E402,F401  # PYTHONPATH=<仓根>（中立 cwd）, 包初始化 _set_env
from ad_driving.ops import queryandgroup as queryandgroup_op  # noqa: E402  # 组合入口（kernel 链路）

RTOL = 1e-6
ATOL = 1e-7
GRAD_RTOL = 1e-4
GRAD_ATOL = 1e-4
GRAD_RUNS = 3  # 原子累加非确定, 多次运行峰值误差记录

# ══════════════════════════════════════════════════════════════════════════
# golden 参考实现区段: 已并入本文件,
# 本体不动, 仅供对拍/自校验（禁被测路径反推期望值）; 区段禁 import torch_npu。
# ══════════════════════════════════════════════════════════════════════════

# 哨兵距离（float32 精确可表示, 见模块 docstring）
_PADDING_DIST2 = 1e10


def _heap_reheap(dist, idx_l, k):
    """reheap 逐位复刻（大根堆下沉; 等值交换）。

    复刻要点: 取大子用严格 >; 父 > 子才停（等值继续交换）——
    两处严格/非严格差异均影响等距元素的最终排列, 不可用 Python 惯用法替换。
    """
    root = 0
    child = root * 2 + 1
    while child < k:
        if child + 1 < k and dist[child + 1] > dist[child]:
            child += 1
        if dist[root] > dist[child]:
            return
        dist[root], dist[child] = dist[child], dist[root]
        idx_l[root], idx_l[child] = idx_l[child], idx_l[root]
        root = child
        child = root * 2 + 1


def _heap_sort(dist, idx_l, k):
    """heap_sort 逐位复刻（升序, 非稳定）。"""
    for i in range(k - 1, 0, -1):
        dist[0], dist[i] = dist[i], dist[0]
        idx_l[0], idx_l[i] = idx_l[i], idx_l[0]
        _heap_reheap(dist, idx_l, i)


def _knn_heap_select(d2_row, start, nsample):
    """单中心行堆选择逐位复刻。

    d2_row: 批内点平方距离序列（float32 精确值; 第 gi 个点全局索引 = start + gi）
    返回: (idx_list, dist2_list), 长度 nsample
      - 初始化 dist=1e10 / idx=start（padding=批首全局索引）
      - 遍历 i ∈ [start, end): d2 < dist[0]（严格小于）才替换堆根并下沉
      - heap_sort 升序 → padding 槽（1e10 最大）排尾
    """
    dist = [_PADDING_DIST2] * nsample
    idx_l = [start] * nsample
    for gi, d2 in enumerate(d2_row):
        if d2 < dist[0]:
            dist[0] = d2
            idx_l[0] = start + gi
            _heap_reheap(dist, idx_l, nsample)
    _heap_sort(dist, idx_l, nsample)
    return idx_l, dist


def knnquery_golden(nsample, xyz, new_xyz, offset, new_offset):
    """KNN golden 参考实现（kNN 语义逐位复刻; CPU 确定性）。

    Args:
        nsample: int, 每邻域采样点数 k（≥1; 无上限——源 kernel 栈数组 100 为 UB 域,
                 golden 语义自然延伸, E9 声明不对拍）。
        xyz: (n, 3) 全 batch 点坐标（float32; 其他浮点 dtype 强制转 float32）。
        new_xyz: (m, 3) 中心点坐标; None → xyz。
        offset: (b,) 每 batch 点结束累积索引（int; bt==0 批搜索域=[0, offset[0])）。
        new_offset: (b,) 每 batch 中心点结束累积索引（int）。

    Returns:
        (idx, dist2):
          idx: (m, nsample) int32 CPU 张量, 全局点索引; 未满槽 = 批首索引 start;
          dist2: (m, nsample) float32 CPU 张量, 平方距离（kernel 级真值; 未满槽=1e10;
                 源 Python 包装 knnquery 的 sqrt 版 = torch.sqrt(dist2), 本函数不重复）。
    """
    # ⛔ 任意设备输入统一迁移 CPU, 计算确定性
    xyz_c = xyz.detach().to(device="cpu")
    new_xyz_c = new_xyz.detach().to(device="cpu") if new_xyz is not None else None
    offset_c = offset.detach().to(device="cpu")
    new_offset_c = new_offset.detach().to(device="cpu")

    nsample = int(nsample)
    if nsample < 1:
        raise ValueError(f"nsample 须 >= 1, 实际 {nsample}")
    if xyz_c.dim() != 2 or tuple(xyz_c.shape)[1] != 3:
        raise ValueError(f"xyz 须为 (n, 3), 实际 shape={tuple(xyz_c.shape)}")
    if new_xyz_c is None:
        new_xyz_c = xyz_c
    if not xyz_c.is_contiguous() or not new_xyz_c.is_contiguous():
        raise ValueError("xyz/new_xyz 须连续")
    if offset_c.dim() != 1 or new_offset_c.dim() != 1:
        raise ValueError("offset/new_offset 须为 (b,) 一维张量")
    if tuple(offset_c.shape) != tuple(new_offset_c.shape):
        raise ValueError(
            f"offset/new_offset 长度须一致, 实际 {tuple(offset_c.shape)} vs {tuple(new_offset_c.shape)}"
        )
    n = xyz_c.shape[0]
    m = new_xyz_c.shape[0]
    if m < 1:
        raise ValueError("m == 0 为域排除")
    offs = [int(v) for v in offset_c.tolist()]
    new_offs = [int(v) for v in new_offset_c.tolist()]
    if offs[-1] > n or new_offs[-1] != m:
        raise ValueError(f"offset 累积越界: offs[-1]={offs[-1]} (n={n}), new_offs[-1]={new_offs[-1]} (m={m})")
    prev_o = 0
    prev_no = 0
    for bt in range(len(offs)):
        if offs[bt] < prev_o or new_offs[bt] < prev_no:
            raise ValueError("offset/new_offset 须非递减")
        prev_o, prev_no = offs[bt], new_offs[bt]

    # KNN 距离强制 float32 全程（平方距离比较, 无 sqrt 漂移）
    xyz_f = xyz_c.to(torch.float32)
    new_xyz_f = new_xyz_c.to(torch.float32)

    idx_out = torch.empty((m, nsample), dtype=torch.int32)
    dist2_out = torch.empty((m, nsample), dtype=torch.float32)
    prev_c = 0
    prev_p = 0
    for bt in range(len(offs)):
        c0, c1 = prev_c, new_offs[bt]  # 中心行域 [prev_c, c1)
        p0, p1 = prev_p, offs[bt]      # 搜索域 [start, end) = [p0, p1)
                                       # （bt==0 → start=0, 否则 start=offset[bt-1]）
        prev_c, prev_p = c1, p1
        if c1 <= c0:
            continue
        # 批内距离矩阵: float32 逐元素, 累加顺序 ((dx²+dy²)+dz²) 与源逐位一致
        pts = xyz_f[p0:p1]
        ctrs = new_xyz_f[c0:c1]
        diff = ctrs.unsqueeze(1) - pts.unsqueeze(0)  # 中心 − 点（源 (new_x - x) 方向）
        d2 = (diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]) + diff[..., 2] * diff[..., 2]
        d2_rows = d2.tolist()  # float32 → double 精确无损; 堆比较 = 精确 float32 比较
        for r in range(c1 - c0):
            idx_l, dist_l = _knn_heap_select(d2_rows[r], p0, nsample)
            idx_out[c0 + r] = torch.tensor(idx_l, dtype=torch.int32)
            dist2_out[c0 + r] = torch.tensor(dist_l, dtype=torch.float32)
    return idx_out, dist2_out


def queryandgroup_golden(
    nsample,
    xyz,
    new_xyz,
    feat,
    idx,
    offset,
    new_offset,
    use_xyz=True,
    return_indx=False,
):
    """queryandgroup golden 参考实现（复合语义零漂移复刻; CPU 确定性）。

    Args:
        nsample: int, 每邻域采样点数 k。
        xyz: (n, 3) 全 batch 点坐标（float32）。
        new_xyz: (m, 3) 中心点坐标; None → xyz（E3 别名; 见 docstring
                 micro-divergence 披露）。
        feat: (n, c) 全 batch 点特征（dtype 跟随输入）。
        idx: (m, nsample) 邻域索引; None → 内部 knnquery_golden。
        offset: (b,) 每 batch 点结束累积索引。
        new_offset: (b,) 每 batch 中心点结束累积索引。
        use_xyz: bool, 输出是否拼接相对坐标段（True → (m, nsample, 3+c) 坐标前特征后;
                 False → (m, nsample, c)）。
        return_indx: bool, True → 额外返回 idx (m, nsample) int32。

    Returns:
        CPU 张量 out（use_xyz=True: (m, nsample, 3+c) / False: (m, nsample, c)）,
        return_indx=True 时返回 (out, idx) 二元组。
    """
    # ⛔ 任意设备输入统一迁移 CPU, 计算确定性
    # （不 detach: 组合层原生 autograd 须穿透本函数产生 grad 参考）
    xyz_c = xyz.to(device="cpu")
    feat_c = feat.to(device="cpu")
    new_xyz_c = new_xyz.to(device="cpu") if new_xyz is not None else None
    idx_c = idx.detach().to(device="cpu") if idx is not None else None
    offset_c = offset.detach().to(device="cpu")
    new_offset_c = new_offset.detach().to(device="cpu")

    # assert xyz/feat 连续（意图口径; 参考实现对 new_xyz=None 的
    # AttributeError 为 latent bug/死路径, 见 docstring 披露）
    if not xyz_c.is_contiguous() or not feat_c.is_contiguous():
        raise ValueError("xyz/feat 须连续")
    if new_xyz_c is not None and not new_xyz_c.is_contiguous():
        raise ValueError("new_xyz 须连续")
    nsample = int(nsample)
    if nsample < 1:
        raise ValueError(f"nsample 须 >= 1, 实际 {nsample}")

    if new_xyz_c is None:
        new_xyz_c = xyz_c  # E3 别名退化, m = n
    if idx_c is None:
        idx_c, _ = knnquery_golden(nsample, xyz_c, new_xyz_c, offset_c, new_offset_c)

    n = xyz_c.shape[0]
    m = new_xyz_c.shape[0]
    c = feat_c.shape[1]
    if xyz_c.dim() != 2 or tuple(xyz_c.shape)[1] != 3:
        raise ValueError(f"xyz 须为 (n, 3), 实际 shape={tuple(xyz_c.shape)}")
    if feat_c.dim() != 2:
        raise ValueError(f"feat 须为 (n, c), 实际 shape={tuple(feat_c.shape)}")
    if new_xyz_c.dim() != 2 or tuple(new_xyz_c.shape)[1] != 3:
        raise ValueError(f"new_xyz 须为 (m, 3), 实际 shape={tuple(new_xyz_c.shape)}")
    if idx_c.dim() != 2 or tuple(idx_c.shape) != (m, nsample):
        raise ValueError(f"idx 须为 (m, nsample)=({m}, {nsample}), 实际 shape={tuple(idx_c.shape)}")
    if idx_c.dtype.is_floating_point or idx_c.dtype == torch.bool:
        raise TypeError(f"idx 须为整型张量, 实际 dtype={idx_c.dtype}")

    # 越界 idx 防御（E7 声明口径: j≥n 置零 = NPU grouping 守卫同款安全超集; 源该域 UB;
    # 合法定义域 [0, n) 内 safe_idx == idx, 逐位等于源语义）
    idx_long = idx_c.to(torch.long)
    valid = (idx_long >= 0) & (idx_long < n)
    safe_idx = torch.where(valid, idx_long, torch.zeros_like(idx_long))

    grouped_xyz = xyz_c[safe_idx.reshape(-1), :].reshape(m, nsample, 3)
    grouped_xyz -= new_xyz_c.unsqueeze(1)  # relpos = 邻居 − 中心（禁反向）
    grouped_feat = feat_c[safe_idx.reshape(-1), :].reshape(m, nsample, c)
    if not bool(valid.all()):
        mask = valid.unsqueeze(-1).to(grouped_feat.dtype)
        grouped_xyz = grouped_xyz * mask
        grouped_feat = grouped_feat * mask

    if use_xyz:
        out = torch.cat((grouped_xyz, grouped_feat), dim=-1)  # 布局真值 (m,nsample,3+c)
    else:
        out = grouped_feat  # (m, nsample, c)
    if return_indx:
        return out, idx_c.to(torch.int32)  # idx int32
    return out


def _composite_reference(
    nsample,
    xyz,
    new_xyz,
    feat,
    idx,
    offset,
    new_offset,
    use_xyz=True,
    return_indx=False,
):
    """参考语义逐行复刻交叉载体（仅合法定义域 idx∈[0,n) 使用）。

    与 queryandgroup_golden 的差异 = 保留源原始形态（无防御 mask; idx 越界时 torch
    索引硬错误, 与源行为一致）, 用于 X3 交叉核对: 合法定义域内两载体必须逐位相等。
    knnquery 依赖以 knnquery_golden 等价替代（语义已逐位复刻）。
    """
    assert xyz.is_contiguous() and feat.is_contiguous()  # new_xyz 判空前置, 披露项
    if new_xyz is None:
        new_xyz = xyz
    if idx is None:
        idx, _ = knnquery_golden(nsample, xyz, new_xyz, offset, new_offset)
    n, m, c = xyz.shape[0], new_xyz.shape[0], feat.shape[1]
    grouped_xyz = xyz[idx.view(-1).long(), :].view(m, nsample, 3)
    grouped_xyz -= new_xyz.unsqueeze(1)
    grouped_feat = feat[idx.view(-1).long(), :].view(m, nsample, c)
    if use_xyz:
        if return_indx:
            return torch.cat((grouped_xyz, grouped_feat), -1), idx
        return torch.cat((grouped_xyz, grouped_feat), -1)
    if return_indx:
        return grouped_feat, idx
    return grouped_feat


def _gen_structured(seed, n_per_batch, m_per_batch, nsample, c, scale=2.0):
    """结构约束类输入生成（固定种子; offset/new_offset 累积一致性硬保证）。

    Returns:
        (xyz, new_xyz, feat, offset, new_offset) — 全部 CPU float32/int32 连续张量。
    """
    torch.manual_seed(seed)
    n = sum(n_per_batch)
    m = sum(m_per_batch)
    xyz = (torch.randn(n, 3) * scale).contiguous()
    new_xyz = (torch.randn(m, 3) * scale).contiguous()
    feat = torch.randn(n, c).contiguous()
    offset = torch.cumsum(torch.tensor(n_per_batch, dtype=torch.int64), 0).to(torch.int32)
    new_offset = torch.cumsum(torch.tensor(m_per_batch, dtype=torch.int64), 0).to(torch.int32)
    return xyz, new_xyz, feat, offset, new_offset


def _make_inputs(device="cpu"):
    """构造 P0 典型输入（强制导出; 结构约束类——offset/new_offset/idx 域一致性）。

    golden 计算本体强制 CPU, device 参数仅声明输入构造域契约
    （供 profile 工厂格式兼容）; 典型 shape 按 CPU 参考预算降配（堆模拟 O(m·n)）,
    NPU 侧性能 shape 由性能测试自行定义, 与本工厂无耦合。

    Returns:
        [(case_name, args_list, kwargs_dict), ...]
        args_list 按签名序: [nsample, xyz, new_xyz, feat, idx, offset, new_offset]
    """
    torch.manual_seed(20261012)
    cases = []

    # P0 case 1: 多批不齐 + idx=None（knn 路径, 主调用方形态降配版）+ use_xyz=True
    nsample, c = 8, 5
    xyz, new_xyz, feat, offset, new_offset = _gen_structured(20261012, [20, 28, 12], [8, 12, 4], nsample, c)
    cases.append(
        ("p0_multibatch_knn", [nsample, xyz, new_xyz, feat, None, offset, new_offset],
         {"use_xyz": True, "return_indx": False})
    )

    # P0 case 2: 自分组 new_xyz=None（E3 别名, m == n）+ return_indx=True
    nsample2, c2 = 6, 3
    xyz2, _, feat2, offset2, new_offset2 = _gen_structured(20261013, [9, 9], [9, 9], nsample2, c2)
    cases.append(
        ("p0_self_grouping_alias", [nsample2, xyz2, None, feat2, None, offset2, new_offset2],
         {"use_xyz": True, "return_indx": True})
    )
    return cases


def _knn_invariants(idx_t, dist2_t, xyz, new_xyz, offset, new_offset, nsample):
    """独立重算 KNN 不变式（不调用 golden 内部函数; 返回 (ok, msg)）。

    不变式（全部解析可证）:
      I1 槽位域: 每 slot idx ∈ [start, end]（批内; padding=start ⊆ 闭域）
      I2 值-索引自洽: 真槽 dist2 < 1e10 → idx ∈ [start, end), 且 dist2 == 独立重算
         d2 矩阵在 idx 处取值（位精确）
      I3 距离值多重集: 真槽 dist2 多重集 == 批内 d2 最小 min(k, n_b) 个值的多重集
         （堆算法恒保 k 最小值——驱逐堆根对等距值任意归属均保多重集正确;
         等距点的索引归属由堆交换序列唯一决定, 非字典序可表达, 不设集合级断言）
      I4 升序: 真槽 dist2 序列非递减
      I5 padding 后缀: dist2 == 1e10 的槽恒为后缀, idx == start
    无 tie 附加断言 I3+: 行内 d2 无重复值时, 真槽 idx 集合 == 字典序 (d2, 索引)
    最小 k 集合（无 tie 时堆选择 ≡ 字典序选择）。
    """
    if idx_t.dtype != torch.int32 or dist2_t.dtype != torch.float32:
        return False, f"I0 dtype: idx={idx_t.dtype} dist2={dist2_t.dtype}"
    m, k = idx_t.shape
    if k != nsample:
        return False, f"I0 nsample mismatch {k} != {nsample}"
    xyz_f = xyz.detach().cpu().to(torch.float32)
    new_xyz_f = new_xyz.detach().cpu().to(torch.float32) if new_xyz is not None else xyz_f
    offs = [int(v) for v in offset.detach().cpu().tolist()]
    new_offs = [int(v) for v in new_offset.detach().cpu().tolist()]
    prev_c, prev_p = 0, 0
    for bt in range(len(offs)):
        c0, c1 = prev_c, new_offs[bt]
        p0, p1 = prev_p, offs[bt]
        prev_c, prev_p = c1, p1
        n_b = p1 - p0
        pts = xyz_f[p0:p1]
        ctrs = new_xyz_f[c0:c1]
        diff = ctrs.unsqueeze(1) - pts.unsqueeze(0)
        d2 = (diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]) + diff[..., 2] * diff[..., 2]
        d2_np = d2.double()
        for r in range(c1 - c0):
            row = c0 + r
            row_d2 = d2_np[r]
            row_vals = [float(row_d2[gi]) for gi in range(n_b)]
            no_tie = len(set(row_vals)) == n_b
            if no_tie:
                lex = sorted(range(n_b), key=lambda gi: (row_vals[gi], gi))[: min(k, n_b)]
                lex_set = {p0 + gi for gi in lex}
            else:
                lex_set = None
            row_idx = idx_t[row].tolist()
            row_d = dist2_t[row].tolist()
            real = [pos for pos in range(k) if row_d[pos] < _PADDING_DIST2]
            pad = [pos for pos in range(k) if row_d[pos] >= _PADDING_DIST2]
            if pad and real and min(pad) < max(real):
                return False, f"I5 padding 非后缀 row={row}"
            for pos in pad:
                if row_idx[pos] != p0 or row_d[pos] != _PADDING_DIST2:
                    return False, f"I5 padding 槽异常 row={row} pos={pos} idx={row_idx[pos]} d={row_d[pos]}"
            if lex_set is not None and {row_idx[pos] for pos in real} != lex_set:
                return False, f"I3+ 无tie选择集合分歧 row={row}"
            # I3: 距离值多重集 == k 最小值多重集（位精确比较, 同源 float32 值）
            expect_vals = sorted(row_vals)[: len(real)]
            if sorted(row_d[pos] for pos in real) != expect_vals:
                return False, f"I3 距离值多重集分歧 row={row}"
            prev_d = None
            for pos in real:
                gi = row_idx[pos]
                if not (p0 <= gi < p1):
                    return False, f"I2 真槽越界 row={row} pos={pos} idx={gi} 域=[{p0},{p1})"
                expect = float(row_d2[gi - p0])
                if row_d[pos] != expect:
                    return False, f"I2 dist2 失配 row={row} pos={pos}: {row_d[pos]} != {expect}"
                if prev_d is not None and row_d[pos] < prev_d:
                    return False, f"I4 升序破坏 row={row} pos={pos}"
                prev_d = row_d[pos]
    return True, "ok"


def _validate():
    """自动验证（直接执行本脚本即运行; exit code 0 = 通过）。

    结构: [已知解自测]（解析推导字面量, 独立于实现）
          [核心用例矩阵] spec edge_cases 7 类 1:1（期望由 golden 计算, 断言独立不变式）
          [扩展检查] E7/E9/E10 声明口径 + 确定性 + grad 参考
    """
    failed = []

    def report(section, name, ok, detail=""):
        print(f"  {'✓ PASS' if ok else '✗ FAIL'}  {name}{(' | ' + detail) if detail else ''}")
        if not ok:
            failed.append(f"{section}/{name}")

    print("=" * 64)
    print("queryandgroup_golden 验证报告")
    print(f"golden 计算载体 = CPU(强制) | torch {torch.__version__}")
    print("=" * 64)

    # ── [已知解自测] 期望值 = 解析推导字面量（独立于实现） ──
    print("[已知解自测] 期望值 = 解析推导字面量")

    # H1: 外传 idx 组合语义手工推导（gather+relpos+cat 布局真值四合一）
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    feat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    new_xyz = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    idx = torch.tensor([[3, 0, 1], [2, 2, 0]], dtype=torch.int32)
    offset = torch.tensor([4], dtype=torch.int32)
    new_offset = torch.tensor([2], dtype=torch.int32)
    # 推导: 行0 中心(10,20,30): j=3→(-7,-17,-27)|(7,8); j=0→(-10,-20,-30)|(1,2);
    #       j=1→(-9,-19,-29)|(3,4)。行1 中心(40,50,60): j=2→(-38,-48,-58)|(5,6);
    #       j=2→同; j=0→(-40,-50,-60)|(1,2)。方向=邻居−中心; 坐标前特征后。
    expected_t = torch.tensor([
        [[-7.0, -17.0, -27.0, 7.0, 8.0], [-10.0, -20.0, -30.0, 1.0, 2.0], [-9.0, -19.0, -29.0, 3.0, 4.0]],
        [[-38.0, -48.0, -58.0, 5.0, 6.0], [-38.0, -48.0, -58.0, 5.0, 6.0], [-40.0, -50.0, -60.0, 1.0, 2.0]],
    ])
    out, idx_out = queryandgroup_golden(
        3, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True, return_indx=True
    )
    ok = (
        tuple(out.shape) == (2, 3, 5)
        and torch.equal(out, expected_t)
        and torch.equal(idx_out, idx)
        and out.dtype == torch.float32
        and idx_out.dtype == torch.int32
    )
    report("已知解自测", "H1 外传idx组合语义(方向/布局/return_indx)", ok, f"shape={tuple(out.shape)}")
    out_f = queryandgroup_golden(3, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=False)
    ok = tuple(out_f.shape) == (2, 3, 2) and torch.equal(out_f, expected_t[..., 3:])
    report("已知解自测", "H1b use_xyz=False 仅特征段", ok, f"shape={tuple(out_f.shape)}")

    # H2: 全 tie 解析（严格< ⇒ 选择集 = 最小 k 个索引; 距离全 0）
    xyz_t = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    feat_t = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    new_xyz_t = torch.tensor([[1.0, 1.0, 1.0]])
    idx_k, dist_k = knnquery_golden(2, xyz_t, new_xyz_t, torch.tensor([4], dtype=torch.int32),
                                    torch.tensor([1], dtype=torch.int32))
    ok = sorted(idx_k[0].tolist()) == [0, 1] and bool((dist_k == 0).all())
    report("已知解自测", "H2 全tie选择集=最小k索引+距离全0", ok,
           f"idx(堆序)={idx_k[0].tolist()} dist2={dist_k[0].tolist()}")

    # H3: padding 解析（n_b=2 < nsample=4 → 2 个 padding 槽 = 后缀, idx=start=0, dist2=1e10）
    xyz_p = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    new_xyz_p = torch.tensor([[0.5, 0.0, 0.0]])
    idx_p, dist_p = knnquery_golden(4, xyz_p, new_xyz_p, torch.tensor([2], dtype=torch.int32),
                                    torch.tensor([1], dtype=torch.int32))
    ok = (
        idx_p[0].tolist()[2:] == [0, 0]
        and dist_p[0].tolist()[2:] == [1e10, 1e10]
        and sorted(idx_p[0].tolist()[:2]) == [0, 1]
        and dist_p[0].tolist()[0] <= dist_p[0].tolist()[1]
    )
    report("已知解自测", "H3 padding=批首索引start+1e10后缀", ok,
           f"idx={idx_p[0].tolist()} dist2={dist_p[0].tolist()}")

    # H4: 自近邻解析（new_xyz=None 别名; 互异坐标 ⇒ 对角自匹配 d=0 唯一最小 → slot0）
    xyz_s = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    feat_s = torch.randn(5, 2)
    out_s = queryandgroup_golden(3, xyz_s, None, feat_s, None,
                                 torch.tensor([5], dtype=torch.int32), torch.tensor([5], dtype=torch.int32),
                                 use_xyz=True)
    idx_s, dist_s = knnquery_golden(3, xyz_s, None, torch.tensor([5], dtype=torch.int32),
                                    torch.tensor([5], dtype=torch.int32))
    diag = [i for i in range(5) if idx_s[i, 0].item() == i]
    ok = (
        diag == [0, 1, 2, 3, 4]
        and bool((dist_s[:, 0] == 0).all())
        and bool((out_s[:, 0, :3] == 0).all())
        and tuple(out_s.shape) == (5, 3, 5)
    )
    report("已知解自测", "H4 自近邻对角(relpos=0, d=0)", ok, f"diag={diag}")

    # ── [核心用例矩阵] spec edge_cases 7 类 1:1（期望由 golden 计算, 断言独立不变式） ──
    print("[核心用例矩阵] spec edge_cases 7 类 1:1（期望由参考实现计算, 断言独立不变式）")

    # C1 (E1): use_xyz 两分支输出布局
    name, args, kwargs = _make_inputs()[0]
    nsample, xyz, new_xyz, feat, _, offset, new_offset = args
    idx_ref, dist_ref = knnquery_golden(nsample, xyz, new_xyz, offset, new_offset)
    out_t = queryandgroup_golden(nsample, xyz, new_xyz, feat, idx_ref, offset, new_offset, use_xyz=True)
    out_f = queryandgroup_golden(nsample, xyz, new_xyz, feat, idx_ref, offset, new_offset, use_xyz=False)
    out_knn = queryandgroup_golden(nsample, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
    m = new_xyz.shape[0]
    c = feat.shape[1]
    idx_l = idx_ref.to(torch.long)
    gxyz_ref = xyz[idx_l.reshape(-1), :].reshape(m, nsample, 3) - new_xyz.unsqueeze(1)
    gf_ref = feat[idx_l.reshape(-1), :].reshape(m, nsample, c)
    inv_ok, inv_msg = _knn_invariants(idx_ref, dist_ref, xyz, new_xyz, offset, new_offset, nsample)
    ok = (
        inv_ok
        and tuple(out_t.shape) == (m, nsample, 3 + c)
        and tuple(out_f.shape) == (m, nsample, c)
        and torch.equal(out_t[..., :3], gxyz_ref)
        and torch.equal(out_t[..., 3:], gf_ref)
        and torch.equal(out_f, gf_ref)
        and torch.equal(out_knn, out_t)  # idx=None 路径确定性一致
    )
    report("核心用例矩阵", "C1 edge_case=use_xyz 两分支输出布局", ok,
           inv_msg if not inv_ok else f"shape_true={tuple(out_t.shape)} shape_false={tuple(out_f.shape)}")

    # C2 (E2): return_indx=True 附加返回
    ok_all = True
    detail = ""
    for use_xyz in (True, False):
        res = queryandgroup_golden(nsample, xyz, new_xyz, feat, idx_ref, offset, new_offset,
                                   use_xyz=use_xyz, return_indx=True)
        if not (isinstance(res, tuple) and len(res) == 2):
            ok_all, detail = False, f"use_xyz={use_xyz} 非二元组"
            break
        o, i_ = res
        if not (i_.dtype == torch.int32 and tuple(i_.shape) == (m, nsample) and torch.equal(i_, idx_ref)):
            ok_all, detail = False, f"use_xyz={use_xyz} idx 异常"
            break
    report("核心用例矩阵", "C2 edge_case=return_indx=True 附加返回", ok_all, detail or "双分支 tuple+int32")

    # C3 (E3): new_xyz=None（退化 idx=gather 自身, relpos=0）
    name3, args3, kwargs3 = _make_inputs()[1]
    nsample3, xyz3, _, feat3, _, offset3, new_offset3 = args3
    out3 = queryandgroup_golden(nsample3, xyz3, None, feat3, None, offset3, new_offset3,
                                use_xyz=True, return_indx=False)
    idx3, dist3 = knnquery_golden(nsample3, xyz3, None, offset3, new_offset3)
    m3 = xyz3.shape[0]
    idx3_l = idx3.to(torch.long)
    gxyz3 = xyz3[idx3_l.reshape(-1), :].reshape(m3, nsample3, 3) - xyz3.unsqueeze(1)
    gf3 = feat3[idx3_l.reshape(-1), :].reshape(m3, nsample3, feat3.shape[1])
    inv_ok3, inv_msg3 = _knn_invariants(idx3, dist3, xyz3, None, offset3, new_offset3, nsample3)
    ok = (
        tuple(out3.shape) == (m3, nsample3, 3 + feat3.shape[1])
        and torch.equal(out3[..., :3], gxyz3)
        and torch.equal(out3[..., 3:], gf3)
        and inv_ok3
    )
    report("核心用例矩阵", "C3 edge_case=new_xyz=None 别名退化", ok,
           inv_msg3 if not inv_ok3 else f"shape={tuple(out3.shape)}")

    # C4 (E4): nsample > 批内点数（padding 语义; 含 gather 批首复制）
    xyz4 = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    feat4 = torch.tensor([[10.0], [20.0], [30.0]])
    new_xyz4 = torch.tensor([[1.0, 1.0, 0.0], [4.0, 1.0, 0.0]])
    offset4 = torch.tensor([3], dtype=torch.int32)
    new_offset4 = torch.tensor([2], dtype=torch.int32)
    idx4, dist4 = knnquery_golden(6, xyz4, new_xyz4, offset4, new_offset4)
    out4 = queryandgroup_golden(6, xyz4, new_xyz4, feat4, idx4, offset4, new_offset4, use_xyz=True)
    inv_ok4, inv_msg4 = _knn_invariants(idx4, dist4, xyz4, new_xyz4, offset4, new_offset4, 6)
    pad_rows_xyz = out4[:, 3:, :3]  # padding 槽 gather = 批首点 xyz[0]
    ok = (
        inv_ok4
        and bool((idx4[:, 3:] == 0).all())
        and bool((dist4[:, 3:] == 1e10).all())
        and torch.equal(pad_rows_xyz, (xyz4[0].view(1, 1, 3) - new_xyz4.unsqueeze(1)).expand(2, 3, 3))
        and bool((out4[:, 3:, 3:] == feat4[0].view(1, 1, 1)).all())
        and tuple(out4.shape) == (2, 6, 4)
    )
    report("核心用例矩阵", "C4 edge_case=nsample > 批内点数（padding 语义）", ok,
           inv_msg4 if not inv_ok4 else f"idx row0={idx4[0].tolist()}")

    # C5 (E5): b == 1 / 多批 n_i 不齐（批内隔离）
    xyz5, new_xyz5, feat5, offset5, new_offset5 = _gen_structured(20261014, [10], [4], 4, 3)
    idx5, dist5 = knnquery_golden(4, xyz5, new_xyz5, offset5, new_offset5)
    ok5a, msg5a = _knn_invariants(idx5, dist5, xyz5, new_xyz5, offset5, new_offset5, 4)
    ok5a = ok5a and bool(((idx5 >= 0) & (idx5 < 10)).all())  # b=1: 全局域即批域
    xyz5b, new_xyz5b, feat5b, offset5b, new_offset5b = _gen_structured(20261015, [5, 7, 4], [3, 2, 4], 3, 2)
    idx5b, dist5b = knnquery_golden(3, xyz5b, new_xyz5b, offset5b, new_offset5b)
    ok5b, msg5b = _knn_invariants(idx5b, dist5b, xyz5b, new_xyz5b, offset5b, new_offset5b, 3)
    iso = True
    for bt in range(3):
        lo_c = 0 if bt == 0 else new_offset5b[bt - 1].item()  # 中心行域经 new_offset
        hi_c = new_offset5b[bt].item()
        lo_p = 0 if bt == 0 else offset5b[bt - 1].item()  # 搜索域经 offset
        hi_p = offset5b[bt].item()
        i_bt = idx5b[lo_c:hi_c]
        iso = iso and bool(((i_bt >= lo_p) & (i_bt <= hi_p)).all())
    report("核心用例矩阵", "C5 edge_case=b == 1 / 多批 n_i 不齐（批内隔离）", ok5a and ok5b and iso,
           (msg5a + msg5b) if not (ok5a and ok5b) else "b=1 与 b=3 不齐均过 I1-I5")

    # C6 (E6): 重复坐标点（knn tie-break; 选择集解析 + 两级距离结构）
    xyz6 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    feat6 = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    new_xyz6 = torch.tensor([[0.0, 0.0, 0.0]])
    offset6 = torch.tensor([4], dtype=torch.int32)
    new_offset6 = torch.tensor([1], dtype=torch.int32)
    idx6, dist6 = knnquery_golden(3, xyz6, new_xyz6, offset6, new_offset6)
    # 解析: d2 = [0,0,4,4], k=3 → 选择集 {0,1,2}（4 处 tie 保最小索引 2）; 前两槽 d2=0（集合 {0,1}）, 第三槽 d2=4
    ok6 = (
        {int(idx6[0, 0]), int(idx6[0, 1])} == {0, 1}
        and int(idx6[0, 2]) == 2
        and dist6[0].tolist() == [0.0, 0.0, 4.0]
    )
    # 全 tie 结构对照: k=2 → 选择集 {0,1}, 距离全 0（堆序非稳定已由 H2/实验实证, 集合为解析真值）
    idx6b, dist6b = knnquery_golden(2, xyz6, new_xyz6, offset6, new_offset6)
    ok6 = ok6 and sorted(idx6b[0].tolist()) == [0, 1] and bool((dist6b == 0).all())
    report("核心用例矩阵", "C6 edge_case=重复坐标点（knn tie-break）", ok6,
           f"idx(k=3 堆序)={idx6[0].tolist()} idx(k=2 堆序)={idx6b[0].tolist()}")

    # C7 (E8): c=1 与大 c（布局真值不变式）
    ok7 = True
    detail7 = ""
    for c7, tag in ((1, "c=1"), (256, "c=256")):
        xyz7, new_xyz7, feat7, offset7, new_offset7 = _gen_structured(20261016, [12, 8], [3, 2], 4, c7)
        idx7, dist7 = knnquery_golden(4, xyz7, new_xyz7, offset7, new_offset7)
        out7 = queryandgroup_golden(4, xyz7, new_xyz7, feat7, idx7, offset7, new_offset7, use_xyz=True)
        m7 = new_xyz7.shape[0]
        idx7_l = idx7.to(torch.long)
        gf7 = feat7[idx7_l.reshape(-1), :].reshape(m7, 4, c7)
        gxyz7 = xyz7[idx7_l.reshape(-1), :].reshape(m7, 4, 3) - new_xyz7.unsqueeze(1)
        if not (
            tuple(out7.shape) == (m7, 4, 3 + c7)
            and torch.equal(out7[..., :3], gxyz7)
            and torch.equal(out7[..., 3:], gf7)
        ):
            ok7, detail7 = False, f"{tag} 段失配"
            break
    report("核心用例矩阵", "C7 edge_case=c=1 与大 c（UB 分块边界）", ok7, detail7 or "c=1 与 c=256 段不变式均过")

    # ── [扩展检查] E7/E9/E10 声明口径 + 确定性 + grad 参考 ──
    print("[扩展检查] 声明口径/确定性/grad 参考")

    # X1 (E7): 空批声明口径（中批空: padding=start 合法域; 末批空: start=n 防御置零）
    xyz8 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                         [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [7.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    feat8 = torch.arange(14, dtype=torch.float32).reshape(7, 2)
    offset8m = torch.tensor([3, 3, 7], dtype=torch.int32)  # 中批（批 1）空
    new_off8m = torch.tensor([1, 2, 3], dtype=torch.int32)
    new_xyz8 = xyz8[[0, 3, 5]].contiguous()
    idx8, dist8 = knnquery_golden(2, xyz8, new_xyz8, offset8m, new_off8m)
    out8 = queryandgroup_golden(2, xyz8, new_xyz8, feat8, idx8, offset8m, new_off8m, use_xyz=True)
    # 解析: 批 1 中心 start=offset[0]=3, end=3 → padding idx=3（合法域, <n）; 批 2 正常
    mid_pad_ok = idx8[1].tolist() == [3, 3] and dist8[1].tolist() == [1e10, 1e10]
    mid_gather_ok = torch.equal(out8[1, 0, :3], xyz8[3] - new_xyz8[1])  # 复刻源语义: gather 批界点
    offset8e = torch.tensor([3, 7, 7], dtype=torch.int32)  # 末批（批 2）空, start=7=n
    idx8e, dist8e = knnquery_golden(2, xyz8, new_xyz8, offset8e, new_off8m)
    out8e = queryandgroup_golden(2, xyz8, new_xyz8, feat8, idx8e, offset8e, new_off8m, use_xyz=True)
    last_ok = idx8e[2].tolist() == [7, 7] and dist8e[2].tolist() == [1e10, 1e10] and bool((out8e[2] == 0).all())
    report("扩展检查", "X1 edge=E7 空批声明口径(中批start/末批置零防御)",
           mid_pad_ok and mid_gather_ok and last_ok,
           f"中批 idx={idx8[1].tolist()} 末批 idx={idx8e[2].tolist()} 防御置零={bool((out8e[2] == 0).all())}")

    # X2 (E9): nsample=128 冒烟（源 UB 域 >100 不对拍; golden 语义自然延伸不崩溃）
    xyz9, new_xyz9, feat9, offset9, new_offset9 = _gen_structured(20261017, [200], [2], 128, 4)
    idx9, dist9 = knnquery_golden(128, xyz9, new_xyz9, offset9, new_offset9)
    out9 = queryandgroup_golden(128, xyz9, new_xyz9, feat9, idx9, offset9, new_offset9, use_xyz=True)
    inv_ok9, msg9 = _knn_invariants(idx9, dist9, xyz9, new_xyz9, offset9, new_offset9, 128)
    ok9 = inv_ok9 and tuple(out9.shape) == (2, 128, 7) and bool(torch.isfinite(out9).all())
    report("扩展检查", "X2 edge=E9 nsample=128 冒烟(声明不对拍域)", ok9,
           msg9 if not inv_ok9 else f"shape={tuple(out9.shape)}")

    # X3 (E10): idx 外传组合 == 源逐行复刻载体（合法定义域逐位）
    ok10 = True
    detail10 = ""
    for use_xyz in (True, False):
        for ret in (True, False):
            got = queryandgroup_golden(nsample, xyz, new_xyz, feat, idx_ref, offset, new_offset,
                                       use_xyz=use_xyz, return_indx=ret)
            ref = _composite_reference(nsample, xyz, new_xyz, feat, idx_ref, offset, new_offset,
                                       use_xyz=use_xyz, return_indx=ret)
            if ret:
                eq = torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1].to(torch.int32))
            else:
                eq = torch.equal(got, ref)
            if not eq:
                ok10, detail10 = False, f"use_xyz={use_xyz} ret={ret} 载体分歧"
    report("扩展检查", "X3 edge=E10 idx 外传 == 源逐行复刻载体(4 组合)", ok10,
           detail10 or "use_xyz×return_indx 全组合逐位相等")

    # X4: 确定性（重复调用位级一致 + dtype 契约）
    idx_a, dist_a = knnquery_golden(nsample, xyz, new_xyz, offset, new_offset)
    idx_b, dist_b = knnquery_golden(nsample, xyz, new_xyz, offset, new_offset)
    out_a = queryandgroup_golden(nsample, xyz, new_xyz, feat, None, offset, new_offset)
    out_b = queryandgroup_golden(nsample, xyz, new_xyz, feat, None, offset, new_offset)
    ok11 = (
        torch.equal(idx_a, idx_b) and torch.equal(dist_a, dist_b)
        and torch.equal(out_a, out_b)
        and idx_a.dtype == torch.int32 and dist_a.dtype == torch.float32
    )
    report("扩展检查", "X4 确定性(3 类输出重复调用位级一致+dtype)", ok11)

    # X5: grad 参考（D2: 组合层原生 autograd; 手工 index_add 公式独立重算）
    torch.manual_seed(20261018)
    xyz_g, new_xyz_g, feat_g, offset_g, new_offset_g = _gen_structured(20261019, [6, 8], [3, 4], 4, 5)
    idx_g, _ = knnquery_golden(4, xyz_g, new_xyz_g, offset_g, new_offset_g)
    xyz_v = xyz_g.clone().requires_grad_(True)
    new_v = new_xyz_g.clone().requires_grad_(True)
    feat_v = feat_g.clone().requires_grad_(True)
    out_g = queryandgroup_golden(4, xyz_v, new_v, feat_v, idx_g, offset_g, new_offset_g, use_xyz=True)
    w = torch.randn(out_g.shape)
    (out_g * w).sum().backward()
    grel = w[..., :3]
    gf = w[..., 3:]
    idxl = idx_g.view(-1).to(torch.long)
    ng = xyz_g.shape[0]
    grad_feat_ref = torch.zeros(ng, 5).index_add_(0, idxl, gf.reshape(-1, 5))
    grad_xyz_ref = torch.zeros(ng, 3).index_add_(0, idxl, grel.reshape(-1, 3))
    grad_new_ref = -grel.sum(dim=1)
    g_ok = (
        torch.allclose(feat_v.grad, grad_feat_ref, rtol=1e-5, atol=1e-6)
        and torch.allclose(xyz_v.grad, grad_xyz_ref, rtol=1e-5, atol=1e-6)
        and torch.allclose(new_v.grad, grad_new_ref, rtol=1e-5, atol=1e-6)
    )
    # E3 别名链合并: new_xyz=None → grad_xyz = 两路之和（gather 散射 + relpos 负累加）
    xyz_a = _gen_structured(20261020, [5, 5], [5, 5], 3, 2)
    xyz_av = xyz_a[0].clone().requires_grad_(True)
    feat_av = xyz_a[2].clone().requires_grad_(True)
    out_a2 = queryandgroup_golden(3, xyz_av, None, feat_av, None, xyz_a[3], xyz_a[4], use_xyz=True)
    w2 = torch.randn(out_a2.shape)
    (out_a2 * w2).sum().backward()
    grel2 = w2[..., :3]
    idx_a2, _ = knnquery_golden(3, xyz_a[0], None, xyz_a[3], xyz_a[4])
    idxl2 = idx_a2.view(-1).to(torch.long)
    grad_xyz_alias_ref = torch.zeros(10, 3).index_add_(0, idxl2, grel2.reshape(-1, 3)) - grel2.sum(dim=1)
    alias_ok = torch.allclose(xyz_av.grad, grad_xyz_alias_ref, rtol=1e-5, atol=1e-6)
    report("扩展检查", "X5 grad 参考(autograd vs 手工 index_add; E3 别名两路之和)", g_ok and alias_ok,
           "" if g_ok and alias_ok else f"grad_ok={g_ok} alias_ok={alias_ok}")

    # ── 汇总 ──
    print("=" * 64)
    n_known = 5
    n_core = 7
    n_ext = 5
    n_fail = len(failed)
    core_pass = n_core - sum(1 for f in failed if f.startswith("核心用例矩阵"))
    known_pass = n_known - sum(1 for f in failed if f.startswith("已知解自测"))
    ext_pass = n_ext - sum(1 for f in failed if f.startswith("扩展检查"))
    print(
        f"SUMMARY: 已知解 {known_pass}/{n_known} | 核心 passed={core_pass}/{n_core} "
        f"failed={n_core - core_pass} errors={n_fail} | 扩展 {ext_pass}/{n_ext} | "
        f"{'ALL PASS' if n_fail == 0 else 'FAILED: ' + str(failed)}"
    )
    print("=" * 64)
    if failed:
        raise SystemExit(1)


# ══════════════════════════════════════════════════════════════════════════
# NPU kernel 精度测试（对拍上方 golden 参考实现区段）
# ══════════════════════════════════════════════════════════════════════════


def _check_tensor(name, out, expect, rtol=RTOL, atol=ATOL, bitwise=False):
    """逐元素确定型比对（报告 [METRIC] 数据源）; bitwise=True 时逐位断言（int idx 契约）。"""
    out = out.cpu()
    expect = expect.cpu()
    assert out.shape == expect.shape, f"{name}: shape {tuple(out.shape)} vs {tuple(expect.shape)}"
    assert out.dtype == expect.dtype, f"{name}: dtype {out.dtype} vs {expect.dtype}"
    diff = (out.double() - expect.double()).abs()
    denom = expect.double().abs()
    rel = torch.where(denom > 0, diff / denom, diff)
    max_abs = float(diff.max())
    max_rel = float(rel.max())
    bitwise_equal = bool(torch.equal(out, expect))
    print(f"[METRIC] case={name} shape={tuple(out.shape)} max_abs_err={max_abs:.3e} "
          f"max_rel_err={max_rel:.3e} bitwise_equal={bitwise_equal}")
    if bitwise:
        assert bitwise_equal, f"{name}: idx must be bitwise-equal to golden"
    else:
        assert bool(torch.allclose(out, expect, rtol=rtol, atol=atol)), \
            f"{name}: value mismatch beyond rtol={rtol}/atol={atol} (max_abs={max_abs:.3e})"
    assert not bool(torch.isnan(out).any() or torch.isinf(out).any()), f"{name}: NaN/Inf in output"
    return out


class TestQueryAndGroupAccuracy(unittest.TestCase):
    """E1-E10 用例矩阵（design §f）+ grad 对拍（D2）+ golden 区段自校验常驻。
    seed 固定跨运行确定。"""

    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)
        torch.npu.set_device(0)

    # ---------- 内部工具 ----------

    def _make_data(self, n_list, m_list, c, seed, dup_coords=False):
        """多批数据构造: n_list/m_list 为各批点数/中心数; 返回 CPU 张量组（float32/int32）。"""
        g = torch.Generator().manual_seed(seed)
        n = sum(n_list)
        xyz = torch.randn(n, 3, generator=g).contiguous()
        if dup_coords and n >= 2:
            xyz[1] = xyz[0]  # 重复坐标（E6 tie: 严格 < 保最小索引）
        feat = torch.randn(n, c, generator=g).contiguous()
        offset = torch.tensor(torch.cumsum(torch.tensor(n_list), 0), dtype=torch.int32)
        new_xyz = torch.randn(sum(m_list), 3, generator=g).contiguous()
        new_offset = torch.tensor(torch.cumsum(torch.tensor(m_list), 0), dtype=torch.int32)
        return xyz, feat, offset, new_xyz, new_offset

    def _run_npu(self, nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                 use_xyz=True, return_indx=False):
        args = [nsample, xyz.npu(), new_xyz.npu() if new_xyz is not None else None,
                feat.npu(), idx.npu() if idx is not None else None,
                offset.npu(), new_offset.npu()]
        return queryandgroup_op(*args, use_xyz=use_xyz, return_indx=return_indx)

    def _golden_idx(self, nsample, xyz, new_xyz, offset, new_offset):
        """golden idx（v2 padding 语义, 三语义复刻）——golden 组合函数取 (out, idx)。"""
        _, idx = queryandgroup_golden(nsample, xyz, new_xyz, xyz.new_zeros((xyz.shape[0], 1)),
                                      None, offset, new_offset, use_xyz=False, return_indx=True)
        return idx

    def _check_fwd(self, name, nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                   use_xyz=True, return_indx=False):
        """前向 NPU vs golden 对拍: 输出紧容差 + idx 逐位（return_indx 时）。"""
        out = self._run_npu(nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                            use_xyz=use_xyz, return_indx=return_indx)
        expect = queryandgroup_golden(nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                                      use_xyz=use_xyz, return_indx=return_indx)
        if return_indx:
            out, idx_out = out
            expect, idx_expect = expect
            _check_tensor(f"{name}/idx", idx_out, idx_expect, bitwise=True)
            self.assertEqual(idx_out.dtype, torch.int32, f"{name}: idx must be int32")
        _check_tensor(name, out, expect)
        return out

    def _grad_pair(self, nsample, xyz, new_xyz, feat, offset, new_offset, use_xyz, gout_seed):
        """同输入同上游梯度, 双侧反传: golden(CPU autograd) vs NPU(组合层 Python backward)。

        返回 (grad_xyz, grad_new_xyz, grad_feat) 双侧元组; grad_out 用固定种子 randn 保证同源。
        """
        g = torch.Generator().manual_seed(gout_seed)
        out0 = queryandgroup_golden(nsample, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=use_xyz)
        gout = torch.randn(out0.shape, generator=g, dtype=torch.float32)
        xyz_c = xyz.clone().requires_grad_(True)
        new_xyz_c = new_xyz.clone().requires_grad_(True) if new_xyz is not None else None
        feat_c = feat.clone().requires_grad_(True)
        out_g = queryandgroup_golden(nsample, xyz_c, new_xyz_c, feat_c, None, offset, new_offset,
                                     use_xyz=use_xyz)
        out_g.backward(gout)
        xyz_n = xyz.npu().clone().requires_grad_(True)
        new_xyz_n = new_xyz.npu().clone().requires_grad_(True) if new_xyz is not None else None
        feat_n = feat.npu().clone().requires_grad_(True)
        out_n = queryandgroup_op(nsample, xyz_n, new_xyz_n, feat_n, None, offset.npu(), new_offset.npu(),
                                 use_xyz=use_xyz)
        out_n.backward(gout.npu())
        return (xyz_c.grad, new_xyz_c.grad if new_xyz_c is not None else None, feat_c.grad), \
            (xyz_n.grad, new_xyz_n.grad if new_xyz_n is not None else None, feat_n.grad)

    def _check_grad(self, name, nsample, xyz, new_xyz, feat, offset, new_offset, use_xyz):
        """grad 对拍 + 多轮峰值误差记录（allclose + 峰值记录）。"""
        peak_abs = 0.0
        peak_rel = 0.0
        for run in range(GRAD_RUNS):
            (gx_c, gnx_c, gf_c), (gx_n, gnx_n, gf_n) = self._grad_pair(
                nsample, xyz, new_xyz, feat, offset, new_offset, use_xyz, gout_seed=self.seed + run)
            for tag, gc, gn in (("grad_xyz", gx_c, gx_n), ("grad_new_xyz", gnx_c, gnx_n),
                                ("grad_feat", gf_c, gf_n)):
                if gc is None:
                    self.assertIsNone(gn, f"{name}/{tag}: NPU grad must be None when golden None")
                    continue
                self.assertIsNotNone(gn, f"{name}/{tag}: NPU grad must not be None")
                gn = gn.cpu()
                self.assertEqual(gn.shape, gc.shape, f"{name}/{tag}: grad shape")
                diff = (gn.double() - gc.double()).abs()
                denom = gc.double().abs()
                rel = torch.where(denom > 0, diff / denom, diff)
                peak_abs = max(peak_abs, float(diff.max()))
                peak_rel = max(peak_rel, float(rel.max()))
                assert bool(torch.allclose(gn, gc, rtol=GRAD_RTOL, atol=GRAD_ATOL)), \
                    f"{name}/{tag} run{run}: grad mismatch beyond rtol={GRAD_RTOL}/atol={GRAD_ATOL}"
        print(f"[METRIC] case={name} runs={GRAD_RUNS} peak_abs_err={peak_abs:.3e} peak_rel_err={peak_rel:.3e} "
              f"(grouping 原子累加前例峰值 5.9e-5)")

    # ---------- 用例 ----------

    def test_golden_self_validation(self):
        # golden 区段自校验（原 python golden_queryandgroup.py 入口; H1-H4 解析已知解 +
        # C1-C7 核心用例矩阵 + X1-X5 扩展检查; 失败时 SystemExit(1) 由 unittest 记为
        # error, exit code 0 = 通过门禁保持不变）
        _validate()

    # ---------- E1-E10 前向矩阵 ----------

    def test_e1_use_xyz_both_branches(self):
        # E1: use_xyz=True → (m, nsample, 3+c)（坐标前特征后）/ False → (m, nsample, c)
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6, 8], [2, 3], 5, 11)
        out_t = self._check_fwd("e1_use_xyz_true", 4, xyz, new_xyz, feat, None, offset, new_offset,
                                use_xyz=True)
        self.assertEqual(tuple(out_t.shape), (5, 4, 8), "E1: use_xyz=True shape must be (m, nsample, 3+c)")
        out_f = self._check_fwd("e1_use_xyz_false", 4, xyz, new_xyz, feat, None, offset, new_offset,
                                use_xyz=False)
        self.assertEqual(tuple(out_f.shape), (5, 4, 5), "E1: use_xyz=False shape must be (m, nsample, c)")

    def test_e2_return_indx_int32_bitwise(self):
        # E2: return_indx=True → (out, idx) 二元组; idx int32 (m, nsample) 逐位对拍（D3/D4）
        xyz, feat, offset, new_xyz, new_offset = self._make_data([5, 7], [2, 2], 3, 12)
        out = self._run_npu(3, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True, return_indx=True)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2, "E2: must return (out, idx)")
        expect = queryandgroup_golden(3, xyz, new_xyz, feat, None, offset, new_offset,
                                      use_xyz=True, return_indx=True)
        _check_tensor("e2/idx", out[1], expect[1], bitwise=True)
        self.assertEqual(out[1].dtype, torch.int32, "E2: idx must be int32")
        _check_tensor("e2/out", out[0], expect[0])

    def test_e3_new_xyz_none_alias(self):
        # E3: new_xyz=None → 别名退化 new_xyz=xyz（m==n, 自分组）; backward 别名链合并（grad 对拍）
        xyz, feat, offset, _, new_offset = self._make_data([8], [8], 4, 13)
        self._check_fwd("e3_alias_fwd", 3, xyz, None, feat, None, offset, new_offset,
                        use_xyz=True, return_indx=False)
        self._check_grad("e3_alias_grad", 3, xyz, None, feat, offset, new_offset, use_xyz=True)

    def test_e4_padding_batch_start(self):
        # E4: n_b < nsample → v2 padding=批首全局索引 start（D4）; idx 逐位 + 输出对拍
        # （批0 仅 2 点 < nsample=4 → 槽 [2,4) idx=0; 批1 5 点 > 4 满槽）
        xyz, feat, offset, new_xyz, new_offset = self._make_data([2, 5], [1, 1], 3, 14)
        out = self._run_npu(4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True, return_indx=True)
        idx_expect = self._golden_idx(4, xyz, new_xyz, offset, new_offset)
        _check_tensor("e4/idx", out[1], idx_expect, bitwise=True)
        # padding 槽位置断言: idx == 批首索引（0 与 2）
        self.assertEqual(int(out[1][0, 2]), 0, "E4: batch0 padding slot must be batch-start index 0")
        self.assertTrue(bool((out[1][0, 2:] == 0).all()), "E4: batch0 padding slots all = start")
        expect = queryandgroup_golden(4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        _check_tensor("e4/out", out[0], expect)
        # padding 槽梯度流向批首点（D2: grad 累加至批首点 = 源语义逐位一致）
        self._check_grad("e4_padding_grad", 4, xyz, new_xyz, feat, offset, new_offset, use_xyz=True)

    def test_e5_batching_single_and_uneven(self):
        # E5: b==1 / 多批 n_i 不齐（批内隔离 [start,end), idx 全局）
        xyz, feat, offset, new_xyz, new_offset = self._make_data([9], [3], 4, 15)
        self._check_fwd("e5_single_batch", 4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        xyz, feat, offset, new_xyz, new_offset = self._make_data([3, 4, 5], [1, 3, 2], 4, 16)
        self._check_fwd("e5_uneven_batches", 3, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        self._check_fwd("e5_uneven_batches_no_xyz", 3, xyz, new_xyz, feat, None, offset, new_offset,
                        use_xyz=False)

    def test_e6_tie_keeps_min_index(self):
        # E6: 重复坐标（tie）→ 严格 < 插入保最小索引; golden 显式复刻 tie 语义
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6], [1], 2, 17, dup_coords=True)
        self.assertTrue(bool(torch.equal(xyz[0], xyz[1])), "E6: case must contain duplicate coords")
        out = self._run_npu(4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True, return_indx=True)
        idx_expect = self._golden_idx(4, xyz, new_xyz, offset, new_offset)
        _check_tensor("e6/idx", out[1], idx_expect, bitwise=True)
        expect = queryandgroup_golden(4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        _check_tensor("e6/out", out[0], expect)

    def test_e7_empty_batch_declared_behavior(self):
        # E7: 空批（n_b==0, 末批 start==n）声明口径——不做数值对拍（§f Q2）:
        # 不崩溃 + idx==n 槽行全零（forward grouping 防御置零）+ 合法槽非零
        g = torch.Generator().manual_seed(18)
        n, c, nsample = 2, 3, 3
        xyz = torch.randn(n, 3, generator=g).contiguous()
        feat = torch.randn(n, c, generator=g).contiguous()
        offset = torch.tensor([2, 2], dtype=torch.int32)   # 批1 空（start=end=n=2）
        new_xyz = torch.randn(2, 3, generator=g).contiguous()
        new_offset = torch.tensor([1, 2], dtype=torch.int32)
        out, idx = self._run_npu(nsample, xyz, new_xyz, feat, None, offset, new_offset,
                                 use_xyz=True, return_indx=True)
        idx = idx.cpu()
        self.assertEqual(int(idx[1].min()), n, "E7: empty-tail-batch slots must pad with start==n")
        oob = idx >= n
        self.assertTrue(bool((out.cpu()[oob] == 0).all()), "E7: idx>=n rows must be zero-filled (NPU 契约)")
        self.assertTrue(bool((out.cpu()[~oob].abs().sum(-1) > 0).all()),
                        "E7: valid rows must stay non-zero (zero-block placement precise)")
        print(f"[METRIC] case=e7_empty_batch oob_slots={int(oob.sum())}/{idx.numel()} "
              f"(声明口径: 不做数值对拍, §f Q2)")

    def test_e8_c1_and_large_c(self):
        # E8: c=1（AlignUp8 per-row 路径, count 恒 >=8）/ 大 c=64; use_xyz 双态
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6, 6], [2, 2], 1, 19)
        self._check_fwd("e8_c1_with_xyz", 3, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        self._check_fwd("e8_c1_gather_only", 3, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=False)
        xyz, feat, offset, new_xyz, new_offset = self._make_data([50, 60], [8, 8], 64, 20)
        self._check_fwd("e8_c64_with_xyz", 8, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)

    def test_e9_nsample128_smoke_and_reject_129(self):
        # E9: nsample=128 冒烟不崩溃（(100,128] 安全超集域, §f Q3 不做数值对拍）;
        # nsample=129 host/桥接拒绝（TORCH_CHECK [1,128]）
        xyz, feat, offset, new_xyz, new_offset = self._make_data([120, 130], [4, 4], 3, 21)
        out = self._run_npu(128, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        self.assertEqual(tuple(out.shape), (8, 128, 6), "E9: nsample=128 smoke shape")
        print("[METRIC] case=e9_nsample128_smoke shape=(8, 128, 6) (冒烟口径)")
        with self.assertRaises(RuntimeError, msg="E9: nsample=129 must be rejected"):
            self._run_npu(129, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)

    def test_e10_external_idx_skip_knn(self):
        # E10: idx 非 None 外传 → 跳过 knn 直调 grouping（对偶路径）; return_indx 原样透传
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6, 7], [2, 2], 4, 22)
        g = torch.Generator().manual_seed(23)
        n, m, nsample = xyz.shape[0], new_xyz.shape[0], 4
        idx = torch.randint(0, n, (m, nsample), generator=g, dtype=torch.int64)  # clean 合法 idx
        self._check_fwd("e10_external_idx", nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                        use_xyz=True, return_indx=True)
        out, idx_out = self._run_npu(nsample, xyz, new_xyz, feat, idx, offset, new_offset,
                                     use_xyz=True, return_indx=True)
        self.assertTrue(bool(torch.equal(idx_out.cpu(), idx.to(torch.int32))),
                        "E10: external idx must pass through unchanged")
        # int32 外传兼容（grouping 载体契约）
        self._check_fwd("e10_external_idx_int32", nsample, xyz, new_xyz, feat, idx.to(torch.int32),
                        offset, new_offset, use_xyz=True)

    # ---------- grad 对拍（D2 闭合; use_xyz × 别名 × padding 矩阵） ----------

    def test_grad_use_xyz_true_full(self):
        # use_xyz=True（new_xyz 独立）: grad_xyz/grad_new_xyz/grad_feat 三路对拍
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6, 8], [3, 3], 5, 31)
        self._check_grad("grad_use_xyz_true", 4, xyz, new_xyz, feat, offset, new_offset, use_xyz=True)

    def test_grad_use_xyz_false_feat_only(self):
        # use_xyz=False: xyz 不在输出路径 → grad_xyz/grad_new_xyz=None（死路径语义）
        xyz, feat, offset, new_xyz, new_offset = self._make_data([6, 8], [3, 3], 5, 32)
        self._check_grad("grad_use_xyz_false", 4, xyz, new_xyz, feat, offset, new_offset, use_xyz=False)

    def test_grad_repeat_index_scatter_add(self):
        # 重复索引 scatter-add 累加语义（= grouping bwd atomicAdd 同语义, D2）; c=1 路径兼核
        xyz, feat, offset, new_xyz, new_offset = self._make_data([4, 4], [2, 2], 1, 33)
        self._check_grad("grad_repeat_idx_c1", 3, xyz, new_xyz, feat, offset, new_offset, use_xyz=True)


class TestQueryAndGroupFusedPathStructural(unittest.TestCase):
    """原生融合路径结构性用例（本段只加结构性用例/TODO 标记, 数值对拍由
    消费上方 golden 区段完成; 不动既有 E1-E10/grad 用例）。

    ════ 增补验证项（TODO 标记） ════
    - TODO(首用探针门): 2D DataCopyPad 4B-burst 解交织（blockCount×blockLen=4B/srcStride=8B/
      dstStride=0, kernel op_kernel/query_and_group.cpp ProcessChunk）最小 shape 位级对拍 + 50 连跑;
      失败走 F1/F2 阶梯（F1=整块交织载入+UB 重排 / F2=KAG 转置+连跑竞态验证）。
    - TODO(数值对拍增补, 消费 golden 区段): ① 批首 padding 行相对坐标 = xyz[start] − new_xyz
      （v2 startCoordBuf 坐标源替换承重验证）; ② 空批（非尾 start<n 重复行 /
      尾 start==n 防御置零）; ③ 全 tie（32 全零点, 严格 < 保小索引）; ④ nsample=1/128 边界;
      ⑤ c 非 8 倍数（cAlign UB 槽）; ⑥ use_xyz=false 纯 gather 分支（TilingKey=0）;
      ⑦ 50 连跑 idx 逐位稳定（连跑义务）。
    - 结构性口径: 本类仅断言路由/shape/dtype/有限性, 不做 golden 数值对拍。
    """

    seed = 2026

    def setUp(self):
        torch.manual_seed(self.seed)
        torch.npu.set_device(0)

    def _make_data(self, n_list, m_list, c, seed):
        g = torch.Generator().manual_seed(seed)
        xyz = torch.randn(sum(n_list), 3, generator=g).contiguous()
        new_xyz = torch.randn(sum(m_list), 3, generator=g).contiguous()
        feat = torch.randn(sum(n_list), c, generator=g).contiguous()
        offset = torch.tensor(torch.cumsum(torch.tensor(n_list), 0), dtype=torch.int32)
        new_offset = torch.tensor(torch.cumsum(torch.tensor(m_list), 0), dtype=torch.int32)
        return xyz, new_xyz, feat, offset, new_offset

    def test_fused_rowmajor_direct_shapes(self):
        # 结构性: 融合主路径（idx=None）row-major 直读 shape/dtype/有限性, 不做 golden 数值对拍
        xyz, new_xyz, feat, offset, new_offset = self._make_data([6, 8], [2, 3], 5, 31)
        m, nsample, c = 5, 4, 5
        with torch.no_grad():
            out_t = queryandgroup_op(4, xyz.npu(), new_xyz.npu(), feat.npu(), None, offset.npu(),
                                     new_offset.npu(), use_xyz=True)
            self.assertEqual(tuple(out_t.shape), (m, nsample, 3 + c), "融合主路径 use_xyz=True shape")
            self.assertEqual(out_t.dtype, torch.float32, "融合主路径 dtype")
            self.assertTrue(bool(torch.isfinite(out_t).all()), "融合主路径有限性")
            out_f = queryandgroup_op(4, xyz.npu(), new_xyz.npu(), feat.npu(), None, offset.npu(),
                                     new_offset.npu(), use_xyz=False)
            self.assertEqual(tuple(out_f.shape), (m, nsample, c), "融合主路径 use_xyz=False shape")

    def test_fused_return_indx_tuple_contract(self):
        # 结构性: return_indx=True 契约——(out, idx) 二元组 + idx int32 (m, nsample)
        xyz, new_xyz, feat, offset, new_offset = self._make_data([5, 7], [2, 2], 3, 32)
        with torch.no_grad():
            res = queryandgroup_op(3, xyz.npu(), new_xyz.npu(), feat.npu(), None, offset.npu(),
                                   new_offset.npu(), use_xyz=True, return_indx=True)
        self.assertIsInstance(res, tuple, "return_indx=True 必为 (out, idx) 二元组")
        self.assertEqual(len(res), 2, "return_indx=True 二元组长度")
        out, idx = res
        self.assertEqual(tuple(out.shape), (4, 3, 6), "融合路径 out shape")
        self.assertEqual(idx.dtype, torch.int32, "融合路径 idx int32")
        self.assertEqual(tuple(idx.shape), (4, 3), "融合路径 idx shape")
        self.assertTrue(bool(torch.isfinite(out).all()), "融合路径 out 有限性")

    def test_fused_grad_enabled_produces_idx(self):
        # 结构性: grad 态融合路径 backward 产物核验（ctx.idx 承载 scatter 域, 回归门）
        xyz, new_xyz, feat, offset, new_offset = self._make_data([6], [2], 3, 33)
        xyz_v = xyz.npu().clone().requires_grad_(True)
        feat_v = feat.npu().clone().requires_grad_(True)
        out = queryandgroup_op(3, xyz_v, new_xyz.npu(), feat_v, None, offset.npu(),
                               new_offset.npu(), use_xyz=True)
        out.sum().backward()
        self.assertIsNotNone(xyz_v.grad, "融合路径 grad_xyz 必产出（ctx.idx 承载 scatter 域）")
        self.assertIsNotNone(feat_v.grad, "融合路径 grad_feat 必产出")


class TestQueryAndGroupFusedPathAccuracy(unittest.TestCase):
    """融合路径数值对拍（消费 TODO ①-⑦ 清单; golden = 本文件区段 queryandgroup_golden;
    既有 E1-E10/结构性用例断言零改动）。

    容差契约: fwd idx 逐位主判据 + 值 rtol=1e-6/atol=1e-7;
    grad rtol=1e-4/atol=1e-4（原子散射禁位级）; 40+ 连跑逐位确定（KAG 竞态防御）。
    附: 修复回归——grad 态 + return_indx=False 融合路径 backward 链路
    （caller grad 态须在 apply 前采样, forward 内 is_grad_enabled() 恒 False）。
    """

    seed = 20261026
    NSAMPLE_STABILITY = 50

    def setUp(self):
        torch.manual_seed(self.seed)
        torch.npu.set_device(0)

    def _make_data(self, n_list, m_list, c, seed):
        g = torch.Generator().manual_seed(seed)
        xyz = torch.randn(sum(n_list), 3, generator=g).contiguous()
        new_xyz = torch.randn(sum(m_list), 3, generator=g).contiguous()
        feat = torch.randn(sum(n_list), c, generator=g).contiguous()
        offset = torch.tensor(torch.cumsum(torch.tensor(n_list), 0), dtype=torch.int32)
        new_offset = torch.tensor(torch.cumsum(torch.tensor(m_list), 0), dtype=torch.int32)
        return xyz, new_xyz, feat, offset, new_offset

    def _check_fwd(self, name, nsample, xyz, new_xyz, feat, offset, new_offset, use_xyz=True):
        """融合主路径（idx=None）前向对拍: idx 逐位 + 值紧容差（NPU 侧 .cpu() 后比对）。"""
        with torch.no_grad():
            out, idx = queryandgroup_op(nsample, xyz.npu(), new_xyz.npu(), feat.npu(), None,
                                        offset.npu(), new_offset.npu(), use_xyz=use_xyz, return_indx=True)
        out, idx = out.cpu(), idx.cpu()
        expect, idx_expect = queryandgroup_golden(nsample, xyz, new_xyz, feat, None,
                                                  offset, new_offset, use_xyz=use_xyz, return_indx=True)
        self.assertTrue(bool(torch.equal(idx, idx_expect)), f"{name}: idx 逐位失配（主判据）")
        self.assertEqual(idx.dtype, torch.int32, f"{name}: idx dtype")
        self.assertTrue(bool(torch.allclose(out, expect, rtol=RTOL, atol=ATOL)),
                        f"{name}: value beyond rtol={RTOL}/atol={ATOL}")
        self.assertFalse(bool((torch.isnan(out) | torch.isinf(out)).any()), f"{name}: NaN/Inf")
        return out, idx

    def test_fused_padding_relcoord_startcoord(self):
        # TODO①: 批首 padding 行相对坐标 = xyz[start] − new_xyz（v2 startCoordBuf 承重验证）
        xyz, new_xyz, feat, offset, new_offset = self._make_data([2, 5], [1, 1], 3, 41)
        out, idx = self._check_fwd("fused_pad_relcoord", 4, xyz, new_xyz, feat, offset, new_offset)
        self.assertTrue(bool((idx[0, 2:] == 0).all()), "padding 槽 idx 须=批首 start=0")
        start_rel = xyz[0] - new_xyz[0]
        self.assertTrue(torch.equal(out[0, 2, :3], start_rel), "padding 行 rel=xyz[start]−q")
        self.assertTrue(torch.equal(out[0, 2, 3:], feat[0]), "padding 行 feat=feat[start] 重复行")

    def test_fused_empty_batch_mid_repeat_and_tail_zero(self):
        # TODO②: 非尾空批重复行（数值对拍）+ 尾空批防御置零（grad 态调用兼回归链路覆盖）
        xyz = torch.rand(7, 3, generator=torch.Generator().manual_seed(42)).contiguous()
        feat = torch.rand(7, 2, generator=torch.Generator().manual_seed(43)).contiguous()
        new_xyz = xyz[[0, 3, 5]].contiguous()
        offset_m = torch.tensor([3, 3, 7], dtype=torch.int32)
        new_offset = torch.tensor([1, 2, 3], dtype=torch.int32)
        out, idx = self._check_fwd("fused_mid_empty", 2, xyz, new_xyz, feat, offset_m, new_offset)
        self.assertTrue(bool((idx[1] == 3).all()), "中批空 padding idx=start=3（合法域）")
        out_t, idx_t = queryandgroup_op(2, xyz.npu(), new_xyz.npu(), feat.npu(), None,
                                        torch.tensor([3, 7, 7], dtype=torch.int32).npu(), new_offset.npu(),
                                        use_xyz=True, return_indx=True)
        idx_t = idx_t.cpu()
        oob = idx_t >= 7
        self.assertTrue(bool((out_t.cpu()[oob] == 0).all()), "尾空批 idx>=n 槽行须防御置零")
        self.assertTrue(bool((out_t.cpu()[~oob].abs().sum(-1) > 0).all()), "合法槽须非零")

    def test_fused_allzero_tie32_bitwise(self):
        # TODO③: 32 全零点全 tie 逐位（堆交换序列行内排列, 禁捷径判据）
        xyz = torch.zeros(32, 3)
        feat = (torch.arange(64, dtype=torch.float32).view(32, 2) + 1.0).contiguous()
        new_xyz = torch.zeros(1, 3)
        self._check_fwd("fused_allzero_tie32", 32, xyz, new_xyz, feat,
                        torch.tensor([32], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))

    def test_fused_nsample1_and_128_boundary(self):
        # TODO④: nsample=1 / nsample=128 边界对拍
        xyz, new_xyz, feat, offset, new_offset = self._make_data([6, 9], [3, 2], 4, 44)
        self._check_fwd("fused_nsample1", 1, xyz, new_xyz, feat, offset, new_offset)
        xyz, new_xyz, feat, offset, new_offset = self._make_data([7, 5], [1, 1], 3, 45)
        self._check_fwd("fused_nsample128", 128, xyz, new_xyz, feat, offset, new_offset)

    def test_fused_c_not_multiple_of_8(self):
        # TODO⑤: c=5/7 非 8 倍数（cAlign UB 槽）
        for c, tag in ((5, "c5"), (7, "c7")):
            xyz, new_xyz, feat, offset, new_offset = self._make_data([12, 8], [3, 2], c, 46)
            self._check_fwd(f"fused_{tag}_true", 4, xyz, new_xyz, feat, offset, new_offset, use_xyz=True)

    def test_fused_use_xyz_false_gather_only(self):
        # TODO⑥: use_xyz=false 纯 gather 分支（TilingKey=0）
        xyz, new_xyz, feat, offset, new_offset = self._make_data([12, 8], [3, 2], 5, 47)
        self._check_fwd("fused_gather_only", 4, xyz, new_xyz, feat, offset, new_offset, use_xyz=False)

    def test_fused_50run_idx_bitwise_stable(self):
        # TODO⑦: 50 连跑 idx 逐位稳定（连跑义务加严档; 每轮全新 .npu() 搬运）
        xyz, new_xyz, feat, offset, new_offset = self._make_data([6, 8], [2, 3], 5, 48)
        base_out = base_idx = None
        for run in range(self.NSAMPLE_STABILITY):
            with torch.no_grad():
                out, idx = queryandgroup_op(4, xyz.npu(), new_xyz.npu(), feat.npu(), None,
                                            offset.npu(), new_offset.npu(), use_xyz=True, return_indx=True)
            out, idx = out.cpu(), idx.cpu()
            if run == 0:
                base_out, base_idx = out, idx
            self.assertTrue(bool(torch.equal(out, base_out) and torch.equal(idx, base_idx)),
                            f"run{run}: 连跑逐位失配（KAG 竞态防御判据）")

    def test_fused_grad_vs_golden_autograd(self):
        # 修复回归: grad 态 + return_indx=False 融合路径 backward vs golden CPU autograd
        xyz, new_xyz, feat, offset, new_offset = self._make_data([6, 8], [3, 3], 5, 49)
        g = torch.Generator().manual_seed(50)
        out0 = queryandgroup_golden(4, xyz, new_xyz, feat, None, offset, new_offset, use_xyz=True)
        gout = torch.randn(out0.shape, generator=g, dtype=torch.float32)
        xyz_c = xyz.clone().requires_grad_(True)
        new_c = new_xyz.clone().requires_grad_(True)
        feat_c = feat.clone().requires_grad_(True)
        queryandgroup_golden(4, xyz_c, new_c, feat_c, None, offset, new_offset, use_xyz=True).backward(gout)
        xyz_n = xyz.npu().clone().requires_grad_(True)
        new_n = new_xyz.npu().clone().requires_grad_(True)
        feat_n = feat.npu().clone().requires_grad_(True)
        out_n = queryandgroup_op(4, xyz_n, new_n, feat_n, None, offset.npu(), new_offset.npu(), use_xyz=True)
        out_n.backward(gout.npu())
        for tag, gc, gn in (("grad_xyz", xyz_c.grad, xyz_n.grad),
                            ("grad_new_xyz", new_c.grad, new_n.grad),
                            ("grad_feat", feat_c.grad, feat_n.grad)):
            self.assertIsNotNone(gn, f"{tag}: NPU grad 缺失（回归）")
            self.assertTrue(bool(torch.allclose(gn.cpu(), gc, rtol=GRAD_RTOL, atol=GRAD_ATOL)),
                            f"{tag}: grad beyond rtol={GRAD_RTOL}/atol={GRAD_ATOL}")


if __name__ == "__main__":
    unittest.main()
