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

"""knn_query 冻结 golden (T5) + NPU kernel 精度对拍测试 (T6) — 合并文件。

═══ Part A: 冻结 golden 段 (原 tests/torch/golden_knn_query.py, T5 交付,
    md5 dc1782243819e2e927342a01b20b3ed8; 合并后随本文件冻结, 禁止修改期望值) ═══

基于 pypto-golden-generate skill 规范生成: torch + torch_npu 参考实现, 计算在 NPU 上执行
(无 NPU 硬件时回退 CPU)。作为 T6 NPU kernel 精度对拍与 T8-T10 优化回归的唯一冻结锚点
(OD-2/OD-5: 参考实现单一确定性路径)。

语义真源 (T1 operator_spec.yaml, locator 指向源码):
  - cu: /workspace/OP/Pointcept/libs/pointops/src/knn_query/knn_query_cuda_kernel.cu
  - py: /workspace/OP/Pointcept/libs/pointops/functions/query.py (v1 封装)

10 项语义清单:
  - ① batch 归属: get_bt_idx 线性扫描, bt = first i s.t. pt < new_offset[i]   (cu:45-56)
  - ② 源点区间: start = bt==0 ? 0 : offset[bt-1], end = offset[bt]
      (start 取自源点云 offset, batch 归属取自查询点 new_offset)              (cu:70-76)
  - ③ 遍历序 = 源码遍历序: i 从 start 到 end 全局递增, 先到先得               (cu:88)
  - ④ d2 = (dx²+dy²)+dz², fp32 逐 op 独立舍入, 无 FMA (T2 决策: 服务 tie-break 对拍) (cu:92)
  - ⑤ 大根堆 topk: 仅 d2 < 堆顶 严格小于才替换 (同距先到先得)                 (cu:93)
  - ⑥ reheap 逐机制复刻: 严格 > 早退, dist[root] > dist[child] 不成立即交换
      (相等也下沉, tie 排列由堆机制决定 = CUDA 语义)                          (cu:15-30)
  - ⑦ heap_sort 原地堆排序 → dist2/idx 按距离升序                             (cu:33-42)
  - ⑧ 哨兵 v1: idx = -1, dist2 = 1e10 (未满位/空 batch 升序排尾)              (cu:85-86)
  - ⑨ 缺省回退: new_xyz/new_offset 任一为 None → 两者同时回退 = xyz/offset    (py:14-16)
  - ⑩ 输出 (idx, dist2) 未开方; sqrt(dist2) 在 Python 封装层完成 (py:24), 本 golden 与
      kernel 输出对齐返回 dist2; nsample ∈ [1,128] 越界拒绝 (ValueError, T2 §e)

tie-break 声明:
  本 golden 逐机制复刻 CUDA 堆算法 (⑤⑥⑦含比较严格性与交换次序), d2 按无 FMA 约定逐 op
  计算。当 golden 与 kernel 的 d2 位级一致时 (T2 无 FMA 设计目标), idx/dist2 输出位级一致,
  含重复点 tie 场景 (tie 组内存活者与排列均由同一堆机制决定)。残留风险: 若 kernel 侧 d2
  舍入与 golden 不一致, tie 边界成员可能相差一位 → 对拍判据按 T6 gate G3: dist2 容差 +
  idx 集合一致性兜底。golden 不依赖 sort/topk 的缺省 tie 行为。

置信度: ⭐⭐⭐⭐ (已知算法 + 源码逐机制移植, 无等效单一 torch API;
手工推导已知解自测 + 不变量检查 + cdist 独立交叉验证通过)。

═══ Part B: T6 精度对拍测试 (原 tests/torch/test_knn_query.py) ═══

对拍契约:
  - 期望值唯一来源 = 本文件内嵌冻结 golden 段 knn_query_golden (OD-19 独立路径, 只读不修改);
    golden 返回 (idx, dist2) 未开方; kernel Python 封装返回 (idx int32, dist=sqrt(dist2) fp32),
    对拍时以 dist² 重建 kernel 侧 dist2 统一量纲（card 注意事项口径）。
  - 主判据 = idx 逐元素相等（golden_design.md §2 位级目标: golden 与 kernel 同无 FMA d2 约定时
    堆机制含 tie 排列位级一致）。
  - tie 兜底判据（golden_design.md §2 + T5 R2 W1 数值阈值落 gate）: 主判据不一致的行, 逐行
    idx 集合重合率 == 100% 且 dist2 逐值 |k-g| <= ATOL + RTOL*|g|（显式数值 RTOL=1e-5 / ATOL=1e-6）。
  - G3 = dist2 逐值 max_rel_err < 1e-5（float64 域, 分母下限 REL_FLOOR=1.0, g>=1 段为真相对误差;
    OD-11: ATOL=1e-6 远低于被检输出量级, 无全零掩蔽）。
  - 检出力（OD-11 / T4 冒烟 dist2 全零告警）: dist2 逐值比对 + fp64 坐标重建交叉核验 + 非零断言,
    杜绝"全零巧合"通过。

═══ 合并说明 ═══
  - golden 段自验证 (_validate: KA1-KA4 已知解 + P0 不变量 + 泛化 + 稳定性 + cdist 独立
    交叉验证) 转为用例 test_golden_self_validation, 期望值推导不依赖被测 kernel (OD-19)。
  - 原 test_golden_fingerprint 外部文件 md5 锚点因 golden 并入本文件而自引用失效, 已移除;
    冻结契约改由本文件 git 版本管理承载 (原 T5 golden md5 见 Part A 标题)。

运行（OD-3 /tmp 中立 cwd + PYTHONPATH 仓根前置, site-packages 陈旧 wheel 遮蔽消解）:
  cd /tmp/opencode && PYTHONPATH=/workspace/OP/OmniDriveOps-main/opp/drive-ops \\
    /usr/local/python3.12.13/bin/python3 -m pytest \\
    /workspace/OP/OmniDriveOps-main/opp/drive-ops/tests/torch/test_knn_query.py -v -s -p no:cacheprovider
"""
import json
import os

import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving

# ════════════════════════════════════════════════════════════════════════
# Part A: 冻结 golden 段 (T5 交付原样并入, 禁止修改期望值)
# ════════════════════════════════════════════════════════════════════════

_DEVICE = None
_HAS_NPU = False

try:
    import torch_npu
    _HAS_NPU = torch.npu.is_available() and torch.npu.device_count() > 0
except ImportError:
    raise ImportError(
        "torch_npu is not installed. Please install it first:\n"
        "  pip install torch_npu"
    )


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


def _reheap(dist, idx, k):
    """逐机制复刻 cu:15-30 reheap (大根堆下沉, dist/idx 同步交换)。

    严格 > 早退 (cu:23); dist[root] > dist[child] 不成立 (含相等) 即交换,
    tie 排列由堆机制决定, 与 CUDA 逐字节同构。
    """
    root = 0
    child = 1
    while child < k:
        if child + 1 < k and dist[child + 1] > dist[child]:
            child += 1
        if dist[root] > dist[child]:
            return
        dist[root], dist[child] = dist[child], dist[root]
        idx[root], idx[child] = idx[child], idx[root]
        root, child = child, child * 2 + 1


def _heap_topk(d2_list, start, nsample):
    """逐机制复刻 cu:84-99 主循环 + cu:33-42 heap_sort。

    哨兵 v1 (cu:85-86): dist=1e10 / idx=-1; 仅 d2 < 堆顶 严格小于替换 (cu:93);
    heap_sort i 从 k-1 到 1 (cu:36), 输出升序, 哨兵排尾。
    d2_list 为 fp32 精确值 (tolist 无精度损失), Python float 比较与 fp32 比较等价。
    """
    best_dist = [1e10] * nsample
    best_idx = [-1] * nsample
    for i, d2 in enumerate(d2_list):
        if d2 < best_dist[0]:
            best_dist[0] = d2
            best_idx[0] = start + i
            _reheap(best_dist, best_idx, nsample)
    for i in range(nsample - 1, 0, -1):
        best_dist[0], best_dist[i] = best_dist[i], best_dist[0]
        best_idx[0], best_idx[i] = best_idx[i], best_idx[0]
        _reheap(best_dist, best_idx, i)
    return best_idx, best_dist


def knn_query_golden(nsample, xyz, offset, new_xyz=None, new_offset=None):
    """KNN query golden (torch + torch_npu, NPU 执行, 确定性冻结路径)。

    Args:
        nsample: int, 近邻个数 k, 1 <= nsample <= 128 (越界 ValueError, T2 §e)。
        xyz: (n, 3) float32, 全 batch 拼接源点云。
        offset: (b,) int32/int64, 源点云累计 end 索引, offset[-1] == n。
        new_xyz: (m, 3) float32, 查询点; None 时与 new_offset 一起回退为 xyz/offset (⑨)。
        new_offset: (b,) int32/int64, 查询点累计 end 索引, new_offset[-1] == m。

    Returns:
        (idx, dist2):
          idx:   (m, nsample) int32   NPU tensor, 全局源点索引, 按距离升序, 未满位 -1。
          dist2: (m, nsample) float32 NPU tensor, 平方欧氏距离 (未开方), 未满位 1e10。
    """
    nsample = int(nsample)
    if nsample < 1 or nsample > 128:
        raise ValueError(f"nsample must be in [1, 128], got {nsample}")
    device = _get_device()

    if xyz.dtype != torch.float32:
        raise ValueError(f"xyz must be float32, got {xyz.dtype}")
    xyz = xyz.to(device).contiguous()
    # 入口 .int() 口径 (py:22: knn_query_cuda(..., offset.int(), new_offset.int(), ...))
    offset = offset.to(device).to(torch.int32).contiguous()

    if new_xyz is None or new_offset is None:  # ⑨ 两值同时回退 (py:14-16)
        new_xyz, new_offset = xyz, offset
    if new_xyz.dtype != torch.float32:
        raise ValueError(f"new_xyz must be float32, got {new_xyz.dtype}")
    new_xyz = new_xyz.to(device).contiguous()
    new_offset = new_offset.to(device).to(torch.int32).contiguous()

    m = int(new_xyz.shape[0])
    off = offset.tolist()
    new_off = new_offset.tolist()

    idx_rows = []
    dist_rows = []
    for pt in range(m):
        bt = 0
        while pt >= new_off[bt]:  # ① 线性扫描 (cu:45-56)
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]  # ② (cu:71-76)
        end = off[bt]
        if end > start:
            # ④ 逐 op 独立舍入, 加法结合序 (dx²+dy²)+dz² 与 cu:92 一致, 无 FMA
            dx = new_xyz[pt, 0] - xyz[start:end, 0]
            dy = new_xyz[pt, 1] - xyz[start:end, 1]
            dz = new_xyz[pt, 2] - xyz[start:end, 2]
            d2 = dx * dx + dy * dy
            d2 = d2 + dz * dz
            row_idx, row_dist = _heap_topk(d2.tolist(), start, nsample)
        else:
            # 空 batch (start == end): 内层循环不执行, 输出全哨兵 (⑧; heap_sort 对
            # 全等 1e10 哨兵的交换次序不影响结果, 直接取哨兵行, 与 cu:84-99 等价)
            row_idx = [-1] * nsample
            row_dist = [1e10] * nsample
        idx_rows.append(row_idx)
        dist_rows.append(row_dist)

    if m == 0:
        idx = torch.empty((0, nsample), dtype=torch.int32, device=device)
        dist2 = torch.empty((0, nsample), dtype=torch.float32, device=device)
    else:
        idx = torch.tensor(idx_rows, dtype=torch.int32, device=device)
        dist2 = torch.tensor(dist_rows, dtype=torch.float32, device=device)
    return idx, dist2  # ⑩ 未开方; sqrt 在 Python 封装层 (py:24)


def _make_inputs(device):
    """构造 P0 典型输入 (TC1 口径: b=2, n=2048, m=256, 云尺寸 1000/1048 不等, k=16)。

    CPU 固定种子生成后显式 .to(device): 跨设备/跨运行位级一致 (无随机性)。

    Returns:
        (args_list, kwargs_dict): args_list 按 knn_query_golden 签名顺序
        (nsample 为首个位置参数, 标量亦按位传递)。
    """
    dev = torch.device(device) if device is not None else _get_device()
    g = torch.Generator().manual_seed(0)
    cloud1 = torch.rand(1000, 3, generator=g) * 10
    cloud2 = torch.randn(1048, 3, generator=g)
    xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
    offset = torch.tensor([1000, 2048], dtype=torch.int32)
    new_xyz = xyz[:256].contiguous()
    new_offset = torch.tensor([128, 256], dtype=torch.int32)
    return [16, xyz.to(dev), offset.to(dev), new_xyz.to(dev), new_offset.to(dev)], {}


def _check_invariants(name, idx, dist2, xyz, new_xyz, off, new_off, nsample):
    """值域/结构不变量检查 (skill §6 值域检查项)。"""
    m = idx.shape[0]
    assert idx.shape == (m, nsample) and dist2.shape == (m, nsample), f"{name}: shape"
    assert idx.dtype == torch.int32 and dist2.dtype == torch.float32, f"{name}: dtype"
    assert bool(torch.isfinite(dist2).all()), f"{name}: NaN/Inf in dist2"
    assert bool((dist2 >= 0).all()), f"{name}: dist2 < 0"
    # ⑧ 哨兵一致性: idx==-1 ⟺ dist2==1e10 (fp32 1e10 精确可表示)
    is_sent = idx == -1
    is_1e10 = dist2 == 1e10
    assert bool((is_sent == is_1e10).all()), f"{name}: sentinel mismatch idx<->dist2"
    # ⑦ 行内升序 (非降)
    assert bool((dist2[:, 1:] >= dist2[:, :-1]).all()), f"{name}: dist2 not ascending"
    # ①② 成员性: 非哨兵 idx ∈ [start, end)
    for pt in range(m):
        bt = 0
        while pt >= new_off[bt]:
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]
        end = off[bt]
        row = idx[pt].to(torch.int64)
        in_cloud = (row >= start) & (row < end)
        assert bool((in_cloud | (row == -1)).all()), f"{name}: pt {pt} idx out of cloud"
    # d2 一致性: dist2[pt,j] == ||new_xyz[pt] - xyz[idx[pt,j]]||² (float64 重算)
    if m > 0:
        flat = idx.reshape(-1).to(torch.int64)
        valid = flat >= 0
        if bool(valid.any()):
            gath = xyz.to(torch.float64)[flat[valid]]
            ref = (new_xyz.to(torch.float64)[:, None, :]
                   .expand(m, nsample, 3).reshape(-1, 3)[valid])
            d2 = ((gath - ref) ** 2).sum(-1)
            got = dist2.reshape(-1).to(torch.float64)[valid]
            assert torch.allclose(d2, got, rtol=1e-5, atol=1e-3), f"{name}: d2 inconsistent"


def _validate():
    """skill §6 验证: 已知解(手工推导, OD-19) → 典型 → 泛化 → 值域 → 稳定性 → API 对比。"""
    device = _get_device()
    print("=" * 60)
    print("knn_query_golden 验证报告")
    print("=" * 60)
    print(f"Device: {device}")

    # -- 1. 已知解验证 (手工推导期望值, 独立重算, 禁止被测实现反推 — OD-19) --
    print("\n[已知解验证 (手工推导)]")
    # KA1: tie(重复点 d2=49×2) + 未满位哨兵 + 多 batch; 堆机制决定 tie 排列 [4,3]
    #   推导: q0=[0,0,0] 对 [0,0,0],[1,0,0],[0,2,0] → d2=0,1,4 <4哨兵;
    #         q1=[10,0,0] 对 [3,0,0],[3,0,0],[0,0,4] → d2=49,49,116;
    #         堆模拟 (逐机制): 交换序得 tie 排列 idx=[4,3], 末位哨兵。
    xyz = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [3, 0, 0], [3, 0, 0], [0, 0, 4]],
        dtype=torch.float32, device=device)
    idx, dist2 = knn_query_golden(
        4, xyz, torch.tensor([3, 6], dtype=torch.int32, device=device),
        torch.tensor([[0, 0, 0], [10, 0, 0]], dtype=torch.float32, device=device),
        torch.tensor([1, 2], dtype=torch.int32, device=device))
    assert idx.tolist() == [[0, 1, 2, -1], [4, 3, 5, -1]], f"KA1 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0, 1.0, 4.0, 1e10], [49.0, 49.0, 116.0, 1e10]], \
        f"KA1 dist2: {dist2.tolist()}"
    print("  KA1 tie+未满+多batch (nsample=4) ................. ✓ PASS")

    # KA2: 缺省回退 (new_xyz/new_offset 同时回退) + 自身 NN d2=0 + nsample=1 下界
    #   推导: p0=(0,0,0),p1=(1,1,1),p2=(-1,0,0); 各查询最近邻均为自身, d2=0。
    xyz = torch.tensor([[0, 0, 0], [1, 1, 1], [-1, 0, 0]], dtype=torch.float32, device=device)
    idx, dist2 = knn_query_golden(1, xyz, torch.tensor([3], dtype=torch.int32, device=device))
    assert idx.tolist() == [[0], [1], [2]], f"KA2 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0], [0.0], [0.0]], f"KA2 dist2: {dist2.tolist()}"
    print("  KA2 缺省回退+自NN+k=1 (nsample=1) .................. ✓ PASS")

    # KA3: 空 batch (offset=[2,2,4]) 全哨兵行 + 未满位升序排尾
    #   推导: q0 对 [0,2): d2=0,1 → [0,1,-1]/[0,1,1e10]; q1 空 batch → 全哨兵;
    #         q2=[4,0,0] 对 [5,0,0],[5,1,0]: d2=1,2 → [2,3,-1]/[1,2,1e10]。
    xyz = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [5, 0, 0], [5, 1, 0]], dtype=torch.float32, device=device)
    idx, dist2 = knn_query_golden(
        3, xyz, torch.tensor([2, 2, 4], dtype=torch.int32, device=device),
        torch.tensor([[0, 0, 0], [99, 99, 99], [4, 0, 0]], dtype=torch.float32, device=device),
        torch.tensor([1, 2, 3], dtype=torch.int32, device=device))
    assert idx.tolist() == [[0, 1, -1], [-1, -1, -1], [2, 3, -1]], f"KA3 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0, 1.0, 1e10], [1e10, 1e10, 1e10], [1.0, 2.0, 1e10]], \
        f"KA3 dist2: {dist2.tolist()}"
    print("  KA3 空 batch 全哨兵 (nsample=3) .................... ✓ PASS")

    # nsample 越界拒绝
    try:
        knn_query_golden(129, torch.zeros(1, 3, device=device),
                         torch.tensor([1], dtype=torch.int32, device=device))
        raise AssertionError("nsample=129 must raise")
    except ValueError:
        pass
    print("  KA4 nsample 越界拒绝 (129) ......................... ✓ PASS")

    # -- 2. 典型 case 验证 (P0: TC1 口径) --
    print("\n[典型 case 验证]")
    args, kwargs = _make_inputs(device)
    nsample, xyz, offset, new_xyz, new_offset = args
    idx, dist2 = knn_query_golden(*args, **kwargs)
    off = offset.tolist()
    new_off = new_offset.tolist()
    _check_invariants("P0", idx, dist2, xyz, new_xyz, off, new_off, nsample)
    print(f"  P0 n=2048,m=256,b=2,k=16 shape/dtype/值域 ......... ✓ PASS")

    # -- 3. 泛化 case 验证 (nsample 边界 1/128, b=1/3, m=1) --
    print("\n[泛化 case 验证]")
    g = torch.Generator().manual_seed(1)
    for name, n, b_sizes, m_sizes, k in [
        ("gen1 k=1 下界", 512, [512], [64], 1),
        ("gen2 k=128 上界", 2048, [2048], [16], 128),
        ("gen3 b=3", 400, [100, 250, 400], [50, 120, 192], 8),
        ("gen4 m=1 单点", 300, [300], [1], 10),
    ]:
        xyz = torch.randn(n, 3, generator=g).to(device).contiguous()
        offset = torch.tensor([sum(b_sizes[:i + 1]) for i in range(len(b_sizes))],
                              dtype=torch.int32, device=device)
        m = m_sizes[-1]
        new_xyz = xyz[:: max(n // m, 1)][:m].contiguous() if n >= m else xyz.contiguous()
        new_offset = torch.tensor([sum(m_sizes[:i + 1]) for i in range(len(m_sizes))],
                                  dtype=torch.int32, device=device)
        idx, dist2 = knn_query_golden(k, xyz, offset, new_xyz, new_offset)
        _check_invariants(name, idx, dist2, xyz, new_xyz,
                          offset.tolist(), new_offset.tolist(), k)
        print(f"  {name} (n={n}, b={len(b_sizes)}, m={m}) ............ ✓ PASS")

    # -- 4. 数值稳定性 + 确定性检查 --
    print("\n[数值稳定性检查]")
    # 大值坐标 (d2 ~ 3e6 << 1e10, 哨兵仍有效)
    xyz = torch.rand(64, 3, generator=g).to(device) * 1000.0
    idx, dist2 = knn_query_golden(8, xyz, torch.tensor([64], dtype=torch.int32, device=device))
    assert bool(torch.isfinite(dist2).all()) and bool((dist2 < 1e10).all()), "大值坐标"
    print("  大值坐标 (×1000) ................................... ✓ PASS")
    # 全重复点 (极端 tie): 前 k 个遍历序点存活, d2 全 0
    xyz = torch.zeros(32, 3, device=device)
    idx, dist2 = knn_query_golden(8, xyz, torch.tensor([32], dtype=torch.int32, device=device))
    assert set(idx[0].tolist()) == set(range(8)) and bool((dist2 == 0).all()), "全重复点 tie"
    print("  全重复点极端 tie (32 点同坐标) ..................... ✓ PASS")
    # 确定性: 同输入两次执行位级一致 (OD-2/OD-5)
    args, _ = _make_inputs(device)
    idx_a, dist2_a = knn_query_golden(*args)
    idx_b, dist2_b = knn_query_golden(*args)
    assert torch.equal(idx_a, idx_b) and torch.equal(dist2_a, dist2_b), "确定性"
    print("  确定性 (双跑位级一致) .............................. ✓ PASS")

    # -- 5. API 对比 (torch.cdist 独立交叉验证, CPU float64) --
    print("\n[API 对比]")
    args, _ = _make_inputs(device)
    nsample, xyz, offset, new_xyz, new_offset = args
    idx, dist2 = knn_query_golden(*args)
    off = offset.cpu().tolist()
    new_off = new_offset.cpu().tolist()
    dmat = torch.cdist(new_xyz.cpu().to(torch.float64),
                       xyz.cpu().to(torch.float64), p=2) ** 2  # (m, n)
    for pt in range(new_xyz.shape[0]):
        bt = 0
        while pt >= new_off[bt]:
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]
        end = off[bt]
        seg_sorted = dmat[pt, start:end].sort().values[:nsample]
        assert torch.allclose(seg_sorted, dist2[pt].cpu().to(torch.float64),
                              rtol=1e-5, atol=1e-6), f"cdist value mismatch at pt {pt}"
    print("  torch.cdist 独立交叉验证 (P0 全部查询点) ........... ✓ PASS")

    print("\n" + "=" * 60)
    print("✅ 所有验证通过")
    print("=" * 60)


# ════════════════════════════════════════════════════════════════════════
# Part B: T6 精度对拍测试 (NPU knn_query kernel vs 上方冻结 golden)
# ════════════════════════════════════════════════════════════════════════

RTOL = 1e-5
ATOL = 1e-6
REL_FLOOR = 1.0
REL_LIMIT = 1e-5
SQRT_SENTINEL = 1e5  # sqrt(1e10)=1e5, fp32 精确可表示（1e10=5^10*2^10）
RESULTS_PATH = os.environ.get("T6_RESULT_JSON", "/tmp/opencode/t6_acc_results.json")
_RESULTS = []


def _dump_results():
    try:
        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(_RESULTS, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


class TestKnnQueryAccuracy(TestCase):
    """card 用例 ①-⑦ + nsample=128 上界 + golden 段自验证（冻结契约由本文件 git 版本承载）。"""

    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    # ---------- 内部工具 ----------

    def _record(self, **kw):
        _RESULTS.append(kw)
        _dump_results()
        print(f"[T6] {json.dumps(kw, ensure_ascii=False)}")

    def _check_case(self, name, nsample, xyz, offset, new_xyz=None, new_offset=None,
                    expect_nonzero=True):
        """单用例完整对拍。输入均为 CPU 固定种子张量（OD-20 参数化构造, 跨运行确定）。"""
        m = new_xyz.shape[0] if new_xyz is not None else xyz.shape[0]
        # kernel（Python 封装契约: idx int32 / dist=sqrt(dist2) fp32; 缺省回退在封装内）
        idx, dist = ad_driving.knn_query(
            nsample, xyz.npu(), offset,
            new_xyz.npu() if new_xyz is not None else None, new_offset)
        # golden（冻结 T5 参考实现, 返回 dist2 未开方, 内部自迁移设备）
        g_idx, g_dist2 = knn_query_golden(nsample, xyz, offset, new_xyz, new_offset)
        g_idx_c = g_idx.cpu()
        g_d2 = g_dist2.cpu().double()

        # A1 shape/dtype
        self.assertEqual(idx.shape, (m, nsample), name)
        self.assertEqual(dist.shape, (m, nsample), name)
        self.assertEqual(idx.dtype, torch.int32, name)
        self.assertEqual(dist.dtype, torch.float32, name)
        self.assertEqual(g_idx_c.dtype, torch.int32, name)
        self.assertEqual(g_d2.dtype, torch.float64, name)

        # A2 量纲统一: kernel dist2 = dist² 重建（float64 域比较）
        dist_c = dist.cpu()
        k_d2 = dist_c.double() ** 2
        k_idx_c = idx.cpu()

        # A3 哨兵一致性: idx==-1 ⟺ dist≈sqrt(1e10)=1e5（wrapper 契约: 以 idx 判别哨兵）
        sent_k = k_idx_c == -1
        self.assertTrue(bool((sent_k == ((dist_c - SQRT_SENTINEL).abs() <= 1e-3)).all()),
                        f"{name}: sentinel mismatch idx<->dist")

        # A4 行内非降（升序语义, golden_design 对照表 #7）
        self.assertTrue(bool((dist_c[:, 1:] >= dist_c[:, :-1] - 1e-6).all()),
                        f"{name}: dist not ascending")

        # A5 idx 主判据: 逐元素相等（位级目标）; 不一致行走兜底判据（集合 100% + dist2 容差）
        exact = bool(torch.equal(k_idx_c, g_idx_c))
        rows_fb = 0
        criterion = "idx_elementwise_exact"
        if not exact:
            criterion = "idx_set_100pct+dist2_tol_fallback"
            bad = (k_idx_c != g_idx_c).any(dim=1).nonzero(as_tuple=True)[0].tolist()
            for pt in bad:
                self.assertEqual(sorted(k_idx_c[pt].tolist()), sorted(g_idx_c[pt].tolist()),
                                 f"{name}: row {pt} idx set mismatch (fallback failed)")
            rows_fb = len(bad)

        # A6 dist2 逐值比对（T4 冒烟全零告警的逐值复核）+ max_rel_err（G3 阈值 1e-5）
        rel = (k_d2 - g_d2).abs() / g_d2.abs().clamp_min(REL_FLOOR)
        max_rel = float(rel.max())
        self.assertTrue(bool((rel < REL_LIMIT).all()),
                        f"{name}: dist2 max_rel_err {max_rel:.3e} >= {REL_LIMIT}")
        self.assertTrue(torch.allclose(k_d2, g_d2, rtol=RTOL, atol=ATOL),
                        f"{name}: dist2 allclose(rtol={RTOL}, atol={ATOL}) failed")

        # A7 检出力（OD-11 非"全零巧合"）: fp64 坐标重建 dist2 交叉核验 + 非零断言
        flat = k_idx_c.reshape(-1).to(torch.int64)
        valid = flat >= 0
        if bool(valid.any()):
            q = (new_xyz if new_xyz is not None else xyz).double()
            ref = q[:, None, :].expand(m, nsample, 3).reshape(-1, 3)[valid]
            d2_ref = ((xyz.double()[flat[valid]] - ref) ** 2).sum(-1)
            self.assertTrue(
                torch.allclose(k_d2.reshape(-1)[valid], d2_ref, rtol=1e-5, atol=1e-3),
                f"{name}: dist2 inconsistent with fp64 coordinate reconstruction")
            if expect_nonzero:
                self.assertGreater(float(k_d2.reshape(-1)[valid].max()), 0.0,
                                   f"{name}: all-zero dist2 (detection-power guard)")

        # A8 成员性: 非哨兵 idx ∈ [start, end)（batch 归属 ①②语义）
        off_l = offset.to(torch.int64).tolist()
        new_off_l = (new_offset if new_offset is not None else offset).to(torch.int64).tolist()
        for pt in range(m):
            bt = 0
            while pt >= new_off_l[bt]:
                bt += 1
            start = 0 if bt == 0 else off_l[bt - 1]
            end = off_l[bt]
            row = k_idx_c[pt].to(torch.int64)
            self.assertTrue(bool((((row >= start) & (row < end)) | (row == -1)).all()),
                            f"{name}: pt {pt} idx out of cloud [{start}, {end})")

        self._record(case=name, criterion=criterion, rows_fallback=rows_fb,
                     max_rel_err=round(max_rel, 12), exact_idx=exact,
                     n_rows=m, nsample=nsample)
        return exact

    # ---------- 用例（card ①-⑦ 顺序, 大规模最后） ----------

    def test_golden_self_validation(self):
        # golden 段自验证 (原 golden_knn_query.py _validate): KA1-KA4 已知解 +
        # P0 不变量 + 泛化 + 稳定性 + cdist 独立交叉验证 (OD-19: 不依赖被测 kernel)
        _validate()
        self._record(case="golden_self_validation", verified=True)

    def test_small_basic_determinism(self):
        # card ①: 小规模基本 n=12, m=4, nsample=3 单 batch + 确定性（同输入双跑位级一致）
        g = torch.Generator().manual_seed(11)
        xyz = torch.randn(12, 3, generator=g).contiguous()
        offset = torch.tensor([12], dtype=torch.int32)
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        self._check_case("small_basic n=12,m=4,nsample=3", 3, xyz, offset, new_xyz, new_offset)
        idx_a, dist_a = ad_driving.knn_query(3, xyz.npu(), offset, new_xyz.npu(), new_offset)
        idx_b, dist_b = ad_driving.knn_query(3, xyz.npu(), offset, new_xyz.npu(), new_offset)
        self.assertTrue(torch.equal(idx_a.cpu(), idx_b.cpu())
                        and torch.equal(dist_a.cpu(), dist_b.cpu()),
                        "determinism: repeated runs differ")
        self._record(case="small_basic_determinism", verified=True)

    def test_multi_batch_uneven(self):
        # card ②: 多 batch b=3 不等长 offset（采样率不等）
        g = torch.Generator().manual_seed(1)
        xyz = torch.randn(400, 3, generator=g).contiguous()
        offset = torch.tensor([100, 250, 400], dtype=torch.int32)
        new_xyz = xyz[::2][:192].contiguous()
        new_offset = torch.tensor([50, 120, 192], dtype=torch.int32)
        self._check_case("multi_batch b=3 uneven", 8, xyz, offset, new_xyz, new_offset)

    def test_default_fallback(self):
        # card ③: new_xyz/new_offset 缺省回退（py:14-16 两值同时回退 = 自身 kNN, 自 NN d2=0）
        g = torch.Generator().manual_seed(12)
        xyz = torch.randn(300, 3, generator=g).contiguous()
        offset = torch.tensor([300], dtype=torch.int32)
        self._check_case("default_fallback new_xyz=None", 5, xyz, offset)
        idx, dist = ad_driving.knn_query(5, xyz.npu(), offset)
        self.assertLess(float(dist[:, 0].abs().max()), 1e-6,
                        "self nearest-neighbor dist must be 0 under fallback")

    def test_nsample_one_boundary(self):
        # card ④: nsample=1 下界（最近邻）。new_xyz ⊂ xyz → 自身 NN d2=0 合法全零，
        # expect_nonzero=False（fp64 坐标重建仍生效, 检出力由重建核验承担）
        g = torch.Generator().manual_seed(3)
        xyz = torch.randn(512, 3, generator=g).contiguous()
        offset = torch.tensor([512], dtype=torch.int32)
        new_xyz = xyz[:64].contiguous()
        new_offset = torch.tensor([64], dtype=torch.int32)
        self._check_case("nsample=1 boundary", 1, xyz, offset, new_xyz, new_offset,
                         expect_nonzero=False)

    def test_nsample_gt_points_sentinel(self):
        # card ⑤: nsample 大于 batch 点数（哨兵 1e10 路径）+ 空 batch 行（全哨兵, golden KA3 场景）
        g = torch.Generator().manual_seed(2)
        xyz = torch.randn(5, 3, generator=g).contiguous()
        offset = torch.tensor([5], dtype=torch.int32)
        new_xyz = torch.randn(1, 3, generator=g).contiguous()
        new_offset = torch.tensor([1], dtype=torch.int32)
        self._check_case("nsample(8)>points(5) sentinel", 8, xyz, offset, new_xyz, new_offset)
        xyz2 = torch.randn(5, 3, generator=g).contiguous()
        offset2 = torch.tensor([2, 2, 5], dtype=torch.int32)
        new_xyz2 = xyz2[:3].contiguous()
        new_offset2 = torch.tensor([1, 2, 3], dtype=torch.int32)
        self._check_case("empty_batch sentinel row", 4, xyz2, offset2, new_xyz2, new_offset2)

    def test_large_scale_scannet(self):
        # card ⑥: 大规模随机 n=100000 (≥10000), m=5000 (≥2000), nsample=32
        # （ScanNet 规模 TC7, 跨 chunk: batch 点数 > CHUNK=2048; golden 为分钟级 Python 堆循环）
        g = torch.Generator().manual_seed(5)
        cloud1 = torch.randn(40000, 3, generator=g) * 2
        cloud2 = torch.randn(60000, 3, generator=g) * 2 + torch.tensor([10.0, 0.0, 0.0])
        xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
        offset = torch.tensor([40000, 100000], dtype=torch.int32)
        new_xyz = xyz[::20][:5000].contiguous()
        new_offset = torch.tensor([2500, 5000], dtype=torch.int32)
        self._check_case("large_scale n=100000,m=5000,nsample=32", 32, xyz, offset,
                         new_xyz, new_offset)

    def test_tie_duplicates(self):
        # card ⑦: 重复坐标 tie 场景——主判据逐元素相等; 若 d2 舍入差异致 tie 排列不同,
        # 按 golden_design.md §2 声明的兜底判据（集合一致 + dist2 容差）判定, 禁止放宽 dist 判据
        base = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
        pts = [base,
               torch.tensor([0.0, 1.0, 0.0]),
               torch.tensor([0.0, 0.0, 1.0]),
               base.clone(),
               torch.tensor([0.0, 0.0, 0.0]),
               base.clone()]
        xyz = torch.stack(pts, dim=0).contiguous()
        offset = torch.tensor([6], dtype=torch.int32)
        new_xyz = torch.zeros(2, 3, dtype=torch.float32).contiguous()
        new_offset = torch.tensor([2], dtype=torch.int32)
        exact = self._check_case("tie duplicate_coords k=6", 6, xyz, offset, new_xyz, new_offset)
        idx, dist = ad_driving.knn_query(6, xyz.npu(), offset, new_xyz.npu(), new_offset)
        self.assertEqual(int(idx[0, 0].item()), 4, "origin point must be nearest (d2=0 unique)")
        self.assertLess(float(dist[0, 0].item()), 1e-6)
        # 极端 tie: 32 个位级重复点, k=8 → 存活集 = 遍历序前 8 点（T5 自测口径）, d2 全 0
        xyz0 = torch.zeros(32, 3, dtype=torch.float32).contiguous()
        offset0 = torch.tensor([32], dtype=torch.int32)
        new_xyz0 = torch.zeros(1, 3, dtype=torch.float32).contiguous()
        new_offset0 = torch.tensor([1], dtype=torch.int32)
        self._check_case("tie all_zero_32pts k=8", 8, xyz0, offset0, new_xyz0, new_offset0,
                         expect_nonzero=False)
        idx0, _ = ad_driving.knn_query(8, xyz0.npu(), offset0, new_xyz0.npu(), new_offset0)
        self.assertEqual(sorted(idx0[0].cpu().tolist()), list(range(8)),
                         "all-zero tie survivors must be first-8 traversal-order points")
        self._record(case="tie_duplicates", subcase1_exact=exact, subcase2_set_verified=True)

    def test_nsample_max_128(self):
        # 补充: nsample=128 上界（堆容量满配, golden 契约 [1,128]）
        g = torch.Generator().manual_seed(4)
        xyz = torch.randn(2048, 3, generator=g).contiguous()
        offset = torch.tensor([2048], dtype=torch.int32)
        new_xyz = xyz[:16].contiguous()
        new_offset = torch.tensor([16], dtype=torch.int32)
        self._check_case("nsample=128 upper bound", 128, xyz, offset, new_xyz, new_offset)


if __name__ == "__main__":
    run_tests()
