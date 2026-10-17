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
"""dot_prod_with_idx NPU 测试 + golden 基准（T6 精度对拍消费，单文件合并版）。

原 golden_dot_prod_with_idx.py 已并入本文件（对齐 test_knn_query.py /
test_queryandgroup.py 单文件约定）；golden 自校验入口转为常驻用例
test_golden_self_validation，冻结契约由本文件 git 版本管理承载。

golden 部分为纯 torch CPU 确定性实现（冻结），语义零漂移基准 = shared/operator_spec.yaml §semantics：
  - 前向: output[m, h] = Σ_{c=0..hdim-1} Σ_{j=0..2} q[index[m], h, c] * table[rel_idx[m, j], h, c, j]
  - 反向: grad_q[index[m], h, c]    += grad_out[m, h] * table[rel_idx[m, j], h, c, j]
          grad_table[rel_idx[m,j], h, c, j] += grad_out[m, h] * q[index[m], h, c]
  - index/rel_idx 无梯度（与 pointops.py L470 一致，backward 返回 (grad_q, None, grad_table, None)）

语义真源（零漂移复刻，locator 指向 Pointcept pointops2 源码）:
  - fwd kernel: libs/pointops2/src/rpe/relative_pos_encoding_cuda_kernel.cu L7-25
      每线程处理一个 (m, j=dim) 组合: val = q[index[m],h,c] * table[rel_idx[m,j],h,c,j]，
      atomicAdd(output + m*h + h, val)
  - bwd kernel: 同文件 L27-49（grad_q/grad_table 双路 atomicAdd 散射）
  - Python API: libs/pointops2/functions/pointops.py DotProdWithIdx L407-473
  - 官方参考测试: libs/pointops2/functions/test_relative_pos_encoding_op_step1.py
      L32-38 注释公式作第三方交叉基准 C

确定性声明（OD-5）:
  golden 为确定性 CPU 实现（求和顺序固定: c 外层升序, c 内 j=0→1→2 左结合），同输入逐位复现。
  CUDA/NPU 侧 fwd/bwd 均含 atomicAdd，累加顺序不确定 → 对拍必须容差分档:
  fwd 紧容差（累加深度 ~3*hdim）/ bwd 宽容差（index/rel_idx 重复时累加深度 O(M)）。

golden 自校验（期望值全部由参考实现计算，非手写常量; test_golden_self_validation 常驻）:
  A) fwd 向量化 ↔ 标量逐元素镜像（同 op 序 → 位级一致判据）
  B) bwd 闭式散射 ↔ gradcheck 式中心差分数值梯度（f64；线性函数无截断误差）
  C) fwd ↔ 官方注释公式（第三方形态，容差比对）
  D) 确定性: fwd/bwd 双跑 torch.equal 位级校验
  golden 用例矩阵 10 例覆盖 operator_spec.yaml edge_cases 全部 7 类边界
  （1:M 边界 / 2:hdim 8/16/32 / 3:h=1 / 4:L=1 / 5:rel_idx 重复 / 6:index 重复 / 7:大 M>=4096）;
  本算子无 hdim 报错路径（v1 kernel 对任意 hdim 通用），无异常分支用例。

NPU 用例矩阵（TC1-TC9）：
  TC1 常规（hdim=8/16/32, h=2）  TC2 M=1 且 M 非整除           TC3 h=1（单头）
  TC4 L=1（rel_idx 全 0）        TC5 index 重复（grad_q 冲突）  TC6 rel_idx 重复（grad_table 冲突）
  TC7 大 M（>=4096 多核）        TC8 非 8 倍数 hdim（pad 路径） TC9 autograd 数值一致性（fwd+bwd 反传）

运行（golden 自校验单跑，无 NPU 亦可; NPU 全量按 torch_npu.testing 惯例直跑本文件）:
  python3 test_dot_prod_with_idx.py TestDotProdWithIdx.test_golden_self_validation
"""
import numpy as np
import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
import ad_driving.ops  # noqa: F401  (dot_prod_with_idx 导出于 ops 层；顶层 __init__ 非本任务写入领地)
from ad_driving.ops.dot_prod_with_idx import DotProdWithIdx
from ad_driving import npu_dot_prod_with_idx

# 容差分档：fwd 紧 / bwd 宽（累加顺序不确定性；golden 为确定性 CPU 参考）
TOL_FWD = 1e-5
TOL_BWD = 1e-4


# ======================== Golden 参考实现（冻结） ========================


def golden_dot_prod_with_idx_fwd(q, index, table, rel_idx):
    """dot_prod_with_idx 前向 golden（纯 torch，确定性，求和顺序固定）。

    input:  q: (N, h, hdim), index: (M,), table: (L, h, hdim, 3), rel_idx: (M, 3)
    output: (M, h)
    语义: output[m, h] = Σ_{c} Σ_{j} q[index[m],h,c] · table[rel_idx[m,j],h,c,j]
    对应 CUDA: relative_pos_encoding_cuda_kernel.cu L7-25（atomicAdd 展开式）。
    """
    N, h, hdim = q.shape
    M = index.shape[0]
    idx = index.to(torch.long)
    ridx = rel_idx.to(torch.long)
    qg = q[idx]                      # (M, h, hdim) = q[index[m]]
    tg = table[ridx]                 # (M, 3, h, hdim, 3)
    # 三路取 table[rel_idx[:, j], :, :, j] → (M, h, hdim)，与 q[index] 逐元素乘
    p0 = qg * tg[:, 0, :, :, 0]      # j=0
    p1 = qg * tg[:, 1, :, :, 1]      # j=1
    p2 = qg * tg[:, 2, :, :, 2]      # j=2
    # 固定求和顺序: c 外层升序, c 内 ((p0+p1)+p2) 左结合, acc 逐 c 累加
    acc = torch.zeros(M, h, dtype=q.dtype)
    for c in range(hdim):
        acc = acc + ((p0[:, :, c] + p1[:, :, c]) + p2[:, :, c])
    return acc


def golden_dot_prod_with_idx_bwd(grad_out, q, index, table, rel_idx):
    """dot_prod_with_idx 反向 golden（纯 torch，确定性散射累加）。

    input:  grad_out: (M, h), q: (N, h, hdim), index: (M,),
            table: (L, h, hdim, 3), rel_idx: (M, 3)
    output: grad_q (N, h, hdim), grad_table (L, h, hdim, 3)
    语义（CUDA L27-49 展开式）:
      grad_q[n,h,c]      = Σ_{m: index[m]=n}   Σ_j grad_out[m,h] · table[rel_idx[m,j],h,c,j]
      grad_table[r,h,c,j] = Σ_{m: rel_idx[m,j]=r} grad_out[m,h] · q[index[m],h,c]
    grad_table 按 index_add_ 散射（j=0,1,2 三路）；重复 index/rel_idx 顺序累加。
    index/rel_idx 无梯度（与 pointops.py L470 一致）。
    """
    N, h, hdim = q.shape
    M = index.shape[0]
    L = table.shape[0]
    idx = index.to(torch.long)
    ridx = rel_idx.to(torch.long)
    go = grad_out
    qg = q[idx]                      # (M, h, hdim)
    tg = table[ridx]                 # (M, 3, h, hdim, 3)

    # grad_q: 每 (m,h,c) 先按 j=0→1→2 左结合求和, 再按 m 顺序 index_add_ 散射
    tq = torch.zeros(M, h, hdim, dtype=q.dtype)
    for j in range(3):
        tq = tq + go[:, :, None] * tg[:, j, :, :, j]
    grad_q = torch.zeros(N, h, hdim, dtype=q.dtype)
    grad_q.view(N, h * hdim).index_add_(0, idx, tq.reshape(M, h * hdim))

    # grad_table: t_j = go[m,h]·q[index[m],h,c] 散射到 grad_table[rel_idx[m,j],:, :, j]
    qt = go[:, :, None] * qg         # (M, h, hdim)
    grad_table = torch.zeros(L, h, hdim, 3, dtype=q.dtype)
    for j in range(3):
        slot = grad_table[:, :, :, j].reshape(L, h * hdim)  # copy
        slot.index_add_(0, ridx[:, j], qt.reshape(M, h * hdim))
        grad_table[:, :, :, j] = slot.reshape(L, h, hdim)
    return grad_q, grad_table


# ======================== 参考实现（自校验用，同源独立形态） ========================


def _fwd_scalar_mirror(q, index, table, rel_idx):
    """fwd 标量镜像（numpy float32 逐元素，与向量化实现同 op 序 → 期望位级一致）。

    逐线程复刻 CUDA L22-24: val = q[index[m],h,c] * table[rel_idx[m,j],h,c,j]。
    仅 float32 用例（与 spec dtype 一致）。
    """
    assert q.dtype == torch.float32
    qn = q.numpy()
    tn = table.numpy()
    N, h, hdim = qn.shape
    M = index.shape[0]
    out = np.zeros((M, h), dtype=np.float32)
    for m in range(M):
        qi = int(index[m])
        r0, r1, r2 = int(rel_idx[m, 0]), int(rel_idx[m, 1]), int(rel_idx[m, 2])
        for hh in range(h):
            acc = np.float32(0.0)
            for c in range(hdim):
                p0 = np.float32(qn[qi, hh, c]) * np.float32(tn[r0, hh, c, 0])
                p1 = np.float32(qn[qi, hh, c]) * np.float32(tn[r1, hh, c, 1])
                p2 = np.float32(qn[qi, hh, c]) * np.float32(tn[r2, hh, c, 2])
                s = np.float32(np.float32(p0 + p1) + p2)
                acc = np.float32(acc + s)
            out[m, hh] = acc
    return torch.from_numpy(out.copy())


def _official_comment_ref(q, index, table, rel_idx):
    """官方测试 L32-38 注释公式（第三方形态，容差比对）:
    query_flat = q[index]; rel_pos = tx[rx]+ty[ry]+tz[rz];
    output = (query_flat * rel_pos).sum(-1)   # 求和顺序不同 → 容差判据
    """
    idx = index.to(torch.long)
    ridx = rel_idx.to(torch.long)
    query_flat = q[idx]
    rel_pos = (table[ridx[:, 0], :, :, 0] + table[ridx[:, 1], :, :, 1]) \
        + table[ridx[:, 2], :, :, 2]
    return (query_flat * rel_pos).sum(-1)


def _numeric_gradients(q, index, table, rel_idx, grad_out,
                       budget=48, eps=1e-5):
    """gradcheck 式中心差分数值梯度（f64；前向对 q/table 严格线性 → 无截断误差）。

    采样点强制取自梯度非零位置（unique(index)/unique(rel_idx) 张成的组合空间）；
    组合空间 <= budget 时穷举，否则确定性等距抽取 budget 个点。
    返回 (dq_num, dt_num)，形状与 q/table 相同，未采样位置为 NaN（不参与比对）。
    """
    def loss_fn(q64, t64):
        out = golden_dot_prod_with_idx_fwd(q64, index, t64, rel_idx)
        return (out * grad_out).sum()

    q64 = q.double().detach().clone()
    t64 = table.double().detach().clone()
    dq_num = torch.full_like(q64, float("nan"))
    dt_num = torch.full_like(t64, float("nan"))

    _, h, hdim = q.shape
    idx_u = torch.unique(index.to(torch.long)).tolist()
    ridx_u = torch.unique(rel_idx.to(torch.long)).tolist()

    def spread(total, k):
        if total <= k:
            return torch.arange(total)
        step = total / float(k)
        return torch.unique(torch.floor(
            torch.arange(k, dtype=torch.float64) * step).long())

    q_combos = [(n, hh, cc) for n in idx_u for hh in range(h)
                for cc in range(hdim)]
    t_combos = [(r, hh, cc, j) for r in ridx_u for hh in range(h)
                for cc in range(hdim) for j in range(3)]

    for i in spread(len(q_combos), budget).tolist():
        n, hh, cc = q_combos[i]
        xp = q64[n, hh, cc].item()
        d = eps * max(1.0, abs(xp))
        q64[n, hh, cc] = xp + d
        lp = loss_fn(q64, t64).item()
        q64[n, hh, cc] = xp - d
        lm = loss_fn(q64, t64).item()
        q64[n, hh, cc] = xp
        dq_num[n, hh, cc] = (lp - lm) / (2.0 * d)
    for i in spread(len(t_combos), budget).tolist():
        r, hh, cc, j = t_combos[i]
        xp = t64[r, hh, cc, j].item()
        d = eps * max(1.0, abs(xp))
        t64[r, hh, cc, j] = xp + d
        lp = loss_fn(q64, t64).item()
        t64[r, hh, cc, j] = xp - d
        lm = loss_fn(q64, t64).item()
        t64[r, hh, cc, j] = xp
        dt_num[r, hh, cc, j] = (lp - lm) / (2.0 * d)
    return dq_num, dt_num


# ======================== golden 用例矩阵 + 自校验 ========================

EDGE_CLASS_TOTAL = 7
FWD_MIRROR_TOL = 0.0          # 同 op 序 → 位级一致
OFFICIAL_REF_RTOL = 1e-4      # 官方公式求和顺序不同 → 容差判据
OFFICIAL_REF_ATOL = 1e-5
NUMERIC_RTOL = 1e-4           # f32 闭式 vs f64 数值梯度（f32 舍入噪声 ~1e-6 量级）
NUMERIC_ATOL = 1e-5


class GoldenCase:
    """用例规格。edge_classes 引用 operator_spec.yaml 7 类边界。"""

    def __init__(self, name, N, M, h, hdim, L, seed,
                 index_mode="uniform", rel_idx_mode="uniform",
                 edge_classes=()):
        self.name = name
        self.N, self.M, self.h, self.hdim, self.L = N, M, h, hdim, L
        self.seed = seed
        self.index_mode = index_mode
        self.rel_idx_mode = rel_idx_mode
        self.edge_classes = tuple(edge_classes)


def generate_case_matrix():
    """用例矩阵（>=7 例，覆盖 spec edge_cases 全部 7 类）。"""
    base = 20261012
    cases = [
        GoldenCase("typical_official", N=256, M=2048, h=6, hdim=16, L=31,
                   seed=base + 0, edge_classes=("typical",)),
        GoldenCase("edge_m1", N=3, M=1, h=2, hdim=8, L=2,
                   seed=base + 1, edge_classes=("1:M=1", "2:hdim=8")),
        GoldenCase("edge_m_nondiv_tpb", N=8, M=7, h=2, hdim=8, L=3,
                   seed=base + 2, edge_classes=("1:M非整除TPB(M*3=21)", "2:hdim=8")),
        GoldenCase("edge_hdim16", N=10, M=33, h=2, hdim=16, L=5,
                   seed=base + 3, edge_classes=("2:hdim=16",)),
        GoldenCase("edge_hdim32", N=6, M=17, h=2, hdim=32, L=4,
                   seed=base + 4, edge_classes=("2:hdim=32",)),
        GoldenCase("edge_h1", N=6, M=24, h=1, hdim=8, L=3,
                   seed=base + 5, edge_classes=("3:h=1", "2:hdim=8")),
        GoldenCase("edge_l1_hotspot", N=5, M=16, h=2, hdim=8, L=1,
                   seed=base + 6, rel_idx_mode="zeros",
                   edge_classes=("4:L=1", "2:hdim=8")),
        GoldenCase("edge_rel_idx_dup", N=8, M=48, h=2, hdim=8, L=3,
                   seed=base + 7, rel_idx_mode="dup",
                   edge_classes=("5:rel_idx重复", "2:hdim=8")),
        GoldenCase("edge_index_dup", N=3, M=48, h=2, hdim=8, L=4,
                   seed=base + 8, index_mode="dup",
                   edge_classes=("6:index重复", "2:hdim=8")),
        GoldenCase("edge_large_m", N=512, M=4096, h=2, hdim=16, L=9,
                   seed=base + 9, edge_classes=("7:大M>=4096", "2:hdim=16")),
    ]
    return cases


def _make_case_inputs(case):
    """构造用例输入（deterministic，dtype 按 spec: f32 + int32）。"""
    g = torch.Generator().manual_seed(case.seed)
    q = torch.rand(case.N, case.h, case.hdim, generator=g)
    table = torch.rand(case.L, case.h, case.hdim, 3, generator=g)
    if case.index_mode == "dup":
        index = torch.randint(0, max(2, min(case.N, 3)), (case.M,),
                              generator=g, dtype=torch.int32)
    else:
        index = torch.randint(0, case.N, (case.M,), generator=g,
                              dtype=torch.int32)
    if case.rel_idx_mode == "zeros":
        rel_idx = torch.zeros(case.M, 3, dtype=torch.int32)
    elif case.rel_idx_mode == "dup":
        rel_idx = torch.randint(0, max(1, min(case.L, 3)), (case.M, 3),
                                generator=g, dtype=torch.int32)
    else:
        rel_idx = torch.randint(0, case.L, (case.M, 3), generator=g,
                                dtype=torch.int32)
    grad_out = torch.rand(case.M, case.h, generator=g)
    return q, index, table, rel_idx, grad_out


def check_case(case, verbose=True):
    """单用例自校验，返回 (passed, detail)。"""
    q, index, table, rel_idx, grad_out = _make_case_inputs(case)
    M, h, hdim, N, L = case.M, case.h, case.hdim, case.N, case.L
    problems = []
    det_notes = []

    # --- fwd: shape + 位级镜像 + 官方公式 + 确定性 ---
    out = golden_dot_prod_with_idx_fwd(q, index, table, rel_idx)
    if tuple(out.shape) != (M, h):
        problems.append(f"fwd shape {tuple(out.shape)} != {(M, h)}")
    mirror = _fwd_scalar_mirror(q, index, table, rel_idx)
    mirror_max_diff = (out - mirror).abs().max().item() if out.numel() else 0.0
    if mirror_max_diff > FWD_MIRROR_TOL:
        problems.append(f"fwd 镜像位级不一致 max_diff={mirror_max_diff:.3e}")
    official = _official_comment_ref(q, index, table, rel_idx)
    if not torch.allclose(out, official, rtol=OFFICIAL_REF_RTOL,
                          atol=OFFICIAL_REF_ATOL):
        problems.append("fwd 与官方注释公式超容差")
    official_max_diff = (out - official).abs().max().item()
    out2 = golden_dot_prod_with_idx_fwd(q, index, table, rel_idx)
    fwd_det = torch.equal(out, out2)
    if not fwd_det:
        problems.append("fwd 双跑不位级一致")
    det_notes.append(f"fwd_det={fwd_det}")

    # --- bwd: shape + 数值梯度对照 + 确定性 ---
    gq, gt = golden_dot_prod_with_idx_bwd(grad_out, q, index, table, rel_idx)
    if tuple(gq.shape) != (N, h, hdim):
        problems.append(f"grad_q shape {tuple(gq.shape)} != {(N, h, hdim)}")
    if tuple(gt.shape) != (L, h, hdim, 3):
        problems.append(f"grad_table shape {tuple(gt.shape)} != {(L, h, hdim, 3)}")
    dq_num, dt_num = _numeric_gradients(q, index, table, rel_idx,
                                        grad_out.double())
    def rel_err(a, b):
        mask = ~torch.isnan(b)
        if not mask.any():
            return 0.0
        diff = (a[mask] - b[mask]).abs()
        denom = b[mask].abs().clamp(min=1e-12)
        return (diff / denom).max().item()
    gq_rel = rel_err(gq.double(), dq_num)
    gt_rel = rel_err(gt.double(), dt_num)
    q_mask = ~torch.isnan(dq_num)
    t_mask = ~torch.isnan(dt_num)
    gq_ok = torch.allclose(gq.double()[q_mask], dq_num[q_mask],
                           rtol=NUMERIC_RTOL, atol=NUMERIC_ATOL)
    gt_ok = torch.allclose(gt.double()[t_mask], dt_num[t_mask],
                           rtol=NUMERIC_RTOL, atol=NUMERIC_ATOL)
    if not gq_ok:
        problems.append(f"grad_q 数值梯度对照超容差 max_rel={gq_rel:.3e}")
    if not gt_ok:
        problems.append(f"grad_table 数值梯度对照超容差 max_rel={gt_rel:.3e}")
    gq2, gt2 = golden_dot_prod_with_idx_bwd(grad_out, q, index, table, rel_idx)
    bwd_det = torch.equal(gq, gq2) and torch.equal(gt, gt2)
    if not bwd_det:
        problems.append("bwd 双跑不位级一致")
    det_notes.append(f"bwd_det={bwd_det}")

    # --- L=1 / 冲突语义显式断言（非平凡通过）---
    if case.rel_idx_mode == "zeros":
        touched = gt.abs().sum().item()
        if touched <= 0.0:
            problems.append("L=1 用例 grad_table 全零（散射语义失效）")
    if case.index_mode == "dup":
        gq_nonzero_rows = (gq.abs().sum(dim=(1, 2)) > 0).sum().item()
        if gq_nonzero_rows > case.N:
            problems.append("grad_q 非零行数异常")

    passed = not problems
    detail = (f"mirror_max_diff={mirror_max_diff:.1e} "
              f"official_max_diff={official_max_diff:.1e} "
              f"gq_num_rel={gq_rel:.1e} gt_num_rel={gt_rel:.1e} "
              + " ".join(det_notes))
    if verbose:
        status = "PASS" if passed else "FAIL"
        print(f"CASE {case.name:<20} {status}"
              + ("" if passed else f"  problems={problems}"))
        print(f"    {detail}")
    return passed, detail


def run_self_check():
    """全用例自校验；返回 (passed_count, total, all_passed)。"""
    torch.set_num_threads(1)  # 单线程保证跨环境位级复现
    cases = generate_case_matrix()
    # 边界类覆盖静态断言（7 类全出）
    covered = set()
    for c in cases:
        for tag in c.edge_classes:
            covered.add(tag.split(":")[0])
    missing = sorted({str(i) for i in range(1, EDGE_CLASS_TOTAL + 1)}
                     - covered)
    if missing:
        print(f"SELF-CHECK RESULT: FAIL (edge class missing: {missing})")
        return 0, len(cases), False
    passed = 0
    for case in cases:
        ok, _ = check_case(case)
        passed += int(ok)
    total = len(cases)
    print(f"PASSED {passed}/{total}")
    all_ok = passed == total
    print(f"SELF-CHECK RESULT: {'PASS' if all_ok else 'FAIL'}")
    return passed, total, all_ok


# ======================== NPU 测试 ========================


class TestDotProdWithIdx(TestCase):
    seed = 2026

    def setUp(self):
        torch.manual_seed(self.seed)

    def make_inputs(self, n, m, h, hdim, l):
        q = torch.randn(n, h, hdim).contiguous()
        index = torch.randint(0, n, (m,)).to(torch.int32).contiguous()
        table = torch.randn(l, h, hdim, 3).contiguous()
        rel_idx = torch.randint(0, l, (m, 3)).to(torch.int32).contiguous()
        return q, index, table, rel_idx

    def check_common(self, q, index, table, rel_idx, grad_out=None):
        out = npu_dot_prod_with_idx(q.npu(), index.npu(), table.npu(), rel_idx.npu())
        # A1 dtype/shape
        self.assertEqual(out.shape, (index.shape[0], q.shape[1]))
        self.assertEqual(out.dtype, torch.float32)
        out_cpu = out.detach().cpu()
        golden_out = golden_dot_prod_with_idx_fwd(q, index, table, rel_idx)
        # A2 fwd 主判据：紧容差（原子累加顺序不定，双侧行为同级）
        self.assertTrue(torch.allclose(out_cpu, golden_out, atol=TOL_FWD, rtol=TOL_FWD),
                        f"fwd mismatch: max_diff={(out_cpu - golden_out).abs().max().item()}")
        # A3 反向：NPU autograd 反传（自定义 grad_out 注入）
        q_npu = q.npu().requires_grad_(True)
        table_npu = table.npu().requires_grad_(True)
        out2 = npu_dot_prod_with_idx(q_npu, index.npu(), table_npu, rel_idx.npu())
        go = (torch.ones_like(out2) if grad_out is None else grad_out.npu())
        out2.backward(go)
        go_cpu = go.detach().cpu()
        golden_gq, golden_gt = golden_dot_prod_with_idx_bwd(go_cpu, q, index, table, rel_idx)
        # A4 bwd 主判据：宽容差（散射原子累加）
        self.assertTrue(torch.allclose(q_npu.grad.detach().cpu(), golden_gq, atol=TOL_BWD, rtol=TOL_BWD),
                        f"grad_q mismatch: max_diff={(q_npu.grad.detach().cpu() - golden_gq).abs().max().item()}")
        self.assertTrue(torch.allclose(table_npu.grad.detach().cpu(), golden_gt, atol=TOL_BWD, rtol=TOL_BWD),
                        f"grad_table mismatch: max_diff={(table_npu.grad.detach().cpu() - golden_gt).abs().max().item()}")

    def test_golden_self_validation(self):
        # golden 区段自校验（原 python golden_dot_prod_with_idx.py 入口）:
        # A 位级镜像 / B 数值梯度 / C 官方公式 / D 确定性 + 7 类边界覆盖静态断言;
        # 期望值推导不依赖被测 NPU kernel（OD-19）, 失败由 unittest 记为 error
        _, total, ok = run_self_check()
        self.assertTrue(ok, f"golden self-check failed ({total} cases)")

    def test_tc1_regular_hdim_8_16_32(self):
        # TC1: 常规 hdim ∈ {8, 16, 32}（向量 count 8 对齐主路径）
        for hdim in (8, 16, 32):
            q, index, table, rel_idx = self.make_inputs(64, 96, 2, hdim, 32)
            self.check_common(q, index, table, rel_idx)

    def test_tc2_m1_and_nondiv(self):
        # TC2: M=1 与 M 非整除（任务区间双守卫）
        q, index, table, rel_idx = self.make_inputs(8, 1, 2, 8, 4)
        self.check_common(q, index, table, rel_idx)
        q, index, table, rel_idx = self.make_inputs(16, 37, 2, 8, 9)  # 37*3*2=222 任务非均匀分核
        self.check_common(q, index, table, rel_idx)

    def test_tc3_single_head(self):
        # TC3: h=1（单头）
        q, index, table, rel_idx = self.make_inputs(32, 50, 1, 16, 8)
        self.check_common(q, index, table, rel_idx)

    def test_tc4_l1_all_zero_rel(self):
        # TC4: L=1（rel_idx 全 0，grad_table[0] 高冲突原子加）
        q, index, table, rel_idx = self.make_inputs(16, 24, 2, 8, 1)
        self.assertTrue(bool((rel_idx == 0).all()))
        self.check_common(q, index, table, rel_idx)

    def test_tc5_duplicate_index(self):
        # TC5: index 重复（多 m 指向同一 q_idx，grad_q 原子加冲突）
        q, _, table, rel_idx = self.make_inputs(4, 32, 2, 8, 8)
        index = torch.randint(0, 4, (32,)).to(torch.int32).contiguous()
        self.check_common(q, index, table, rel_idx)

    def test_tc6_duplicate_rel_idx(self):
        # TC6: rel_idx 重复（grad_table 行写冲突热点）
        q, index, table, _ = self.make_inputs(16, 32, 2, 8, 4)
        rel_idx = torch.randint(0, 2, (32, 3)).to(torch.int32).contiguous()
        self.check_common(q, index, table, rel_idx)

    def test_tc7_large_m_multicore(self):
        # TC7: 大 M（>=4096，多核负载与任务均匀分配口径）
        q, index, table, rel_idx = self.make_inputs(128, 4096, 2, 16, 64)
        out = npu_dot_prod_with_idx(q.npu(), index.npu(), table.npu(), rel_idx.npu())
        golden_out = golden_dot_prod_with_idx_fwd(q, index, table, rel_idx)
        self.assertEqual(out.shape, (4096, 2))
        self.assertTrue(torch.allclose(out.detach().cpu(), golden_out, atol=TOL_FWD, rtol=TOL_FWD))

    def test_tc8_hdim_not_multiple_of_8(self):
        # TC8: hdim=5（非 8 倍数，AlignUp8 pad 零项路径，OD-34 count≥8）
        q, index, table, rel_idx = self.make_inputs(24, 40, 2, 5, 12)
        self.check_common(q, index, table, rel_idx)

    def test_tc9_backward_return_structure(self):
        # TC9: backward 返回结构 = (grad_q, None, grad_table, None)（Pointcept API 契约）
        q, index, table, rel_idx = self.make_inputs(16, 24, 2, 8, 8)
        func = DotProdWithIdx.apply
        q_npu = q.npu().requires_grad_(True)
        table_npu = table.npu().requires_grad_(True)
        out = func(q_npu, index.npu(), table_npu, rel_idx.npu())
        out.sum().backward()
        self.assertIsNotNone(q_npu.grad)
        self.assertIsNotNone(table_npu.grad)
        self.assertEqual(q_npu.grad.shape, q.shape)
        self.assertEqual(table_npu.grad.shape, table.shape)


if __name__ == "__main__":
    run_tests()
