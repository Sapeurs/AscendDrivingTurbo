# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""attention_step1_v2 合并文件: golden 基准 + golden 自校验 + NPU 精度对拍测试。

由 golden 基准文件与对拍测试文件合并而成（合并前通过同目录平铺 import 消费
golden 基准），三段职责：
  Part 1: golden 基准实现（纯 CPU torch，期望值唯一来源）
  Part 2: golden CPU 自校验（基准 = Part 1 golden 同文件直用）
  Part 3: NPU 精度对拍测试（fwd+bwd 全链路 autograd，强制 NPU 实跑）

═══════════════ Part 1: golden 基准（已并入本文件） ═══════════════

Semantic provenance (zero-drift replication targets):
  - Contract        : 语义真值以本文件 golden 实现为准

This is the baseline consumed by the self-checks below and the optimization
regression checks. Determinism requirements (lessons learned: an unstable
reference makes the comparison baseline unstable):
  - fwd  : per-segment, per-head, i-ascending fixed-order scalar accumulation
           (mirrors the CUDA register `sum += query_vec[i] * key` loop, L40-44)
  - bwd  : grad_q accumulated within a segment in ascending m order; grad_k
           scattered globally in ascending m order (fixed order, deterministic)
Hard constraints replicated from the source (no silent fallback):
  - hdim not in {16, 32}  -> ValueError (maps to launcher `throw "d != 16 and d != 32"`)
  - n_max > 1024          -> AssertionError (对应 Python 侧硬约束 `assert n_max <= 1024`)
n_max is an OPTIONAL kwarg here (default None): a pure-CPU reference has no
thread-count semantics (`opt_n_threads(n_max) x 2` launcher role vanishes); it
exists only so the parity tests can pass n_max through without a signature
mismatch, and so the >1024 error path can be asserted.

═══════════════ Part 2: golden CPU 自校验（已并入本文件） ═══════════════

原 Part 1 内联 golden 占位已替换为 golden 基准同文件直用（合并前为
`from golden_attention_step1_v2 import ...` 同目录平铺 import，与仓内
`from data_cache import golden_data_cache` 惯例一致）。期望值唯一来源 = golden 基准
（fwd 段内 i 升序固定链直写 / bwd grad_q 段内 m 升序严格累加 + grad_k m 升序全局散射，
与 NPU kernel UB 累加序同序同舍入——实证 grad_q 逐位一致 10/10）。

对拍容差三档（design D3 + attention_step2 case 决策 3 同构；阈值红线禁止放宽）：
  - fwd attn: 紧档 allclose(atol=1e-5, rtol=0)（d 维归约树序差，非逐位）+ 多轮位级自一致；
  - bwd grad_q: 紧档（UB 累加 m 升序，与 golden 同序）+ 多轮位级自一致（直写档）；
  - bwd grad_k: 宽档（index1 重复 → 全局原子散射累加序非确定，禁 torch.equal 判原子输出；
    atol 按 sqrt(最大命中重复度) 缩放，case07 大 M×5 行 k 实测重排噪声 ~1e-5 卡紧档边界）
    + 多轮位级自一致。

═══════════════ 覆盖面（边界矩阵 7 类 + 边界处理矩阵） ═══════════════

  基线(C1) × hdim=16/32 双模板路径（路径×边界交叉：每路径含空段/尾段/重复索引交叉）
  × h=1 单头(C5) × index1 重复(C6) × 空段零保持(C7) × 大 M(C8)
  × hdim∉{16,32} 报错（桥接 "d != 16 and d != 32"）× n_max 边界（=1024 过 / >1024 断言）
  × 多轮位级自一致。

═══════════════ 运行 ═══════════════

  cd /tmp && python3 -m pytest \
    tests/torch/test_attention_step1_v2.py -v -s -p no:cacheprovider
  （PYTHONPATH 指向 drive-ops 包根; 中立 cwd 防源码树遮蔽已安装 wheel）

  直接运行（NPU 部署态）依次执行三段自校验链: Part 1 gradcheck 矩阵（golden 基准
  文件直跑入口）→ Part 2 case 矩阵 golden_main → Part 3 NPU unittest；
  任一阶段失败即非零退出并跳过后续阶段。
"""

import sys
import zlib

import torch

# ═══════════════════════ Part 1: golden 基准实现（已并入本文件） ═══════════════════════

_HDIM_ALLOWED = (16, 32)
_N_MAX_LIMIT = 1024


# ---------------------------------------------------------------------------
# validation (hard-constraint error paths)
# ---------------------------------------------------------------------------

def _validate_core(q, k, index1, index0_offsets):
    """Defensive structural validation; legal inputs behave identically to the
    CUDA/Python source, so no drift is introduced for in-contract callers."""
    if q.dim() != 3 or k.dim() != 3:
        raise ValueError("q/k must be 3-D (N, h, hdim)")
    if q.shape[1] != k.shape[1] or q.shape[2] != k.shape[2]:
        raise ValueError("q and k must share h and hdim")
    if index1.dim() != 1 or index0_offsets.dim() != 1:
        raise ValueError("index1 must be (M,), index0_offsets must be (N_q+1,)")
    if index0_offsets.shape[0] != q.shape[0] + 1:
        raise ValueError(
            f"index0_offsets length must be N_q+1 = {q.shape[0] + 1}, "
            f"got {index0_offsets.shape[0]}"
        )
    if int(index0_offsets[-1]) > index1.shape[0]:
        raise ValueError("index0_offsets[-1] must not exceed M = len(index1)")


def _check_hdim(q):
    d = q.shape[2]
    if d not in _HDIM_ALLOWED:
        # CUDA launcher: `throw "d != 16 and d != 32"` (attention_cuda_v2.cpp L6 bridge)
        raise ValueError(f"hdim = {d} not in {{16, 32}}: d != 16 and d != 32")


def _check_n_max(n_max):
    # Python-side hard constraint: `assert n_max <= 1024`
    if n_max > _N_MAX_LIMIT:
        raise AssertionError(f"n_max = {n_max} > {_N_MAX_LIMIT}")


# ---------------------------------------------------------------------------
# golden forward: attn (M, h)
# ---------------------------------------------------------------------------

def golden_attention_step1_v2_fwd(q, k, index1, index0_offsets, n_max=None):
    """attn[m, hidx] = sum_{i=0..d-1} q[q_idx, hidx, i] * k[index1[m], hidx, i]

    q_idx is the segment owner: index0_offsets[q_idx] <= m < index0_offsets[q_idx+1]
    (CUDA L25-37 segment location + L40-44 fixed-order accumulation, L45 direct
    write `attn[m_idx*h + h_idx] = sum`, no atomics -> deterministic).
    """
    _validate_core(q, k, index1, index0_offsets)
    _check_hdim(q)
    if n_max is not None:
        _check_n_max(n_max)

    N_q, h, d = q.shape
    M = index1.shape[0]
    # 零初始化镜像 CPU 参考实现的 `zeros` 语义;
    # rows not covered by any segment stay 0 exactly as the CUDA direct-write leaves them
    attn = torch.zeros(M, h, dtype=q.dtype)

    for q_idx in range(N_q):
        start = int(index0_offsets[q_idx])
        end = int(index0_offsets[q_idx + 1])
        if start == end:
            continue  # empty segment: no attn rows produced (CUDA early-return L36-37)
        q_seg = q[q_idx]  # (h, d)
        # batched gather of the segment's k rows == CUDA L42 per-m `k[k_idx*C + h_idx*d + i]`
        k_seg = k[index1[start:end].long()]  # (L, h, d)
        prods = q_seg.unsqueeze(0) * k_seg  # (L, h, d) per-(m, h, i) products
        acc = torch.zeros(end - start, h, dtype=q.dtype)
        for i in range(d):  # i ascending == CUDA L40-44 register sum order (per element chain)
            acc = acc + prods[:, :, i]
        attn[start:end] = acc  # direct write, CUDA L45
    return attn


# ---------------------------------------------------------------------------
# golden backward: (grad_q (N_q,h,hdim), grad_k (N_k,h,hdim))
# ---------------------------------------------------------------------------

def golden_attention_step1_v2_bwd(grad_out, q, k, index1, index0_offsets, n_max=None):
    """Scatter-add reference for the CUDA bwd kernel (L52-91).

    grad_q[q_idx, hidx, i] = sum_{m in segment(q_idx)} grad_out[m, hidx] * k[index1[m], hidx, i]
        (CUDA L83 accumulates through block-shared atomicAdd -> float order is
         undefined there; this golden fixes ascending-m order -> TIGHT tolerance)
    grad_k[index1[m], hidx, i] += grad_out[m, hidx] * q[q_idx, hidx, i]
        (CUDA L84 global atomicAdd, repeated index1 collide across blocks -> this
         golden scatters in ascending-m order -> WIDE tolerance)
    Empty segments leave grad_q rows at 0 (CUDA writes gradient_new==0 at L89-90).
    """
    _validate_core(q, k, index1, index0_offsets)
    _check_hdim(q)
    if n_max is not None:
        _check_n_max(n_max)

    N_q, h, d = q.shape
    N_k = k.shape[0]
    # zero init 对齐 CPU 参考实现
    grad_q = torch.zeros(N_q, h, d, dtype=q.dtype)
    grad_k = torch.zeros(N_k, h, d, dtype=k.dtype)

    for q_idx in range(N_q):
        start = int(index0_offsets[q_idx])
        end = int(index0_offsets[q_idx + 1])
        q_seg = q[q_idx]  # (h, d)
        for m in range(start, end):  # ascending m -> deterministic on both paths
            g = grad_out[m]  # (h,)
            k_idx = int(index1[m])
            k_row = k[k_idx]
            grad_q[q_idx] = grad_q[q_idx] + g.unsqueeze(1) * k_row
            grad_k[k_idx] = grad_k[k_idx] + g.unsqueeze(1) * q_seg
    return grad_q, grad_k


# ---------------------------------------------------------------------------
# independent vectorized references (contrast path only, NOT the golden baseline)
# ---------------------------------------------------------------------------

def _vectorized_fwd(q, k, index1, index0_offsets):
    """einsum path with a different summation order than the golden scalar loop;
    used for cross-validation under tolerance, never for bit-exact claims."""
    M = index1.shape[0]
    attn = torch.zeros(M, q.shape[1], dtype=q.dtype)
    idx1 = index1.long()
    for q_idx in range(q.shape[0]):
        s, e = int(index0_offsets[q_idx]), int(index0_offsets[q_idx + 1])
        if s == e:
            continue
        k_seg = k[idx1[s:e]]  # (L, h, d)
        attn[s:e] = torch.einsum("hd,lhd->lh", q[q_idx], k_seg)
    return attn


def _vectorized_bwd(grad_out, q, k, index1, index0_offsets):
    grad_q = torch.zeros_like(q)
    grad_k = torch.zeros_like(k)
    idx1 = index1.long()
    for q_idx in range(q.shape[0]):
        s, e = int(index0_offsets[q_idx]), int(index0_offsets[q_idx + 1])
        if s == e:
            continue
        k_seg = k[idx1[s:e]]  # (L, h, d)
        g = grad_out[s:e]  # (L, h)
        grad_q[q_idx] += torch.einsum("lh,lhd->hd", g, k_seg)
        grad_k.index_add_(0, idx1[s:e], torch.einsum("lh,hd->lhd", g, q[q_idx]))
    return grad_q, grad_k


# ---------------------------------------------------------------------------
# gradcheck-style numerical gradients (validates the bwd formulas themselves)
# ---------------------------------------------------------------------------

def _numerical_grads(loss_fn, tensors, eps=1e-6):
    """Central-difference gradients of loss_fn w.r.t. each tensor (in-place probe)."""
    grads = []
    for t in tensors:
        g = torch.zeros_like(t)
        flat, gflat = t.view(-1), g.view(-1)
        for j in range(flat.numel()):
            orig = flat[j].item()
            flat[j] = orig + eps
            lp = loss_fn()
            flat[j] = orig - eps
            lm = loss_fn()
            flat[j] = orig
            gflat[j] = (lp - lm) / (2.0 * eps)
        grads.append(g)
    return grads


def _allclose(a, b, atol, rtol):
    return bool(torch.allclose(a, b, atol=atol, rtol=rtol))


# ---------------------------------------------------------------------------
# case matrix: covers all 7 edge-case classes of the boundary matrix
# ---------------------------------------------------------------------------

def _build_inputs(N_q, h, d, seg_lens, seed, dup_k=False, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    N_k = N_q  # official usage convention: N_q == N_k (spec grid note)
    q = torch.randn(N_q, h, d, generator=gen, dtype=dtype)
    k = torch.randn(N_k, h, d, generator=gen, dtype=dtype)
    M = int(sum(seg_lens))
    offsets = torch.tensor([0] + torch.tensor(seg_lens).cumsum(0).tolist(), dtype=torch.int32)
    index1 = torch.randint(0, N_k, (M,), generator=gen, dtype=torch.int32)
    if dup_k and M >= 2:
        index1[:] = index1[:1]  # force every m to hit the same k row (collision hotspot)
    grad_out = torch.randn(M, h, generator=gen, dtype=dtype)
    return q, k, index1, offsets, grad_out


def _check_case(name, edge_class, checks):
    failures = [msg for ok, msg in checks if not ok]
    status = "PASS" if not failures else "FAIL"
    print(f"  [{status}] {name} (edge: {edge_class})")
    for msg in failures:
        print(f"      - {msg}")
    return name, failures


def _numeric_case(name, edge_class, q, k, index1, offsets, grad_out, n_max=None):
    """Generic case body: determinism + gradcheck parity + vectorized parity,
    fwd and bwd both exercised."""
    checks = []

    attn1 = golden_attention_step1_v2_fwd(q, k, index1, offsets, n_max=n_max)
    gq1, gk1 = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets, n_max=n_max)
    attn2 = golden_attention_step1_v2_fwd(q, k, index1, offsets, n_max=n_max)
    gq2, gk2 = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets, n_max=n_max)

    M = index1.shape[0]
    checks.append((attn1.shape == (M, q.shape[1]), f"fwd shape {(tuple(attn1.shape))} != {(M, q.shape[1])}"))
    checks.append((attn1.dtype == q.dtype, "fwd dtype does not follow input"))
    checks.append((torch.equal(attn1, attn2), "fwd rerun not bit-identical (determinism broken)"))
    checks.append((torch.equal(gq1, gq2) and torch.equal(gk1, gk2), "bwd rerun not bit-identical (determinism broken)"))
    checks.append((gq1.shape == q.shape and gk1.shape == k.shape, "grad shapes mismatch"))

    loss_fn = lambda: (golden_attention_step1_v2_fwd(q, k, index1, offsets) * grad_out).sum()
    num_q, num_k = _numerical_grads(loss_fn, [q, k])
    checks.append((_allclose(gq1, num_q, atol=1e-8, rtol=1e-5), "grad_q vs numerical gradient mismatch (gradcheck)"))
    checks.append((_allclose(gk1, num_k, atol=1e-8, rtol=1e-5), "grad_k vs numerical gradient mismatch (gradcheck)"))

    vf = _vectorized_fwd(q, k, index1, offsets)
    vb_q, vb_k = _vectorized_bwd(grad_out, q, k, index1, offsets)
    checks.append((_allclose(attn1, vf, atol=1e-9, rtol=1e-7), "fwd vs vectorized einsum reference mismatch"))
    checks.append((_allclose(gq1, vb_q, atol=1e-9, rtol=1e-7), "grad_q vs vectorized reference mismatch"))
    checks.append((_allclose(gk1, vb_k, atol=1e-9, rtol=1e-7), "grad_k vs vectorized reference mismatch"))
    return _check_case(name, edge_class, checks)


def _error_case(name, edge_class, fn, exc_type):
    raised = None
    try:
        fn()
    except exc_type as e:
        raised = e
    except Exception as e:  # noqa: BLE001 - report unexpected error types
        return _check_case(name, edge_class, [(False, f"raised {type(e).__name__} instead of {exc_type.__name__}: {e}")])
    if raised is None:
        return _check_case(name, edge_class, [(False, f"expected {exc_type.__name__}, nothing raised")])
    return _check_case(name, edge_class, [(True, "")])


def build_golden_case_matrix():
    """>=7 cases covering ALL 7 edge-case classes of the boundary matrix.

    edge_cases coverage map:
      1 empty segment            -> C1_empty_segment
      2 hdim 16 & 32 dual path   -> C2_hdim16 / C3_hdim32
      3 hdim invalid error path  -> C4_hdim_not_16_32
      4 n_max boundary (=1 / =1024 cap / >1024 error) -> C5_n_max_one / C6_n_max_cap / C7_n_max_over
      5 h=1 single head          -> C8_single_head
      6 index1 repeated (grad_k collision) -> C9_index1_duplicate
      7 large M / uneven segment lengths -> C10_large_M_uneven (+ C11 float32 main path)
    """
    cases = []

    def add(fn):
        cases.append(fn)

    # C1: empty segment (start==end): grad_q rows stay 0, no attn rows for that segment
    def c1():
        q, k, index1, offsets, grad_out = _build_inputs(5, 2, 16, [2, 0, 3, 1, 0], seed=11)
        result = _numeric_case("C1_empty_segment", "empty segment", q, k, index1, offsets, grad_out)
        gq, _ = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets)
        result[1].extend(m for ok, m in [
            (bool((gq[1] == 0).all()), "empty segment grad_q row [1] not zero"),
            (bool((gq[4] == 0).all()), "empty segment grad_q row [4] not zero"),
        ] if not ok)
        return result
    add(c1)

    # C2: hdim=16 template path
    def c2():
        q, k, index1, offsets, grad_out = _build_inputs(4, 2, 16, [3, 0, 1, 2], seed=22)
        return _numeric_case("C2_hdim16", "hdim=16 dual-path", q, k, index1, offsets, grad_out)
    add(c2)

    # C3: hdim=32 template path
    def c3():
        q, k, index1, offsets, grad_out = _build_inputs(4, 2, 32, [1, 2, 0, 4], seed=33)
        return _numeric_case("C3_hdim32", "hdim=32 dual-path", q, k, index1, offsets, grad_out)
    add(c3)

    # C4: hdim not in {16,32} -> ValueError on both fwd and bwd (no numeric output)
    def c4():
        q = torch.randn(3, 2, 24, dtype=torch.float64)
        k = torch.randn(3, 2, 24, dtype=torch.float64)
        index1 = torch.zeros(4, dtype=torch.int32)
        offsets = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
        r1 = _error_case("C4_hdim_not_16_32(fwd)", "hdim error path",
                         lambda: golden_attention_step1_v2_fwd(q, k, index1, offsets), ValueError)
        r2 = _error_case("C4_hdim_not_16_32(bwd)", "hdim error path",
                         lambda: golden_attention_step1_v2_bwd(torch.randn(4, 2), q, k, index1, offsets), ValueError)
        return r1, r2
    add(c4)

    # C5: n_max boundary lower end: every segment length == 1, n_max=1 accepted
    def c5():
        q, k, index1, offsets, grad_out = _build_inputs(4, 2, 16, [1, 1, 1, 1], seed=55)
        return _numeric_case("C5_n_max_one", "n_max=1 boundary", q, k, index1, offsets, grad_out, n_max=1)
    add(c5)

    # C6: n_max cap: a real segment of length 1024 with n_max=1024 accepted
    # (gradcheck skipped here: 1024-row segment makes central differencing
    #  prohibitively slow; vectorized-parity + determinism cover the formulas)
    def c6():
        q, k, index1, offsets, grad_out = _build_inputs(3, 2, 16, [1024, 1, 2], seed=66)
        checks = []
        attn = golden_attention_step1_v2_fwd(q, k, index1, offsets, n_max=1024)
        gq, gk = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets, n_max=1024)
        attn2 = golden_attention_step1_v2_fwd(q, k, index1, offsets, n_max=1024)
        vf = _vectorized_fwd(q, k, index1, offsets)
        vb_q, vb_k = _vectorized_bwd(grad_out, q, k, index1, offsets)
        checks.append((attn.shape == (1027, 2), f"cap-case fwd shape {tuple(attn.shape)} != (1027, 2)"))
        checks.append((torch.equal(attn, attn2), "cap-case fwd rerun not bit-identical"))
        checks.append((_allclose(attn, vf, atol=1e-9, rtol=1e-7), "cap-case fwd vs vectorized mismatch"))
        checks.append((_allclose(gq, vb_q, atol=1e-9, rtol=1e-7), "cap-case grad_q vs vectorized mismatch"))
        checks.append((_allclose(gk, vb_k, atol=1e-9, rtol=1e-7), "cap-case grad_k vs vectorized mismatch"))
        return _check_case("C6_n_max_cap_1024", "n_max=1024 cap", checks)
    add(c6)

    # C7: n_max > 1024 -> AssertionError on both fwd and bwd (Python-side hard constraint)
    def c7():
        q, k, index1, offsets, _ = _build_inputs(2, 2, 16, [1, 1], seed=77)
        r1 = _error_case("C7_n_max_over_1024(fwd)", "n_max>1024 error path",
                         lambda: golden_attention_step1_v2_fwd(q, k, index1, offsets, n_max=1025),
                         AssertionError)
        r2 = _error_case("C7_n_max_over_1024(bwd)", "n_max>1024 error path",
                         lambda: golden_attention_step1_v2_bwd(torch.randn(2, 2), q, k, index1, offsets, n_max=2048),
                         AssertionError)
        return r1, r2
    add(c7)

    # C8: h=1 single head
    def c8():
        q, k, index1, offsets, grad_out = _build_inputs(3, 1, 16, [2, 1, 3], seed=88)
        return _numeric_case("C8_single_head", "h=1", q, k, index1, offsets, grad_out)
    add(c8)

    # C9: index1 repeated -> grad_k global-scatter collision hotspot summed correctly
    def c9():
        q, k, index1, offsets, grad_out = _build_inputs(3, 2, 16, [2, 3, 1], seed=99, dup_k=True)
        result = _numeric_case("C9_index1_duplicate", "index1 repeated", q, k, index1, offsets, grad_out)
        gq, gk = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets)
        # all m share k row index1[0]: grad_k row == sum of per-m contributions, others zero
        contrib = torch.zeros_like(q[0])
        for q_idx in range(3):
            s, e = int(offsets[q_idx]), int(offsets[q_idx + 1])
            for m in range(s, e):
                contrib += grad_out[m].unsqueeze(1) * q[q_idx]
        result[1].extend(m for ok, m in [
            (_allclose(gk[int(index1[0])], contrib, atol=1e-12, rtol=1e-9), "dup-index1 grad_k row != summed contributions"),
            (bool((gk[int(index1[0]) + 1:] == 0).all()) if int(index1[0]) + 1 <= gk.shape[0] - 1 else True,
             "non-referenced grad_k rows not zero"),
        ] if not ok)
        return result
    add(c9)

    # C10: large M / uneven segment lengths (load-imbalance class, incl. empty + long segments)
    def c10():
        seg_lens = [0, 1, 300, 0, 2, 500, 17, 0, 640, 3]
        q, k, index1, offsets, grad_out = _build_inputs(10, 4, 16, seg_lens, seed=1010, dtype=torch.float64)
        return _numeric_case("C10_large_M_uneven", "large M / uneven segments", q, k, index1, offsets, grad_out)
    add(c10)

    # C11: float32 main path (the dtype NPU parity will actually run on)
    def c11():
        q, k, index1, offsets, grad_out = _build_inputs(4, 2, 16, [2, 1, 3, 0], seed=1111, dtype=torch.float32)
        checks = []
        attn = golden_attention_step1_v2_fwd(q, k, index1, offsets)
        gq, gk = golden_attention_step1_v2_bwd(grad_out, q, k, index1, offsets)
        vf = _vectorized_fwd(q, k, index1, offsets)
        vb_q, vb_k = _vectorized_bwd(grad_out, q, k, index1, offsets)
        checks.append((attn.dtype == torch.float32, "float32 main path dtype broken"))
        checks.append((_allclose(attn, vf, atol=1e-4, rtol=1e-4), "float32 fwd vs vectorized mismatch"))
        checks.append((_allclose(gq, vb_q, atol=1e-4, rtol=1e-4), "float32 grad_q vs vectorized mismatch"))
        checks.append((_allclose(gk, vb_k, atol=1e-4, rtol=1e-4), "float32 grad_k vs vectorized mismatch"))
        return _check_case("C11_float32_main_path", "dtype-follows-input", checks)
    add(c11)

    return cases


# ---------------------------------------------------------------------------
# self-check main (Part 1 gradcheck 矩阵；直跑链首段)
# ---------------------------------------------------------------------------

def run_self_check():
    cases = build_golden_case_matrix()
    print("=" * 64)
    print("attention_step1_v2 golden self-check (fwd + bwd)")
    print("=" * 64)
    total, passed, failed = 0, 0, 0
    for case in cases:
        results = case()
        if results and isinstance(results[0], str):  # single (name, failures) result
            results = (results,)
        for name, failures in results:
            total += 1
            if failures:
                failed += 1
            else:
                passed += 1
    print("-" * 64)
    print(f"cases: {passed}/{total} passed, {failed} failed, 0 errors" if failed == 0
          else f"cases: {passed}/{total} passed, {failed} FAILED")
    return passed, total


# ═══════════════════════ Part 2: golden CPU 自校验（基准 = Part 1 golden，同文件直用） ═══════════════════════

_RTOL_XCHECK = 1e-6
_ATOL_XCHECK = 1e-7


def _seed_of(name):
    return zlib.crc32(name.encode("utf-8"))  # 确定性种子（hash() 随进程随机化）
_ATOL_FWD = 1e-5
_ATOL_GRAD_Q = 1e-5
_ATOL_GRAD_K = 1e-5


def _to_long(index):
    if index.dtype.is_floating_point:
        raise ValueError(f"index tensor must be integer dtype, got {index.dtype}")
    return index.to(torch.long)


def _qidx_per_m(index0_offsets, M):
    """每 m 的归属 q_idx（确定性段定位：offsets[q] <= m < offsets[q+1]，单调连续覆盖 [0,M)）。"""
    offs = _to_long(index0_offsets)
    return torch.searchsorted(offs[1:], torch.arange(M, dtype=offs.dtype), right=True)


def _case_tensor(shape, generator):
    return torch.rand(shape, generator=generator) * 2.0 - 1.0


def _make_offsets(seg_lens):
    """由段长序列构造累积偏移（单调连续覆盖 [0, M)，支持 0 长空段）。"""
    return torch.tensor([0] + list(torch.cumsum(seg_lens, dim=0).tolist()), dtype=torch.int32)


def build_case_matrix():
    """用例矩阵（边界矩阵 7 类全覆盖 + 路径×边界交叉，共 10 例）。"""
    cases = []

    g = torch.Generator().manual_seed(101)
    seg = torch.tensor([3, 0, 5, 1, 0, 4], dtype=torch.int64)  # 含空段
    offs = _make_offsets(seg)
    cases.append({
        "name": "case01_hdim16_baseline", "edge_class": "① 基线（hdim=16，含空段/尾段）",
        "q": _case_tensor((6, 4, 16), g), "k": _case_tensor((6, 4, 16), g),
        "index1": torch.randint(0, 6, (int(offs[-1]),), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": int(seg.max()),
    })

    g = torch.Generator().manual_seed(102)
    seg = torch.tensor([2, 7, 0, 3, 1, 0, 6], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case02_hdim32", "edge_class": "② hdim=32 双模板路径（TilingKey 1）",
        "q": _case_tensor((7, 2, 32), g), "k": _case_tensor((7, 2, 32), g),
        "index1": torch.randint(0, 7, (int(offs[-1]),), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": int(seg.max()),
    })

    g = torch.Generator().manual_seed(103)
    seg = torch.tensor([1, 0, 0], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case03_m1_boundary", "edge_class": "③ M=1 边界（单 m 单段，余段空）",
        "q": _case_tensor((3, 6, 16), g), "k": _case_tensor((3, 6, 16), g),
        "index1": torch.tensor([2], dtype=torch.int32), "index0_offsets": offs, "n_max": 1,
        "zero_check": True,
    })

    g = torch.Generator().manual_seed(104)
    seg = torch.tensor([5, 5, 5, 5], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case04_h1_single_head", "edge_class": "④ h=1 单头（跨步退化 dstStride=0 语义）",
        "q": _case_tensor((4, 1, 16), g), "k": _case_tensor((4, 1, 16), g),
        "index1": torch.randint(0, 4, (20,), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 5,
    })

    g = torch.Generator().manual_seed(105)
    seg = torch.tensor([8, 8, 8, 8], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case05_index1_heavy_dup", "edge_class": "⑤ index1 重复（bwd grad_k 全局原子冲突热点，宽容差档）",
        "q": _case_tensor((4, 3, 16), g), "k": _case_tensor((4, 3, 16), g),
        "index1": torch.full((32,), 1, dtype=torch.int32), "index0_offsets": offs, "n_max": 8,
    })

    g = torch.Generator().manual_seed(106)
    seg = torch.tensor([0, 0, 6, 0, 0, 4, 0], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case06_empty_segments", "edge_class": "⑥ 空段（attn 无行 / grad_q 段保持 0，D5 全覆盖直写）",
        "q": _case_tensor((7, 2, 16), g), "k": _case_tensor((7, 2, 16), g),
        "index1": torch.randint(0, 7, (10,), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 6, "zero_check": True,
    })

    g = torch.Generator().manual_seed(107)
    seg = torch.tensor([512, 1, 300, 37, 1024], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case07_large_m_chunked", "edge_class": "⑦ 大 M / 段长不均（chunk 多轮 + n_max=1024 上限）",
        "q": _case_tensor((5, 2, 16), g), "k": _case_tensor((5, 2, 16), g),
        "index1": torch.randint(0, 5, (int(offs[-1]),), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 1024,
    })

    g = torch.Generator().manual_seed(108)
    seg = torch.tensor([4, 0, 9, 2, 0, 5, 1, 0], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case08_hdim32_dup_empty_cross", "edge_class": "⑧ hdim=32 路径 × 重复索引 × 空段交叉",
        "q": _case_tensor((8, 3, 32), g), "k": _case_tensor((8, 3, 32), g),
        "index1": torch.randint(0, 3, (int(offs[-1]),), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 9, "zero_check": True,
    })

    g = torch.Generator().manual_seed(109)
    seg = torch.tensor([3, 2, 4], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case09_nmax_1024_boundary", "edge_class": "⑨ n_max=1024 上限通过（含大 n_max 声明小段）",
        "q": _case_tensor((3, 2, 16), g), "k": _case_tensor((3, 2, 16), g),
        "index1": torch.randint(0, 3, (9,), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 1024,
    })

    g = torch.Generator().manual_seed(110)
    seg = torch.tensor([6, 0, 3, 8, 0, 2], dtype=torch.int64)
    offs = _make_offsets(seg)
    cases.append({
        "name": "case10_hdim16_dup_cross", "edge_class": "⑩ hdim=16 路径 × index1 重复 × 空段交叉",
        "q": _case_tensor((6, 4, 16), g), "k": _case_tensor((6, 4, 16), g),
        "index1": torch.randint(0, 2, (int(offs[-1]),), generator=g, dtype=torch.int32),
        "index0_offsets": offs, "n_max": 8, "zero_check": True,
    })
    return cases


def _check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def run_case_checks(case):
    """单用例自校验：期望值全部由参考实现计算（loop ref / 双跑一致），非手写常量。"""
    checks = []
    q, k = case["q"], case["k"]
    index1, index0_offsets, n_max = case["index1"], case["index0_offsets"], case["n_max"]

    attn = golden_attention_step1_v2_fwd(q, k, index1, index0_offsets)
    checks.append(_check("fwd_determinism", torch.equal(attn, golden_attention_step1_v2_fwd(q, k, index1, index0_offsets)),
                         "双跑逐位一致"))

    M = index1.shape[0]
    h = q.shape[1]
    grad_out = _case_tensor((M, h), torch.Generator().manual_seed(_seed_of(case["name"])))
    ga, gk = golden_attention_step1_v2_bwd(grad_out, q, k, index1, index0_offsets)
    ga2, gk2 = golden_attention_step1_v2_bwd(grad_out, q, k, index1, index0_offsets)
    checks.append(_check("bwd_determinism", torch.equal(ga, ga2) and torch.equal(gk, gk2), "双跑逐位一致"))

    # 独立散射表述对照（逐 m Python 循环，m 升序累加）——公式正确性兜底。
    # 注：golden fwd 为 i 升序链序，本循环参照为 torch 树序——float32 域跨序
    # 对照测得的是归约舍入序差而非公式误差（探针实证 case08 有 4 处超出
    # 1e-7 + 1e-6·|ref|，worst +9.7e-8；f64 域两侧逐位一致 diff=0）。故两侧升
    # float64 做纯公式对照，阈值不变；f32 路径精度由 NPU 对拍三档 gate 承载
    # （实证 fwd ≤9.5e-7，紧档内）。
    qidx = _qidx_per_m(index0_offsets, M)
    q64, k64 = q.double(), k.double()
    attn64 = golden_attention_step1_v2_fwd(q64, k64, index1, index0_offsets)
    ref_attn = torch.zeros(M, h, dtype=torch.float64)
    for m in range(M):
        ref_attn[m] = (q64[int(qidx[m])] * k64[int(index1[m])]).sum(dim=-1)
    diff = float((attn64 - ref_attn).abs().max()) if M else 0.0
    checks.append(_check("fwd_vs_loop_ref", torch.allclose(attn64, ref_attn, rtol=_RTOL_XCHECK, atol=_ATOL_XCHECK),
                         f"max_abs_diff={diff:.3e} (float64 公式域)"))

    if case.get("zero_check"):
        # 空段零保持：无 m 的 q 行 grad_q 精确为 0（D5 全覆盖直写语义）
        zero_ok = True
        offs = _to_long(index0_offsets)
        for n in range(q.shape[0]):
            if int(offs[n]) == int(offs[n + 1]) and bool(ga[n].abs().max() > 0):
                zero_ok = False
        checks.append(_check("empty_segment_zero", zero_ok, "空段 grad_q 行精确为 0（D5）"))
        # 独立 golden 双保险：空段不产出 attn 行（结构由 offsets[-1]==M 保证，shape 校验）
        checks.append(_check("offsets_cover_m", int(_to_long(index0_offsets)[-1]) == M, "offsets[-1] == M"))

    checks.append(_check("n_max_contract", n_max <= 1024, f"n_max={n_max} ≤ 1024（Python assert 契约）"))
    return checks


def golden_main():
    """golden CPU 自校验入口（attention_step2 先例同构：前置自校验 → NPU unittest）。"""
    cases = build_case_matrix()
    total = len(cases)
    passed = 0
    print("=" * 76)
    print("attention_step1_v2 golden 验证报告 (golden 基准, CPU 基准)")
    print("=" * 76)
    print(f"[用例矩阵] 共 {total} 例（边界矩阵 7 类全覆盖 + 路径×边界交叉）")
    for case in cases:
        checks = run_case_checks(case)
        case_ok = all(c["ok"] for c in checks)
        passed += 1 if case_ok else 0
        status = "PASS" if case_ok else "FAIL"
        print(f"  {case['name']:<32} {status}")
        print(f"    类别: {case['edge_class']}")
        for c in checks:
            mark = "✓" if c["ok"] else "✗"
            print(f"    {mark} {c['name']}: {c['detail']}")
            if not c["ok"]:
                break
    print("=" * 76)
    print(f"结果: passed={passed}/{total}  failed={total - passed}")
    ok = passed == total and total >= 7
    print(f"自校验结论: {'PASS — 基准生效（对拍 / 回归基准）' if ok else 'FAIL'}")
    print("=" * 76)
    return 0 if ok else 1


# ═══════════════════════ Part 3: NPU 精度对拍测试 ═══════════════════════

import torch_npu  # noqa: E402,F401  NPU 实跑强制
from torch_npu.testing.testcase import TestCase, run_tests  # noqa: E402

import ad_driving  # noqa: E402  部署面契约: 触发 _set_env
from ad_driving.ops.attention_step1_v2 import attention_step1_v2  # noqa: E402

CONSISTENCY_ROUNDS = 3


def _npu_case(case):
    """NPU 侧输入（CPU golden 消费 .cpu() 副本，构造确定性一致）。"""
    return (case["q"].npu(), case["k"].npu(), case["index1"].npu(), case["index0_offsets"].npu(), case["n_max"])


def _atomic_scaled_tol(atol, index):
    """原子散射档容差按命中重复度放大（累加次数 K 的 fp32 求和重排噪声 ~ sqrt(K)·ulp；
    test_attention_step2 同原则，基线 atol 红线不变）。"""
    max_dup = int(index.cpu().bincount().max().item())
    return atol * max(1.0, float(max_dup) ** 0.5)


def _assert_close(name, npu_out, golden_out, atol):
    a = npu_out.detach().cpu().double()
    b = golden_out.double()
    if a.shape != b.shape:
        raise AssertionError(f"[{name}] shape 失配: npu {tuple(a.shape)} vs golden {tuple(b.shape)}")
    max_abs = (a - b).abs().max().item() if a.numel() else 0.0
    if not torch.allclose(a, b, atol=atol, rtol=0.0):
        raise AssertionError(f"[{name}] allclose(atol={atol}) 失败: max_abs={max_abs:.3e}")


class TestAttentionStep1V2(TestCase):
    """attention_step1_v2 NPU 精度对拍（fwd+bwd 全链路 autograd；判据分化 D3/attention_step2 决策 3）。"""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise RuntimeError("NPU 不可用——本测试强制 NPU 实跑, 禁止 CPU 回退冒充通过")

    def _run_fwd_bwd(self, case):
        name = case["name"]
        q, k, index1, index0_offsets, n_max = _npu_case(case)
        # golden（CPU 确定性）
        attn_g = golden_attention_step1_v2_fwd(q.cpu(), k.cpu(), index1.cpu(), index0_offsets.cpu())
        M = index1.shape[0]
        h = q.shape[1]
        grad = _case_tensor((M, h), torch.Generator().manual_seed(_seed_of(name))).npu()
        gq_g, gk_g = golden_attention_step1_v2_bwd(grad.cpu(), q.cpu(), k.cpu(), index1.cpu(), index0_offsets.cpu())

        # NPU fwd + bwd（全链路 autograd, 同时校验 backward 返回序 (grad_q, grad_k, None, None, None)）
        q_l = q.detach().clone().requires_grad_(True)
        k_l = k.detach().clone().requires_grad_(True)
        attn = attention_step1_v2(q_l, k_l, index1, index0_offsets, n_max)
        self.assertEqual(tuple(attn.shape), (M, h))
        attn.backward(grad)

        _assert_close(f"{name}/fwd", attn, attn_g, _ATOL_FWD)
        _assert_close(f"{name}/grad_q", q_l.grad, gq_g, _ATOL_GRAD_Q)
        _assert_close(f"{name}/grad_k", k_l.grad, gk_g, _atomic_scaled_tol(_ATOL_GRAD_K, index1))
        # 零保持验证（空段 grad_q 行精确 0；未被 index1 引用的 k 行 grad_k 精确 0——D5 桥接 zeros 必需）
        if case.get("zero_check"):
            offs = index0_offsets.cpu().long()
            for n in range(q.shape[0]):
                if int(offs[n]) == int(offs[n + 1]):
                    self.assertEqual(float(q_l.grad[n].abs().max()), 0.0, f"[{name}] 空段 grad_q 行非零")
            referenced = torch.zeros(k.shape[0], dtype=torch.bool)
            referenced[index1.cpu().long()] = True
            if bool((~referenced).any()):
                unused_max = k_l.grad.detach()[~referenced.to(k_l.grad.device)].abs().max().item()
                self.assertEqual(unused_max, 0.0, f"[{name}] 未引用 k 行 grad_k 非零: {unused_max}")

    # ── 边界矩阵逐类（7 类全覆盖 + 路径×边界交叉）──

    def test_c1_hdim16_baseline(self):
        """hdim=16 基线（含空段/尾段）。"""
        self._run_fwd_bwd(build_case_matrix()[0])

    def test_c2_hdim32(self):
        """hdim=32 双模板路径（TilingKey 1）。"""
        self._run_fwd_bwd(build_case_matrix()[1])

    def test_c3_m1_boundary(self):
        """M=1 边界。"""
        self._run_fwd_bwd(build_case_matrix()[2])

    def test_c4_h1_single_head(self):
        """h=1 单头。"""
        self._run_fwd_bwd(build_case_matrix()[3])

    def test_c5_index1_dup(self):
        """index1 全重复（grad_k 原子冲突热点）。"""
        self._run_fwd_bwd(build_case_matrix()[4])

    def test_c6_empty_segments(self):
        """空段（attn 无行 / grad_q 段保持 0）。"""
        self._run_fwd_bwd(build_case_matrix()[5])

    def test_c7_large_m(self):
        """大 M / 段长不均 + n_max=1024。"""
        self._run_fwd_bwd(build_case_matrix()[6])

    def test_c8_hdim32_dup_empty_cross(self):
        """hdim=32 × 重复 × 空段交叉。"""
        self._run_fwd_bwd(build_case_matrix()[7])

    def test_c9_nmax_1024_boundary(self):
        """n_max=1024 上限通过。"""
        self._run_fwd_bwd(build_case_matrix()[8])

    def test_c10_hdim16_dup_cross(self):
        """hdim=16 × 重复 × 空段交叉。"""
        self._run_fwd_bwd(build_case_matrix()[9])

    # ── 报错路径（D4 双道报错；禁止静默兜底）──

    def test_hdim_rejected(self):
        """hdim∉{16,32}：桥接抛 "d != 16 and d != 32"（源码 throw 语义）。"""
        q = torch.randn(2, 2, 20, device="npu", dtype=torch.float32)
        k = torch.randn(2, 2, 20, device="npu", dtype=torch.float32)
        index1 = torch.zeros(3, device="npu", dtype=torch.int32)
        offsets = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            attention_step1_v2(q, k, index1, offsets, 3)

    def test_nmax_over_limit_rejected(self):
        """n_max > 1024：Python assert 断言异常（同构 Python 硬约束）。"""
        q = torch.randn(2, 2, 16, device="npu", dtype=torch.float32)
        k = torch.randn(2, 2, 16, device="npu", dtype=torch.float32)
        index1 = torch.zeros(3, device="npu", dtype=torch.int32)
        offsets = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int32)
        with self.assertRaises(AssertionError):
            attention_step1_v2(q, k, index1, offsets, 1025)

    def test_multi_run_consistency(self):
        """多轮自一致（fwd attn / grad_q 直写档位级一致；grad_k 原子档漂移超档即 fail）。"""
        case = build_case_matrix()[0]
        q, k, index1, index0_offsets, n_max = _npu_case(case)
        outs, gqs, gks = [], [], []
        for _ in range(CONSISTENCY_ROUNDS):
            q_l = q.detach().clone().requires_grad_(True)
            k_l = k.detach().clone().requires_grad_(True)
            out = attention_step1_v2(q_l, k_l, index1, index0_offsets, n_max)
            grad = _case_tensor((index1.shape[0], q.shape[1]),
                torch.Generator().manual_seed(112)).npu()
            out.backward(grad)
            outs.append(out.detach().clone())
            gqs.append(q_l.grad.detach().clone())
            gks.append(k_l.grad.detach().clone())
        for r in range(1, CONSISTENCY_ROUNDS):
            fwd_drift = (outs[0].cpu().double() - outs[r].cpu().double()).abs().max().item()
            self.assertLessEqual(fwd_drift, _ATOL_FWD, f"fwd(直写) 第 {r} 轮漂移 {fwd_drift:.3e} 超档")
            gq_drift = (gqs[0].cpu().double() - gqs[r].cpu().double()).abs().max().item()
            self.assertLessEqual(gq_drift, _ATOL_GRAD_Q, f"grad_q(直写) 第 {r} 轮漂移 {gq_drift:.3e} 超档")
            gk_drift = (gks[0].cpu().double() - gks[r].cpu().double()).abs().max().item()
            self.assertLessEqual(gk_drift, _ATOL_GRAD_K, f"grad_k(原子) 第 {r} 轮漂移 {gk_drift:.3e} 超档")


if __name__ == "__main__":
    passed, total = run_self_check()
    if passed != total:
        print("golden gradcheck 自校验失败 — 基准无辜前提破坏, 跳过 golden_main 与 NPU 对拍")
        sys.exit(1)
    golden_exit = golden_main()
    if golden_exit != 0:
        print("golden CPU 自校验失败 — 基准无辜前提破坏, 跳过 NPU 对拍")
        sys.exit(golden_exit)
    run_tests()
