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
"""attention_step2_with_rel_pos_value_v2 合并文件: golden 基准 + golden 自校验 + NPU 精度对拍测试。

三段结构（test_attention_step1_v2.py 同族三段；语义真值 = 上游 CUDA kernel fwd/bwd 的
零漂移复刻），三段职责：
  Part 1: golden 基准实现（纯 CPU torch，期望值唯一来源；含自校验矩阵 run_self_check 直跑入口）
  Part 2: golden CPU 自校验（基准 = Part 1 golden 同文件直用）
  Part 3: NPU 精度对拍测试（fwd+bwd 全链路 autograd，强制 NPU 实跑）

═══════════════ Part 1: golden 基准 ═══════════════

Semantic provenance (zero-drift replication targets):
  - CUDA bwd kernel: grad_attn register chain has NO attn factor
  - CUDA launcher  : hdim switch, `throw "d != 16 and d != 32"`
  - index0_offsets : (N+1,) CSR construction: cat([0], bincount.cumsum)

Signatures:
  golden_attention_step2_with_rel_pos_value_v2_fwd(attn, v, index0_offsets, index1, table, rel_idx, n_max=None)
      -> output (N, h, hdim)
  golden_attention_step2_with_rel_pos_value_v2_bwd(grad_out, attn, v, index0_offsets, index1, table, rel_idx, n_max=None)
      -> (grad_attn (M, h), grad_v (N, h, hdim), grad_table (L, h, hdim, 3))
  n_max is an OPTIONAL kwarg here (default None): a pure-CPU reference has no
  thread-count semantics (the launcher's opt_n_threads(n_max)*2 role vanishes;
  the v2 Python class has no n_max<=1024 assert either); it exists only so the
  parity/self-check tests can pass n_max through without a signature mismatch
  (the golden body never consumes it).

Determinism requirements (an unstable reference makes the
comparison baseline unstable) -- fixed summation orders:
  fwd        : per-(q, h, i) chain accumulated in ascending-m order via ONE
               index_add_ over the M axis (CPU index_add_ is sequential in
               source-row order; probe-verified BITWISE-equal to an explicit
               ascending-m loop; see the in-file order self-check cases).
  grad_attn  : i-ascending register chain per m, direct write (bit-deterministic;
               both the CUDA kernel and the NPU side replicate this chain).
  grad_v     : index_add_ over index1 in ascending-m order -- deterministic
               ORDER REFERENCE for the atomic scatter (completion order is
               undefined on NPU -> WIDE tolerance tier).
  grad_table : three index_add_ scatters (j = 0/1/2) in ascending-m order --
               same tiering as grad_v.

Tolerance tiers for NPU parity:
  output       : tight  (fixed order both sides; NPU fwd accumulates
                         in-segment in ascending-m order by design D3)
  grad_attn    : bitwise expected (direct write, identical reduction chain)
  grad_v/grad_table : wide (cross-core atomic scatter, index1/rel_idx may
                         repeat; K>=1024 single-point collisions need the
                         reorder-noise tier)

Hard constraint (T2-D4, no silent fallback):
  hdim not in {16, 32} -> ValueError carrying the CUDA launcher message
  "d != 16 and d != 32" (fwd AND bwd; error path asserted, never numerically
  emulated).

Upstream-gradient contract:
  make_grad_out(...) is the SINGLE seeding point for grad_out. The NPU test must feed
  the SAME grad_out values to the NPU backward and to this golden bwd --
  never two independently drawn random streams (build_parity_inputs()
  returns one ready-made consistent bundle).

═══════════════ Part 2: golden CPU 自校验（原 test_attention_step2_with_rel_pos_value_v2.py Part 2） ═══════════════

Determinism requirements（参考实现不稳定 → 对拍基准不稳）：
  - fwd  : 段内 m 升序固定序累加（CUDA SMEM atomicAdd 随机序 → NPU UB 确定性化等价改写；
            golden 与 NPU 同为 m 升序 → 紧容差成立）
  - bwd  : grad_attn 每 (m,h) 唯一写者 + torch 固定归约序（⛔ 无 attn 因子——源语义为
            register chain 直写，grad_attn = Σ_i go·(tsum+v)）；
            grad_v / grad_table m 升序散射（固定序，确定性）
Hard constraints（无静默兜底）：
  - hdim not in {16, 32} -> ValueError（映射 launcher `throw "d != 16 and d != 32"`）
容差三档（实测校准）：
  - fwd output        : 紧档 allclose(atol=1e-5, rtol=0) + 多轮一致性
  - bwd grad_attn     : 紧档（唯一写者 + 固定归约序直写）+ 多轮位级自一致
  - bwd grad_v/table  : 宽档 allclose(atol=1e-4 起步) + 多轮一致；冲突 K≥1024 档 atol=5e-4

═══════════════ 覆盖面（edge_cases 7 类 + 边界矩阵） ═══════════════

  空段(C1/C6) × hdim=16/32 双路径（路径×边界交叉 C9/C10）× hdim 非法报错(C4)
  × h=1(C5) × index1 重复(C6) × rel_idx 重复/r1==r2==r3(C7) × 段长不均/chunk 多轮(C8)

═══════════════ 运行 ═══════════════

  python3 -m pytest \
    tests/torch/test_attention_step2_with_rel_pos_value_v2.py -v -s -p no:cacheprovider
  （PYTHONPATH 指向 drive-ops 包根; 中立 cwd 防源码树遮蔽已安装 wheel）

  直接运行（NPU 部署态）依次执行三段自校验链: Part 1 order/gradcheck 矩阵（run_self_check）
  → Part 2 case 矩阵 golden_main → Part 3 NPU unittest；
  任一阶段失败即非零退出并跳过后续阶段。
"""

import sys

import torch

# ═══════════════════════ Part 1: golden 基准实现 ═══════════════════════

_HDIM_ALLOWED = (16, 32)


# ---------------------------------------------------------------------------
# validation (hard-constraint + defensive structural checks; legal in-contract
# inputs behave identically to the CUDA/Python source, so no drift is added)
# ---------------------------------------------------------------------------

def _check_hdim(hdim):
    if hdim not in _HDIM_ALLOWED:
        # CUDA launcher: `throw "d != 16 and d != 32"`
        raise ValueError(f"hdim = {hdim} not in {{16, 32}}: d != 16 and d != 32")


def _validate(attn, v, index0_offsets, index1, table, rel_idx, grad_out=None):
    if attn.dim() != 2:
        raise ValueError(f"attn must be 2-D (M, h), got {attn.dim()}-D")
    if v.dim() != 3:
        raise ValueError(f"v must be 3-D (N, h, hdim), got {v.dim()}-D")
    if table.dim() != 4 or table.shape[3] != 3:
        raise ValueError(f"table must be 4-D (L, h, hdim, 3), got {tuple(table.shape)}")
    if rel_idx.dim() != 2 or rel_idx.shape[1] != 3:
        raise ValueError(f"rel_idx must be 2-D (M, 3), got {tuple(rel_idx.shape)}")
    if index1.dim() != 1:
        raise ValueError(f"index1 must be 1-D (M,), got {index1.dim()}-D")
    if index0_offsets.dim() != 1:
        raise ValueError(f"index0_offsets must be 1-D, got {index0_offsets.dim()}-D")

    M, h = attn.shape
    N, h_v, hdim = v.shape
    L = table.shape[0]
    if h != h_v:
        raise ValueError(f"attn/v head mismatch: attn h={h}, v h={h_v}")
    _check_hdim(hdim)
    if index1.shape[0] != M:
        raise ValueError(f"index1 length {index1.shape[0]} != attn M {M}")
    if rel_idx.shape[0] != M:
        raise ValueError(f"rel_idx length {rel_idx.shape[0]} != attn M {M}")
    if table.shape[1] != h or table.shape[2] != hdim:
        raise ValueError(
            f"table shape {tuple(table.shape)} inconsistent with h={h}, hdim={hdim}"
        )
    # index0_offsets is the CSR offsets over ALL N queries: (N+1,)
    # construction: cat([0], bincount.cumsum) over per-query segment lengths
    if index0_offsets.shape[0] != N + 1:
        raise ValueError(
            f"index0_offsets length must be N+1 = {N + 1}, got {index0_offsets.shape[0]}"
        )
    offs = index0_offsets.long()
    if int(offs[0]) < 0 or int(offs[-1]) > M:
        raise ValueError(
            f"index0_offsets range [0, {M}] violated: first={int(offs[0])}, last={int(offs[-1])}"
        )
    if int((offs[1:] - offs[:-1]).min()) < 0:
        raise ValueError("index0_offsets must be non-decreasing (CSR)")
    if int(index1.min()) < 0 or int(index1.max()) >= N:
        raise ValueError(f"index1 values must lie in [0, {N})")
    if int(rel_idx.min()) < 0 or int(rel_idx.max()) >= L:
        raise ValueError(f"rel_idx values must lie in [0, {L})")
    if grad_out is not None:
        if grad_out.shape != (N, h, hdim):
            raise ValueError(
                f"grad_out shape {tuple(grad_out.shape)} != (N, h, hdim) = {(N, h, hdim)}"
            )
    return offs


def _seg_of_m(offs, n_query):
    """Covered m -> owning q (length offs[-1]-offs[0]); ascending m order."""
    lens = offs[1:] - offs[:-1]
    return torch.repeat_interleave(torch.arange(n_query, dtype=torch.long), lens)


def _table_sum(table, rel):
    """tsum[m, h, i] = table[r1, h, i, 0] + table[r2, h, i, 1] + table[r3, h, i, 2]

    Mirrors the CUDA kernel flatten strides: r -> C*3, h -> d*3, i -> 3, j -> 1.
    """
    return (
        table[rel[:, 0], :, :, 0]
        + table[rel[:, 1], :, :, 1]
        + table[rel[:, 2], :, :, 2]
    )


# ---------------------------------------------------------------------------
# golden forward
# ---------------------------------------------------------------------------

def golden_attention_step2_with_rel_pos_value_v2_fwd(
    attn, v, index0_offsets, index1, table, rel_idx, n_max=None
):
    """output[q, h, i] = sum_{m in [offs[q], offs[q+1])}
        attn[m, h] * (v[index1[m], h, i] + table[r1,h,i,0] + table[r2,h,i,1] + table[r3,h,i,2])

    CUDA fwd kernel: one block per (q_idx, h_idx), in-block shared-memory
    atomicAdd (float completion order undefined) then single-writer direct
    write to output. The golden fixes the order to ascending m (index_add_
    over the M axis, bitwise-equal to the explicit ascending-m loop -- see
    module docstring); empty segments keep their output rows at exactly 0.
    """
    offs = _validate(attn, v, index0_offsets, index1, table, rel_idx)
    N, h, d = v.shape
    cov_start, cov_end = int(offs[0]), int(offs[-1])
    seg = _seg_of_m(offs, N)  # (Mcov,) owning q per covered m

    idx1 = index1.long()[cov_start:cov_end]
    rel = rel_idx.long()[cov_start:cov_end]
    tsum = _table_sum(table, rel)  # (Mcov, h, d)
    v_seg = v[idx1]  # (Mcov, h, d)
    prod = attn[cov_start:cov_end].unsqueeze(-1) * (v_seg + tsum)  # (Mcov, h, d)

    output = torch.zeros(N, h, d, dtype=v.dtype)
    # ascending-m fixed-order accumulation (probe-verified bitwise == loop)
    output.index_add_(0, seg, prod)
    return output


# ---------------------------------------------------------------------------
# golden backward: (grad_attn (M,h), grad_v (N,h,hdim), grad_table (L,h,hdim,3))
# ---------------------------------------------------------------------------

def golden_attention_step2_with_rel_pos_value_v2_bwd(
    grad_out, attn, v, index0_offsets, index1, table, rel_idx, n_max=None
):
    """Scatter-add reference for the CUDA bwd kernel.

    grad_attn[m, h]  = sum_{i ascending} (tsum[m,h,i] + v[index1[m],h,i]) * grad_out[q(m),h,i]
        (CUDA bwd register chain, direct write -- NO attn factor;
         bit-deterministic, replicated identically on the NPU side)
    grad_v[index1[m], h, i]    += attn[m, h] * grad_out[q(m), h, i]   (atomicAdd)
    grad_table[r_j, h, i, j]   += attn[m, h] * grad_out[q(m), h, i]   (j=0/1/2)
        (atomic scatter, repeated index1/rel_idx collide across blocks ->
         golden fixes ascending-m order via index_add_ = ORDER REFERENCE,
         wide tolerance on NPU)
    m rows not covered by any segment ([0, offs[0]) and [offs[-1], M)) keep
    grad_attn at 0 and contribute nothing (CUDA zero-init semantics).
    """
    offs = _validate(attn, v, index0_offsets, index1, table, rel_idx, grad_out=grad_out)
    N, h, d = v.shape
    M = attn.shape[0]
    L = table.shape[0]
    cov_start, cov_end = int(offs[0]), int(offs[-1])
    seg = _seg_of_m(offs, N)  # (Mcov,)

    idx1_cov = index1.long()[cov_start:cov_end]
    rel_cov = rel_idx.long()[cov_start:cov_end]
    gout_seg = grad_out[seg]  # (Mcov, h, d) upstream grad routed per owning q
    x = _table_sum(table, rel_cov) + v[idx1_cov]  # (Mcov, h, d) == tsum + v

    # grad_attn: i-ascending register chain, direct write (bit-deterministic)
    Mcov = cov_end - cov_start
    ga = torch.zeros(Mcov, h, dtype=attn.dtype)
    for i in range(d):
        ga = ga + x[:, :, i] * gout_seg[:, :, i]
    grad_attn = torch.zeros(M, h, dtype=attn.dtype)
    grad_attn[cov_start:cov_end] = ga

    # per-m contribution shared by the two scatters
    contrib = attn[cov_start:cov_end].unsqueeze(-1) * gout_seg  # (Mcov, h, d)

    # grad_v: ascending-m scatter (deterministic order reference)
    grad_v = torch.zeros(N, h, d, dtype=v.dtype)
    grad_v.index_add_(0, idx1_cov, contrib)

    # grad_table: three j-offset scatters, ascending m (deterministic reference)
    grad_table = torch.zeros(L, h, d, 3, dtype=table.dtype)
    for j in range(3):
        src = torch.zeros(Mcov, h, d, 3, dtype=table.dtype)
        src[..., j] = contrib
        grad_table.index_add_(0, rel_cov[:, j], src)

    return grad_attn, grad_v, grad_table


# ---------------------------------------------------------------------------
# upstream-gradient / parity input factory (single seeding point)
# ---------------------------------------------------------------------------

def make_grad_out(n_query, h, hdim, seed):
    """THE single seeding point for the backward upstream gradient.

    Parity contract: generate grad_out ONCE here and feed the SAME values to the
    NPU backward and the golden bwd (two independent randn streams
    silently invalidate every bwd comparison).
    """
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n_query, h, hdim, generator=gen)


def build_parity_inputs(
    seed,
    n_query=8,
    h=2,
    hdim=16,
    seg_lens=None,
    n_table=13,
    dup_index1=False,
    dup_rel_idx=False,
    grad_seed=None,
    dtype=torch.float32,
):
    """Deterministic input bundle for NPU parity (CPU tensors; copy to NPU to
    feed the operator so both sides see bit-identical inputs).

    Returns dict(attn, v, index0_offsets, index1, table, rel_idx, grad_out, n_max).
    n_max is returned for the NPU/bridge call only -- the golden functions do
    not take it (pure-CPU reference has no thread-count semantics).
    """
    gen = torch.Generator().manual_seed(seed)
    n_value = n_query  # official convention: queries and values share N
    if seg_lens is None:
        seg_lens = [1, 3, 0, 2, 4, 1, 0, 3][:n_query]
    assert len(seg_lens) == n_query, "one seg length per query (0 = empty segment)"
    M = int(sum(seg_lens))
    counts = torch.tensor(seg_lens, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])

    attn = torch.rand(M, h, generator=gen, dtype=dtype)
    v = torch.randn(n_value, h, hdim, generator=gen, dtype=dtype)
    table = torch.randn(n_table, h, hdim, 3, generator=gen, dtype=dtype)
    index1 = torch.randint(0, n_value, (M,), generator=gen, dtype=torch.int32)
    if dup_index1 and M >= 2:
        index1[:] = index1[:1]  # single v row collision hotspot
    rel_idx = torch.randint(0, n_table, (M, 3), generator=gen, dtype=torch.int32)
    if dup_rel_idx and M >= 2:
        rel_idx[:] = rel_idx[:1]  # single table slot triple collision hotspot
    grad_out = make_grad_out(n_query, h, hdim, seed if grad_seed is None else grad_seed)
    n_max = int(counts.max()) if M > 0 else 0
    return dict(
        attn=attn,
        v=v,
        index0_offsets=offsets.to(torch.int32),
        index1=index1,
        table=table,
        rel_idx=rel_idx,
        grad_out=grad_out,
        n_max=n_max,
    )


# ---------------------------------------------------------------------------
# independent vectorized references (contrast path only, NOT the baseline)
# ---------------------------------------------------------------------------

def _vectorized_fwd(attn, v, index0_offsets, index1, table, rel_idx):
    """Per-segment sum(dim=0) path -- a DIFFERENT reduction order than the
    golden index_add_ chain; used for cross-validation under tolerance."""
    offs = index0_offsets.long()
    N, h, d = v.shape
    idx1 = index1.long()
    rel = rel_idx.long()
    tsum = _table_sum(table, rel)
    out = torch.zeros(N, h, d, dtype=v.dtype)
    for q in range(N):
        s, e = int(offs[q]), int(offs[q + 1])
        if s == e:
            continue
        out[q] = (attn[s:e].unsqueeze(-1) * (v[idx1[s:e]] + tsum[s:e])).sum(dim=0)
    return out


def _vectorized_bwd(grad_out, attn, v, index0_offsets, index1, table, rel_idx):
    """Alternate-order bwd (einsum-style reductions + index_put_ accumulate)."""
    offs = index0_offsets.long()
    N, h, d = v.shape
    L = table.shape[0]
    seg = _seg_of_m(offs, N)
    cov_start, cov_end = int(offs[0]), int(offs[-1])
    idx1_cov = index1.long()[cov_start:cov_end]
    rel_cov = rel_idx.long()[cov_start:cov_end]
    gout_seg = grad_out[seg]
    x = _table_sum(table, rel_cov) + v[idx1_cov]

    ga_cov = (x * gout_seg).sum(dim=-1)  # different order vs i-ascending chain
    grad_attn = torch.zeros(attn.shape[0], h, dtype=attn.dtype)
    grad_attn[cov_start:cov_end] = ga_cov

    contrib = attn[cov_start:cov_end].unsqueeze(-1) * gout_seg
    grad_v = torch.zeros(N, h, d, dtype=v.dtype)
    grad_v.index_put_((idx1_cov,), contrib, accumulate=True)

    grad_table = torch.zeros(L, h, d, 3, dtype=table.dtype)
    for j in range(3):
        src = torch.zeros(contrib.shape[0], h, d, 3, dtype=table.dtype)
        src[..., j] = contrib
        grad_table.index_put_((rel_cov[:, j],), src, accumulate=True)
    return grad_attn, grad_v, grad_table


# ---------------------------------------------------------------------------
# explicit ascending-loop order references (verify the index_add_ order claims
# BITWISE on real case data -- covered by the in-file order self-check cases)
# ---------------------------------------------------------------------------

def _loop_fwd_order_ref(attn, v, index0_offsets, index1, table, rel_idx):
    offs = index0_offsets.long()
    N, h, d = v.shape
    idx1 = index1.long()
    rel = rel_idx.long()
    tsum = _table_sum(table, rel)
    out = torch.zeros(N, h, d, dtype=v.dtype)
    for q in range(N):
        s, e = int(offs[q]), int(offs[q + 1])
        acc = torch.zeros(h, d, dtype=v.dtype)
        for m in range(s, e):  # ascending m
            acc = acc + attn[m].unsqueeze(-1) * (v[idx1[m]] + tsum[m])
        out[q] = acc
    return out


def _loop_bwd_order_ref(grad_out, attn, v, index0_offsets, index1, table, rel_idx):
    offs = index0_offsets.long()
    N, h, d = v.shape
    L = table.shape[0]
    seg = _seg_of_m(offs, N)
    cov_start, cov_end = int(offs[0]), int(offs[-1])
    gout_seg = grad_out[seg]
    contrib = attn[cov_start:cov_end].unsqueeze(-1) * gout_seg

    grad_v = torch.zeros(N, h, d, dtype=v.dtype)
    for k in range(contrib.shape[0]):  # ascending m
        m = cov_start + k
        grad_v[index1[m].long()] = grad_v[index1[m].long()] + contrib[k]

    grad_table = torch.zeros(L, h, d, 3, dtype=table.dtype)
    for k in range(contrib.shape[0]):  # ascending m
        m = cov_start + k
        for j in range(3):
            slot = (int(rel_idx[m, j].long()),)
            cur = grad_table[slot][..., j]
            grad_table[slot][..., j] = cur + contrib[k]
    return grad_v, grad_table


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
# case matrix: covers all 7 edge_cases classes
# ---------------------------------------------------------------------------

def _build_inputs(n_query, h, d, seg_lens, seed, dup_index1=False, dup_rel_idx=False,
                  dtype=torch.float64, n_table=13):
    bundle = build_parity_inputs(
        seed,
        n_query=n_query,
        h=h,
        hdim=d,
        seg_lens=seg_lens,
        n_table=n_table,
        dup_index1=dup_index1,
        dup_rel_idx=dup_rel_idx,
        grad_seed=seed + 1,
        dtype=dtype,
    )
    return (
        bundle["attn"],
        bundle["v"],
        bundle["index0_offsets"],
        bundle["index1"],
        bundle["table"],
        bundle["rel_idx"],
        bundle["grad_out"],
    )


def _check_case(name, edge_class, checks):
    failures = [msg for ok, msg in checks if not ok]
    status = "PASS" if not failures else "FAIL"
    print(f"  [{status}] {name} (edge: {edge_class})")
    for msg in failures:
        print(f"      - {msg}")
    return name, failures


def _numeric_case(name, edge_class, attn, v, offsets, index1, table, rel_idx, grad_out,
                  gradcheck=True, gradcheck_atol=1e-8, gradcheck_rtol=1e-5,
                  parity_atol=1e-9, parity_rtol=1e-7):
    """Generic case body: shape/dtype + double-run bitwise determinism +
    index_add_ order verification (bitwise, ascending-loop reference) +
    gradcheck numerical/analytical parity + alternate-vectorized parity."""
    checks = []
    f = golden_attention_step2_with_rel_pos_value_v2_fwd
    b = golden_attention_step2_with_rel_pos_value_v2_bwd

    out1 = f(attn, v, offsets, index1, table, rel_idx)
    ga1, gv1, gt1 = b(grad_out, attn, v, offsets, index1, table, rel_idx)
    out2 = f(attn, v, offsets, index1, table, rel_idx)
    ga2, gv2, gt2 = b(grad_out, attn, v, offsets, index1, table, rel_idx)

    N, h, d = v.shape
    M = attn.shape[0]
    L = table.shape[0]
    checks.append((out1.shape == (N, h, d), f"fwd shape {tuple(out1.shape)} != {(N, h, d)}"))
    checks.append((out1.dtype == v.dtype, "fwd dtype does not follow input"))
    checks.append((ga1.shape == (M, h) and gv1.shape == (N, h, d) and gt1.shape == (L, h, d, 3),
                   "bwd grad shapes mismatch"))
    checks.append((out1.dtype == ga1.dtype == gv1.dtype == gt1.dtype, "bwd dtype does not follow input"))
    checks.append((torch.equal(out1, out2), "fwd rerun not bit-identical (determinism broken)"))
    checks.append((torch.equal(ga1, ga2) and torch.equal(gv1, gv2) and torch.equal(gt1, gt2),
                   "bwd rerun not bit-identical (determinism broken)"))

    # bitwise order verification: index_add_ paths == explicit ascending-m loops
    lf = _loop_fwd_order_ref(attn, v, offsets, index1, table, rel_idx)
    checks.append((torch.equal(out1, lf), "fwd index_add_ != ascending-m loop (order claim broken)"))
    gv_loop, gt_loop = _loop_bwd_order_ref(grad_out, attn, v, offsets, index1, table, rel_idx)
    checks.append((torch.equal(gv1, gv_loop), "grad_v index_add_ != ascending-m loop (order claim broken)"))
    checks.append((torch.equal(gt1, gt_loop), "grad_table index_add_ != ascending-m loop (order claim broken)"))

    # gradcheck: bwd formulas vs central-difference of the linearized loss
    # ((fwd - out1) * grad_out).sum(). Centering on the unperturbed output
    # out1 (a constant w.r.t. the probe) keeps the probed loss at O(eps), so
    # the central-difference roundoff floor no longer scales with the raw
    # |loss| (O(100) on the large case swamped atol=1e-8 otherwise). The
    # gradient is mathematically unchanged.
    if gradcheck:
        loss_fn = lambda: (
            (f(attn, v, offsets, index1, table, rel_idx) - out1) * grad_out
        ).sum()
        num_attn, num_v, num_table = _numerical_grads(loss_fn, [attn, v, table])
        checks.append((_allclose(ga1, num_attn, gradcheck_atol, gradcheck_rtol),
                       "grad_attn vs numerical gradient mismatch (gradcheck)"))
        checks.append((_allclose(gv1, num_v, gradcheck_atol, gradcheck_rtol),
                       "grad_v vs numerical gradient mismatch (gradcheck)"))
        checks.append((_allclose(gt1, num_table, gradcheck_atol, gradcheck_rtol),
                       "grad_table vs numerical gradient mismatch (gradcheck)"))

    # alternate-vectorized parity (different reduction order -> under tolerance)
    vf = _vectorized_fwd(attn, v, offsets, index1, table, rel_idx)
    vga, vgv, vgt = _vectorized_bwd(grad_out, attn, v, offsets, index1, table, rel_idx)
    checks.append((_allclose(out1, vf, parity_atol, parity_rtol), "fwd vs vectorized reference mismatch"))
    checks.append((_allclose(ga1, vga, parity_atol, parity_rtol), "grad_attn vs vectorized reference mismatch"))
    checks.append((_allclose(gv1, vgv, parity_atol, parity_rtol), "grad_v vs vectorized reference mismatch"))
    checks.append((_allclose(gt1, vgt, parity_atol, parity_rtol), "grad_table vs vectorized reference mismatch"))
    return _check_case(name, edge_class, checks)


def _error_case(name, edge_class, fn, exc_type, msg_sub=None):
    raised = None
    try:
        fn()
    except exc_type as e:
        raised = e
    except Exception as e:  # noqa: BLE001 - report unexpected error types
        return _check_case(name, edge_class,
                           [(False, f"raised {type(e).__name__} instead of {exc_type.__name__}: {e}")])
    if raised is None:
        return _check_case(name, edge_class, [(False, f"expected {exc_type.__name__}, nothing raised")])
    checks = [(True, "")]
    if msg_sub is not None and msg_sub not in str(raised):
        checks = [(False, f"error message missing {msg_sub!r}: {raised}")]
    return _check_case(name, edge_class, checks)


def build_case_matrix():
    """>=7 cases covering ALL 7 edge_cases classes.

    edge_cases coverage map (spec class -> case):
      1 empty segment                     -> C1_empty_segment
      2 hdim=16 & hdim=32 dual template   -> C2_hdim16 / C3_hdim32
      3 hdim not in {16,32} error path    -> C4_hdim_invalid_error_path
      4 h=1 single head                   -> C5_single_head
      5 index1 repeated (grad_v collision) -> C6_index1_duplicate
      6 rel_idx repeated (grad_table collision) -> C7_rel_idx_duplicate
      7 uneven segment lengths (load balance, large N x h) -> C8_uneven_segments_large
    plus C9_float32_main_path (the dtype NPU parity actually runs on) and
     C10_offsets_contract (N+1 shape + non-decreasing CSR error paths).
    """
    cases = []

    def add(fn):
        cases.append(fn)

    # C1: empty segment (start==end): output rows of empty q stay exactly 0
    def c1():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            5, 2, 16, [2, 0, 3, 1, 0], seed=11
        )
        result = _numeric_case("C1_empty_segment", "empty segment",
                               attn, v, offsets, index1, table, rel_idx, grad_out)
        out = golden_attention_step2_with_rel_pos_value_v2_fwd(attn, v, offsets, index1, table, rel_idx)
        result[1].extend(m for ok, m in [
            (bool((out[1] == 0).all()), "empty segment output row [1] not exactly zero"),
            (bool((out[4] == 0).all()), "empty segment output row [4] not exactly zero"),
        ] if not ok)
        return result
    add(c1)

    # C2: hdim=16 template path
    def c2():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            4, 2, 16, [3, 0, 1, 2], seed=22
        )
        return _numeric_case("C2_hdim16", "hdim=16 dual-path",
                             attn, v, offsets, index1, table, rel_idx, grad_out)
    add(c2)

    # C3: hdim=32 template path
    def c3():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            4, 2, 32, [1, 2, 0, 4], seed=33
        )
        return _numeric_case("C3_hdim32", "hdim=32 dual-path",
                             attn, v, offsets, index1, table, rel_idx, grad_out)
    add(c3)

    # C4: hdim not in {16,32} -> ValueError carrying the CUDA launcher message,
    # on both fwd and bwd (no numeric output, no silent fallback)
    def c4():
        attn = torch.randn(4, 2, dtype=torch.float64)
        v = torch.randn(3, 2, 24, dtype=torch.float64)
        offsets = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
        index1 = torch.zeros(4, dtype=torch.int32)
        table = torch.randn(5, 2, 24, 3, dtype=torch.float64)
        rel_idx = torch.zeros(4, 3, dtype=torch.int32)
        r1 = _error_case("C4_hdim_invalid_error_path(fwd)", "hdim error path",
                         lambda: golden_attention_step2_with_rel_pos_value_v2_fwd(
                             attn, v, offsets, index1, table, rel_idx),
                         ValueError, msg_sub="d != 16 and d != 32")
        r2 = _error_case("C4_hdim_invalid_error_path(bwd)", "hdim error path",
                         lambda: golden_attention_step2_with_rel_pos_value_v2_bwd(
                             torch.randn(3, 2, 24, dtype=torch.float64),
                             attn, v, offsets, index1, table, rel_idx),
                         ValueError, msg_sub="d != 16 and d != 32")
        return r1, r2
    add(c4)

    # C5: h=1 single head
    def c5():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            3, 1, 16, [2, 1, 3], seed=55
        )
        return _numeric_case("C5_single_head", "h=1",
                             attn, v, offsets, index1, table, rel_idx, grad_out)
    add(c5)

    # C6: index1 repeated -> grad_v atomic-collision hotspot; closed-form check:
    # the referenced grad_v row == sum of per-m contributions, all other rows 0
    def c6():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            3, 2, 16, [2, 3, 1], seed=66, dup_index1=True
        )
        result = _numeric_case("C6_index1_duplicate", "index1 repeated",
                               attn, v, offsets, index1, table, rel_idx, grad_out)
        ga, gv, _ = golden_attention_step2_with_rel_pos_value_v2_bwd(
            grad_out, attn, v, offsets, index1, table, rel_idx)
        offs = offsets.long()
        seg = _seg_of_m(offs, v.shape[0])
        contrib = attn.unsqueeze(-1) * grad_out[seg]
        row = int(index1[0])
        result[1].extend(m for ok, m in [
            (_allclose(gv[row], contrib.sum(dim=0), 1e-12, 1e-9),
             "dup-index1 grad_v row != summed contributions"),
            (bool((gv[:row] == 0).all()) and bool((gv[row + 1:] == 0).all()),
             "non-referenced grad_v rows not zero"),
        ] if not ok)
        return result
    add(c6)

    # C7: rel_idx repeated -> grad_table three-way atomic-collision hotspot;
    # closed-form check per j slot at the referenced table row
    def c7():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            3, 2, 16, [2, 3, 1], seed=77, dup_rel_idx=True
        )
        result = _numeric_case("C7_rel_idx_duplicate", "rel_idx repeated",
                               attn, v, offsets, index1, table, rel_idx, grad_out)
        _, _, gt = golden_attention_step2_with_rel_pos_value_v2_bwd(
            grad_out, attn, v, offsets, index1, table, rel_idx)
        offs = offsets.long()
        seg = _seg_of_m(offs, v.shape[0])
        contrib = attn.unsqueeze(-1) * grad_out[seg]
        r = [int(rel_idx[0, j]) for j in range(3)]
        checks = []
        for j in range(3):
            others = [x for x in range(3) if x != j]
            rows_others = [x for x in range(table.shape[0]) if x not in r]
            zero_ok = all(bool((gt[x, :, :, jj] == 0).all())
                          for x in rows_others for jj in others)
            checks.append((_allclose(gt[r[j], :, :, j], contrib.sum(dim=0), 1e-12, 1e-9),
                           f"dup-rel_idx grad_table slot j={j} row {r[j]} != summed contributions"))
            checks.append((zero_ok, f"grad_table untouched slots not zero (j={j})"))
        result[1].extend(m for ok, m in checks if not ok)
        return result
    add(c7)

    # C8: uneven segment lengths incl. empty + long segments, larger N x h
    # (load-balance / multi-core allocation class). Full gradcheck stays
    # affordable because the golden fwd is O(1)-batched over M (no scalar
    # double loop).
    def c8():
        seg_lens = [0, 1, 64, 0, 2, 100, 17, 0, 128, 3,
                    0, 1, 8, 5, 0, 33, 2, 0, 44, 1,
                    0, 6, 2, 7, 1]
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            25, 6, 16, seg_lens, seed=88, n_table=31
        )
        return _numeric_case("C8_uneven_segments_large", "n_max uneven / large N x h",
                             attn, v, offsets, index1, table, rel_idx, grad_out)
    add(c8)

    # C9: float32 main path (the dtype NPU parity will actually run on);
    # gradcheck stays on the float64 cases (central differencing in fp32 is
    # noise-dominated), dtype-following + determinism + order + parity cover it
    def c9():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            4, 2, 16, [2, 1, 3, 0], seed=99, dtype=torch.float32
        )
        return _numeric_case("C9_float32_main_path", "dtype-follows-input",
                             attn, v, offsets, index1, table, rel_idx, grad_out,
                             gradcheck=False, parity_atol=1e-4, parity_rtol=1e-4)
    add(c9)

    # C10: offsets contract error paths: length must be N+1 and
    # must be non-decreasing CSR, on both fwd and bwd
    def c10():
        attn, v, offsets, index1, table, rel_idx, grad_out = _build_inputs(
            4, 2, 16, [2, 1, 3, 0], seed=1010
        )
        bad_len = offsets[:-1].clone()  # N instead of N+1
        bad_order = offsets.clone()
        bad_order[2] = bad_order[1] + 5  # violates non-decreasing
        r1 = _error_case("C10_offsets_not_N+1(fwd)", "offsets N+1 contract",
                         lambda: golden_attention_step2_with_rel_pos_value_v2_fwd(
                             attn, v, bad_len, index1, table, rel_idx),
                         ValueError)
        r2 = _error_case("C10_offsets_not_N+1(bwd)", "offsets N+1 contract",
                         lambda: golden_attention_step2_with_rel_pos_value_v2_bwd(
                             grad_out, attn, v, bad_len, index1, table, rel_idx),
                         ValueError)
        r3 = _error_case("C10_offsets_non_decreasing(fwd)", "offsets CSR contract",
                         lambda: golden_attention_step2_with_rel_pos_value_v2_fwd(
                             attn, v, bad_order, index1, table, rel_idx),
                         ValueError)
        return r1, r2, r3
    add(c10)

    return cases


# ---------------------------------------------------------------------------
# self-check main (result-tuple normalization before unpacking)
# ---------------------------------------------------------------------------

def run_self_check():
    # Single thread: on many-core hosts (640 logical CPUs observed) the OMP
    # oversubscription tax makes every small-tensor op ~500x slower (fwd
    # 230ms -> 0.46ms measured). CORRECTNESS IS THREAD-COUNT-INVARIANT --
    # fwd output and the index_add_ ascending-order claims were verified
    # bitwise identical at 640 vs 1 threads -- so NPU parity may run multi-threaded,
    # but pinning 1 thread keeps drivers fast.
    torch.set_num_threads(1)
    cases = build_case_matrix()
    print("=" * 64)
    print("attention_step2_with_rel_pos_value_v2 golden self-check (fwd + bwd)")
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

def _build_selfcheck_inputs(n, h, d, seg_lens, seed, dup_index1=False, dup_rel=False, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    m = int(sum(seg_lens))
    attn = torch.randn(m, h, generator=gen, dtype=dtype)
    v = torch.randn(n, h, d, generator=gen, dtype=dtype)
    offsets = torch.tensor([0] + torch.tensor(seg_lens).cumsum(0).tolist(), dtype=torch.int32)
    index1 = torch.randint(0, n, (m,), generator=gen, dtype=torch.int32)
    if dup_index1 and m >= 2:
        index1[:] = index1[:1]  # grad_v 冲突热点（全 m 同一 v 行）
    l_cap = 2 * m if not dup_rel else 1  # 冲突流 L=1 强制 r1==r2==r3 三路同表项（跨路 lane 互异语义）
    table = torch.randn(l_cap, h, d, 3, generator=gen, dtype=dtype)
    rel_idx = torch.randint(0, l_cap, (m, 3), generator=gen, dtype=torch.int32)
    if dup_rel and m >= 2:
        rel_idx[:] = rel_idx[:1]  # grad_table 冲突热点
    grad_out = torch.randn(n, h, d, generator=gen, dtype=dtype)
    return attn, v, offsets, index1, table, rel_idx, grad_out


def _selfcheck_numeric_case(name, edge_class, attn, v, index0_offsets, index1, table, rel_idx, grad_out, n_max=None):
    checks = []
    out1 = golden_attention_step2_with_rel_pos_value_v2_fwd(attn, v, index0_offsets, index1, table, rel_idx, n_max)
    ga1, gv1, gt1 = golden_attention_step2_with_rel_pos_value_v2_bwd(
        grad_out, attn, v, index0_offsets, index1, table, rel_idx, n_max)
    out2 = golden_attention_step2_with_rel_pos_value_v2_fwd(attn, v, index0_offsets, index1, table, rel_idx, n_max)
    ga2, gv2, gt2 = golden_attention_step2_with_rel_pos_value_v2_bwd(
        grad_out, attn, v, index0_offsets, index1, table, rel_idx, n_max)

    n, h, d = v.shape
    m = attn.shape[0]
    checks.append((out1.shape == (n, h, d), f"fwd shape {tuple(out1.shape)} != {(n, h, d)}（v 透传语义）"))
    checks.append((ga1.shape == (m, h), "grad_attn shape mismatch"))
    checks.append((gv1.shape == v.shape and gt1.shape == table.shape, "grad_v/grad_table shape mismatch"))
    checks.append((torch.equal(out1, out2), "fwd rerun not bit-identical (determinism broken)"))
    checks.append(
        (torch.equal(ga1, ga2) and torch.equal(gv1, gv2) and torch.equal(gt1, gt2),
         "bwd rerun not bit-identical (determinism broken)"))

    # gradcheck（f64 小用例；loss = <fwd, grad_out> 的解析梯度应与 golden bwd 三输出全等）：
    #   d(loss)/d(attn) = Σ_{m∈seg} go·(tsum+v) ≡ grad_attn（双向验证 grad_attn 无 attn 因子，
    #   语义锚）；d(loss)/d(v) ≡ grad_v；d(loss)/d(table) ≡ grad_table
    if attn.dtype == torch.float64 and attn.numel() + v.numel() + table.numel() <= 4096:
        loss_fn = lambda: (golden_attention_step2_with_rel_pos_value_v2_fwd(
            attn, v, index0_offsets, index1, table, rel_idx) * grad_out).sum()
        num_a, num_v, num_t = _numerical_grads(loss_fn, [attn, v, table])
        checks.append((_allclose(num_a, ga1, atol=1e-8, rtol=1e-5),
                       "d(loss)/d(attn) vs golden grad_attn mismatch（⛔ 无 attn 因子语义锚）"))
        checks.append((_allclose(num_v, gv1, atol=1e-8, rtol=1e-5), "grad_v vs numerical gradient mismatch"))
        checks.append((_allclose(num_t, gt1, atol=1e-8, rtol=1e-5), "grad_table vs numerical gradient mismatch"))

    # f64 独立向量化参照（公式正确性兜底；f32 路径精度由 NPU 对拍三档 gate 承载）
    a64, v64, t64 = attn.double(), v.double(), table.double()
    g64 = golden_attention_step2_with_rel_pos_value_v2_fwd(a64, v64, index0_offsets, index1, t64, rel_idx)
    vf = _vectorized_fwd(a64, v64, index0_offsets, index1, t64, rel_idx)
    diff = float((vf - g64).abs().max()) if g64.numel() else 0.0
    checks.append((_allclose(g64, vf, atol=1e-9, rtol=1e-7), f"fwd vs vectorized ref mismatch (max_abs={diff:.3e})"))
    return _check_case(name, edge_class, checks)


def build_golden_case_matrix():
    """>=7 例覆盖 edge_cases 7 类 + 路径×边界交叉。"""
    cases = []

    # C1: 空段（s==e）：output 行 0 / grad_attn 段行不产出 / 无散射；未引用 v 行 grad_v 保持 0
    def c1():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(5, 2, 16, [2, 0, 3, 1, 0], seed=11)
        result = _selfcheck_numeric_case("C1_empty_segment", "empty segment", attn, v, offs, idx1, table, rel, go)
        out = golden_attention_step2_with_rel_pos_value_v2_fwd(attn, v, offs, idx1, table, rel)
        gv = golden_attention_step2_with_rel_pos_value_v2_bwd(go, attn, v, offs, idx1, table, rel)[1]
        result[1].extend(msg for ok, msg in [
            (bool((out[1] == 0).all()) and bool((out[4] == 0).all()), "empty segment output row not zero"),
            (bool((gv[2] == 0).all()), "unused v row grad_v not zero"),
        ] if not ok)
        return result
    cases.append(c1)

    # C2: hdim=16 模板路径
    def c2():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(4, 3, 16, [1, 4, 2, 3], seed=12)
        return _selfcheck_numeric_case("C2_hdim16", "hdim 16 dual path", attn, v, offs, idx1, table, rel, go)
    cases.append(c2)

    # C3: hdim=32 模板路径
    def c3():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(4, 3, 32, [1, 4, 2, 3], seed=13)
        return _selfcheck_numeric_case("C3_hdim32", "hdim 32 dual path", attn, v, offs, idx1, table, rel, go)
    cases.append(c3)

    # C4: hdim 非法报错（golden ValueError ↔ 桥接 RuntimeError ↔ launcher throw）
    def c4():
        return _error_case("C4_hdim_not_16_32", "hdim invalid error path",
            lambda: golden_attention_step2_with_rel_pos_value_v2_fwd(
                torch.randn(3, 2, dtype=torch.float64), torch.randn(2, 2, 20, dtype=torch.float64),
                torch.tensor([0, 1, 2, 3], dtype=torch.int32), torch.zeros(3, dtype=torch.int32),
                torch.randn(2, 2, 20, 3, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.int32)),
            ValueError)
    cases.append(c4)

    # C5: h=1 单头
    def c5():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(3, 1, 16, [2, 3, 1], seed=15)
        return _selfcheck_numeric_case("C5_h1_single_head", "h=1 single head", attn, v, offs, idx1, table, rel, go)
    cases.append(c5)

    # C6: index1 全重复（grad_v 原子冲突热点）
    def c6():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(4, 2, 16, [4, 4, 4, 4], seed=16, dup_index1=True)
        return _selfcheck_numeric_case("C6_index1_duplicate", "index1 repeated (grad_v collision)", attn, v, offs, idx1, table,
            rel, go)
    cases.append(c6)

    # C7: rel_idx 全重复（grad_table 三路同址冲突热点；r1==r2==r3 跨路 lane 互异语义）
    def c7():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(4, 2, 16, [4, 4, 4, 4], seed=17, dup_rel=True)
        return _selfcheck_numeric_case("C7_rel_idx_duplicate", "rel_idx repeated (grad_table collision)", attn, v, offs, idx1,
            table, rel, go)
    cases.append(c7)

    # C8: 大 M / 段长不均（chunk 多轮 + n_max 上界声明）
    def c8():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(5, 2, 16, [512, 1, 300, 37, 1024], seed=18)
        return _selfcheck_numeric_case("C8_large_M_uneven", "large M / uneven segments (chunk multi-round)", attn, v, offs,
            idx1, table, rel, go, n_max=1024)
    cases.append(c8)

    # C9: hdim=32 × 重复 × 空段交叉（路径×边界）
    def c9():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(8, 3, 32, [4, 0, 9, 2, 0, 5, 1, 0], seed=19,
            dup_index1=True)
        return _selfcheck_numeric_case("C9_hdim32_dup_empty_cross", "hdim32 × dup × empty cross", attn, v, offs, idx1,
            table, rel, go)
    cases.append(c9)

    # C10: hdim=16 × rel 重复 × 空段交叉（路径×边界）
    def c10():
        attn, v, offs, idx1, table, rel, go = _build_selfcheck_inputs(6, 4, 16, [6, 0, 3, 8, 0, 2], seed=20, dup_rel=True)
        return _selfcheck_numeric_case("C10_hdim16_rel_dup_cross", "hdim16 × rel dup × empty cross", attn, v, offs,
            idx1, table, rel, go)
    cases.append(c10)
    return cases


def golden_main():
    """golden CPU 自校验入口（attention_step1_v2 先例同构：前置自校验 → NPU unittest）。"""
    cases = build_golden_case_matrix()
    total = len(cases)
    passed = 0
    print("=" * 76)
    print("attention_step2_with_rel_pos_value_v2 golden 验证报告 (内联 golden, CPU 基准)")
    print("=" * 76)
    print(f"[用例矩阵] 共 {total} 例（edge_cases 7 类全覆盖 + 路径×边界交叉）")
    for case in cases:
        name, failures = case()
        case_ok = not failures
        passed += 1 if case_ok else 0
        print(f"  {name:<32} {'PASS' if case_ok else 'FAIL'}")
    print("=" * 76)
    print(f"结果: passed={passed}/{total}  failed={total - passed}")
    ok = passed == total and total >= 7
    print(f"自校验结论: {'PASS — 基准生效（NPU 对拍 / 回归基准）' if ok else 'FAIL'}")
    print("=" * 76)
    return 0 if ok else 1


# ═══════════════════════ Part 3: NPU 精度对拍测试 ═══════════════════════

import torch_npu  # noqa: E402,F401  NPU 实跑强制
from torch_npu.testing.testcase import TestCase, run_tests  # noqa: E402

import ad_driving  # noqa: E402  部署面契约: 触发 _set_env
from ad_driving.ops.attention_step2_with_rel_pos_value_v2 import (  # noqa: E402
    attention_step2_with_rel_pos_value_v2)

CONSISTENCY_ROUNDS = 3
_ATOL_FWD = 1e-5        # 紧档（m 升序确定性化等价改写，预期近逐位）
_ATOL_GRAD_ATTN = 1e-5  # 直写紧档（唯一写者 + 固定归约序）
_ATOL_GRAD_V = 1e-4     # 原子宽容档（index1 可重复）
_ATOL_GRAD_TABLE = 1e-4  # 原子宽容档（rel_idx 可重复）
_ATOL_COLLISION = 5e-4  # 冲突 K≥1024 单点档（定量归因档）


def _seed_of(name):
    return sum(ord(c) for c in name)


def _npu_case(case):
    """NPU 侧输入（CPU golden 消费 .cpu() 副本，构造确定性一致）；API 形态 = 上游 API 序。"""
    return (case["attn"].npu(), case["v"].npu(), case["index0_offsets"].npu(), case["n_max"], case["index1"].npu(),
        case["table"].npu(), case["rel_idx"].npu())


def _assert_close(name, npu_out, golden_out, atol):
    a = npu_out.detach().cpu().double()
    b = golden_out.double()
    if a.shape != b.shape:
        raise AssertionError(f"[{name}] shape 失配: npu {tuple(a.shape)} vs golden {tuple(b.shape)}")
    max_abs = (a - b).abs().max().item() if a.numel() else 0.0
    if not torch.allclose(a, b, atol=atol, rtol=0.0):
        raise AssertionError(f"[{name}] allclose(atol={atol}) 失败: max_abs={max_abs:.3e}")


def build_npu_case_matrix():
    """NPU 用例矩阵（与 golden 矩阵同构、f32 路径；冲突档独立标注 atol）。"""
    cases = []

    def add_f32(name, edge_class, n, h, d, seg_lens, seed, dup_index1=False, dup_rel=False, atol_gv=None,
                atol_gt=None, zero_check=False, n_max=None):
        gen = torch.Generator().manual_seed(seed)
        m = int(sum(seg_lens))
        offs = torch.tensor([0] + torch.tensor(seg_lens).cumsum(0).tolist(), dtype=torch.int32)
        l_cap = 2 * m if not dup_rel else 1
        attn = torch.randn(m, h, generator=gen, dtype=torch.float32)
        v = torch.randn(n, h, d, generator=gen, dtype=torch.float32)
        index1 = torch.randint(0, n, (m,), generator=gen, dtype=torch.int32)
        if dup_index1 and m >= 2:
            index1[:] = index1[:1]
        table = torch.randn(l_cap, h, d, 3, generator=gen, dtype=torch.float32)
        rel_idx = torch.randint(0, l_cap, (m, 3), generator=gen, dtype=torch.int32)
        if dup_rel and m >= 2:
            rel_idx[:] = rel_idx[:1]
        cases.append({"name": name, "edge_class": edge_class, "attn": attn, "v": v, "index0_offsets": offs,
            "n_max": n_max if n_max is not None else max(seg_lens), "index1": index1, "table": table,
            "rel_idx": rel_idx, "atol_gv": atol_gv or _ATOL_GRAD_V, "atol_gt": atol_gt or _ATOL_GRAD_TABLE,
            "zero_check": zero_check})

    add_f32("case01_hdim16_baseline", "① hdim=16 基线（含空段/尾段）", 5, 2, 16, [2, 0, 3, 1, 0], 101,
        zero_check=True)
    add_f32("case02_hdim32", "② hdim=32 双路径", 4, 3, 32, [1, 4, 2, 3], 102)
    add_f32("case03_h1_single_head", "③ h=1 单头", 3, 1, 16, [2, 3, 1], 103)
    add_f32("case04_index1_heavy_dup", "④ index1 全重复（grad_v 冲突热点）", 4, 2, 16, [4, 4, 4, 4], 104,
        dup_index1=True)
    add_f32("case05_rel_heavy_dup", "⑤ rel_idx 全重复（grad_table 三路同址冲突）", 4, 2, 16, [4, 4, 4, 4], 105,
        dup_rel=True)
    add_f32("case06_empty_segments", "⑥ 空段（output 行 0 / grad_attn 无行 / 无散射）", 7, 2, 16,
        [0, 0, 6, 0, 0, 4, 0], 106, zero_check=True)
    add_f32("case07_large_m_uneven", "⑦ 大 M / 段长不均（chunk 多轮，n_max=1024）", 5, 2, 16,
        [512, 1, 300, 37, 1024], 107, n_max=1024)
    add_f32("case08_collision_k1024", "⑧ 冲突 K≥1024 档（atol=5e-4）", 2, 2, 16, [1024, 1024], 108,
        dup_index1=True, dup_rel=True, atol_gv=_ATOL_COLLISION, atol_gt=_ATOL_COLLISION)
    add_f32("case09_hdim32_dup_empty_cross", "⑨ hdim=32 × 重复 × 空段交叉", 8, 3, 32,
        [4, 0, 9, 2, 0, 5, 1, 0], 109, dup_index1=True, zero_check=True)
    add_f32("case10_hdim16_rel_dup_cross", "⑩ hdim=16 × rel 重复 × 空段交叉", 6, 4, 16,
        [6, 0, 3, 8, 0, 2], 110, dup_rel=True, zero_check=True)
    return cases


class TestAttentionStep2WithRelPosValueV2(TestCase):
    """attention_step2_with_rel_pos_value_v2 NPU 精度对拍（fwd+bwd 全链路 autograd；
    判据分化：fwd/grad_attn 紧档 + grad_v/grad_table 宽档 + 多轮自一致）。"""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise RuntimeError("NPU 不可用——本测试强制 NPU 实跑, 禁止 CPU 回退冒充通过")

    def _run_fwd_bwd(self, case):
        name = case["name"]
        attn, v, offs, n_max, idx1, table, rel = _npu_case(case)
        h = attn.shape[1]
        # golden（CPU 确定性；输入取 NPU 侧同源 f32 张量的 CPU 副本）
        attn_c, v_c, offs_c, idx1_c, table_c, rel_c = (attn.cpu(), v.cpu(), offs.cpu(), idx1.cpu(), table.cpu(),
            rel.cpu())
        out_g = golden_attention_step2_with_rel_pos_value_v2_fwd(attn_c, v_c, offs_c, idx1_c, table_c, rel_c)
        gen = torch.Generator().manual_seed(_seed_of(name))
        grad = torch.randn(v.shape[0], h, v.shape[2], generator=gen, dtype=torch.float32).npu()
        ga_g, gv_g, gt_g = golden_attention_step2_with_rel_pos_value_v2_bwd(grad.cpu(), attn_c, v_c, offs_c, idx1_c,
            table_c, rel_c)

        # NPU fwd + bwd（全链路 autograd，同时校验 backward 返回序
        # (grad_attn, grad_v, None, None, None, grad_table, None)）
        attn_l = attn.detach().clone().requires_grad_(True)
        v_l = v.detach().clone().requires_grad_(True)
        table_l = table.detach().clone().requires_grad_(True)
        out = attention_step2_with_rel_pos_value_v2(attn_l, v_l, offs, n_max, idx1, table_l, rel)
        self.assertEqual(tuple(out.shape), tuple(v.shape))
        out.backward(grad)

        _assert_close(f"{name}/fwd", out, out_g, _ATOL_FWD)
        _assert_close(f"{name}/grad_attn", attn_l.grad, ga_g, _ATOL_GRAD_ATTN)
        _assert_close(f"{name}/grad_v", v_l.grad, gv_g, case["atol_gv"])
        _assert_close(f"{name}/grad_table", table_l.grad, gt_g, case["atol_gt"])
        # 零保持验证（空段 output 行精确 0；未被 index1 引用 v 行 grad_v / 未被 rel 引用表项
        # grad_table 精确 0；offsets 未覆盖的 m 行 grad_attn 精确 0）
        if case.get("zero_check"):
            offs_l = offs.cpu().long()
            for q in range(v.shape[0]):
                if int(offs_l[q]) == int(offs_l[q + 1]):
                    self.assertEqual(float(out.detach()[q].abs().max()), 0.0, f"[{name}] 空段 output 行非零")
            referenced = torch.zeros(v.shape[0], dtype=torch.bool)
            referenced[idx1.cpu().long()] = True
            if bool((~referenced).any()):
                unused_max = v_l.grad.detach()[~referenced.to(v_l.grad.device)].abs().max().item()
                self.assertEqual(unused_max, 0.0, f"[{name}] 未引用 v 行 grad_v 非零: {unused_max}")
            rel_used = torch.zeros(table.shape[0], dtype=torch.bool)
            rel_used[rel.cpu().long().view(-1)] = True
            if bool((~rel_used).any()):
                unused_t = table_l.grad.detach()[~rel_used.to(table_l.grad.device)].abs().max().item()
                self.assertEqual(unused_t, 0.0, f"[{name}] 未引用表项 grad_table 非零: {unused_t}")
            covered = int(offs_l[-1])
            if covered < attn.shape[0]:
                tail_max = attn_l.grad.detach()[covered:].abs().max().item()
                self.assertEqual(tail_max, 0.0, f"[{name}] offsets 未覆盖 m 行 grad_attn 非零: {tail_max}")

    # ── 边界矩阵逐类（edge_cases 7 类 + 路径×边界）──

    def test_c1_hdim16_baseline(self):
        self._run_fwd_bwd(build_npu_case_matrix()[0])

    def test_c2_hdim32(self):
        self._run_fwd_bwd(build_npu_case_matrix()[1])

    def test_c3_h1_single_head(self):
        self._run_fwd_bwd(build_npu_case_matrix()[2])

    def test_c4_index1_dup(self):
        self._run_fwd_bwd(build_npu_case_matrix()[3])

    def test_c5_rel_dup(self):
        self._run_fwd_bwd(build_npu_case_matrix()[4])

    def test_c6_empty_segments(self):
        self._run_fwd_bwd(build_npu_case_matrix()[5])

    def test_c7_large_m(self):
        self._run_fwd_bwd(build_npu_case_matrix()[6])

    def test_c8_collision_k1024(self):
        self._run_fwd_bwd(build_npu_case_matrix()[7])

    def test_c9_hdim32_cross(self):
        self._run_fwd_bwd(build_npu_case_matrix()[8])

    def test_c10_hdim16_cross(self):
        self._run_fwd_bwd(build_npu_case_matrix()[9])

    # ── 报错路径（双道报错；禁止静默兜底）──

    def test_hdim_rejected(self):
        """hdim∉{16,32}：桥接抛 "d != 16 and d != 32"（源码 throw 语义）。"""
        attn = torch.randn(3, 2, device="npu", dtype=torch.float32)
        v = torch.randn(2, 2, 20, device="npu", dtype=torch.float32)
        offs = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int32)
        idx1 = torch.zeros(3, device="npu", dtype=torch.int32)
        table = torch.randn(2, 2, 20, 3, device="npu", dtype=torch.float32)
        rel = torch.zeros(3, 3, device="npu", dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            attention_step2_with_rel_pos_value_v2(attn, v, offs, 3, idx1, table, rel)

    def test_multi_run_consistency(self):
        """多轮自一致（fwd/grad_attn 直写档位级一致 torch.equal；grad_v/table 原子档漂移超档即 fail）。"""
        case = build_npu_case_matrix()[0]
        attn, v, offs, n_max, idx1, table, rel = _npu_case(case)
        outs, gas, gvs, gts = [], [], [], []
        for _ in range(CONSISTENCY_ROUNDS):
            attn_l = attn.detach().clone().requires_grad_(True)
            v_l = v.detach().clone().requires_grad_(True)
            table_l = table.detach().clone().requires_grad_(True)
            out = attention_step2_with_rel_pos_value_v2(attn_l, v_l, offs, n_max, idx1, table_l, rel)
            grad = torch.randn(v.shape[0], v.shape[1], v.shape[2],
                generator=torch.Generator().manual_seed(112), dtype=torch.float32).npu()
            out.backward(grad)
            outs.append(out.detach().clone())
            gas.append(attn_l.grad.detach().clone())
            gvs.append(v_l.grad.detach().clone())
            gts.append(table_l.grad.detach().clone())
        for r in range(1, CONSISTENCY_ROUNDS):
            self.assertTrue(torch.equal(outs[0].cpu(), outs[r].cpu()), f"fwd(直写) 第 {r} 轮位级漂移")
            self.assertTrue(torch.equal(gas[0].cpu(), gas[r].cpu()), f"grad_attn(直写) 第 {r} 轮位级漂移")
            gv_drift = (gvs[0].cpu().double() - gvs[r].cpu().double()).abs().max().item()
            self.assertLessEqual(gv_drift, _ATOL_GRAD_V, f"grad_v(原子) 第 {r} 轮漂移 {gv_drift:.3e} 超档")
            gt_drift = (gts[0].cpu().double() - gts[r].cpu().double()).abs().max().item()
            self.assertLessEqual(gt_drift, _ATOL_GRAD_TABLE, f"grad_table(原子) 第 {r} 轮漂移 {gt_drift:.3e} 超档")


if __name__ == "__main__":
    passed, total = run_self_check()
    if passed != total:
        print("Part 1 golden 自校验失败 — 基准无辜前提破坏, 跳过 golden_main 与 NPU 对拍")
        sys.exit(1)
    golden_exit = golden_main()
    if golden_exit != 0:
        print("golden CPU 自校验失败 — 基准无辜前提破坏, 跳过 NPU 对拍")
        sys.exit(golden_exit)
    run_tests()
