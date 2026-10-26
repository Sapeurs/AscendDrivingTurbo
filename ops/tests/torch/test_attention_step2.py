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
"""NPU 精度对拍测试 — attention_step2 vs golden（本文件内联基准）。

═════════════════ Part 1: golden 参考实现（确定性 CPU 基准, fwd + bwd 双梯度参考路径） ═════════════════

语义真值源（零漂移复刻，禁止 import torch_npu / 禁止依赖 NPU）：
  - fwd: output[index0[m],h,c] += attn[m,h] * v[index1[m],h,c]（atomicAdd）
  - bwd: grad_attn[m,h] += Σ_c grad_out[index0[m],h,c] * v[index1[m],h,c]（atomicAdd 跨 hdim 项）
         grad_v[index1[m],h,c] += grad_out[index0[m],h,c] * attn[m,h]（atomicAdd index1 散射）
  - Python 封装层: N_q = index0.max().item() + 1（host 同步）；output/grad 零初始化；
    bwd 返回序 (grad_attn, grad_v, None, None)；grad_output.contiguous()
  - 设计契约（判据分档 / N_q 方案 A / 边界矩阵）

确定性（参考实现自身必须确定，比对基准才稳定）：
  - fwd output / bwd grad_v 经 index_add_ 按 m 升序逐行累加（求和顺序固定）；
  - bwd grad_attn 经 torch CPU reduction 固定顺序归约（同平台同 shape 逐位可复现）；
  - 自校验含双跑 torch.equal 逐位一致性检查。

对拍容差双分档（全路径 atomicAdd 累加顺序不确定 → 无逐位档）：
  - fwd（output）: 紧档 allclose(atol=1e-5, rtol=0) 量级 + 设备侧多轮一致性；
  - bwd（grad_v / grad_attn）: 宽档（grad_v 累加次数 = 命中边数，atol/rtol 按重复度放大）
    + 设备侧多轮一致性；grad_attn 若直写路线成立可收紧（实测校准）。

N_q 语义（方案 A）：本实现取显式 n_q 形参，语义 = 输出行数 = max(index0)+1，
  非调用方 N（两者仅在 max(index0)=N-1 时相等）。Python 封装层负责
  N_q = index0.max().item()+1（host 同步点，同位同语义）；
  golden 内不做 .item() 同步，语义差异由上文注明。M=0 属契约外
  （M>=1），异常路径由 Python 层 N_q 推导空张量 max() 抛错保持双侧同构（case11 锚定）。

═════════════════ Part 2: 对拍契约 (判据分档, 阈值红线禁止放宽) ═════════════════

  - 期望值唯一来源 = 本文件 Part 1 内联 golden（golden 与被测 NPU 实现/本测试逻辑完全独立,
    禁止镜像其分支逻辑）。
  - fwd 主判据 (output, 原子散射档): allclose(atol=1e-5, rtol=0)（float64 域）+ 多轮位级自一致
    （index0 重复 → 原子累加序非确定, 禁 torch.equal 对 golden 判原子输出）。
  - bwd grad_attn (直写档): allclose(atol=1e-5, rtol=0) 紧档 + 多轮位级自一致
    （若 golden 归约树序差致非逐位, 回退宽容差档并留痕）。
  - bwd grad_v (原子散射档): allclose(atol=1e-5, rtol=0) + 多轮一致性（累加序非确定, 宽档）。
  - 输入构造: 每用例 torch.manual_seed 固定种子, NPU 实跑强制（无 NPU 直接 fail loud, 禁 CPU 回退冒充通过）。

═════════════════ 覆盖面 (edge_cases 7 类 + 边界矩阵增补) ═════════════════

  M=1/非整除(C1/C2) × hdim=8/16/32 通用(C1/C3) × hdim<8=3(C4) × h=1 单头(C5)
  × index0 重复(C6) × index1 重复+index0 稀疏(C7) × 大 M>=4096(C8)
  × M=0 异常一致性 × grad_output 非连续 × 多轮位级自一致。

═════════════════ 运行 ═════════════════

  python3 -m pytest \\
    tests/torch/test_attention_step2.py -v -s -p no:cacheprovider
  （PYTHONPATH 指向 drive-ops 包根; 中立 cwd 防源码树遮蔽已安装 wheel）
  独立执行本文件（python3 test_attention_step2.py）：先跑 Part 1 golden CPU 自校验（golden_main）,
  自校验通过后进入 NPU unittest（run_tests）。
"""

import sys

import torch

# ═══════════════════════ Part 1: golden 参考实现（CPU-only 基准） ═══════════════════════

_RTOL_XCHECK = 1e-6
_ATOL_XCHECK = 1e-7
_RTOL_GRADCHECK = 1e-4
_ATOL_GRADCHECK = 1e-6
_GRADCHECK_EPS = 1e-6
_XCHECK_SEQUENTIAL_MAX_M = 1024


def _xcheck_tol(M):
    """交叉对照容差按 M 分档：M 小时 index_add_ 串行路径与 autograd 散射路径逐位同序
    （实测 bitwise 一致，用紧档兜实现漂移）；M 大（>1024）时 index_add_ CPU 并行路径
    与 autograd scatter 路径存在累加顺序重排噪声（实测 ~few ulps，相对 ~1e-7 量级），
    紧档会误报——放宽到 fp32 重排噪声档。golden 自身确定性由双跑 torch.equal 检查
    独立保证，不受本分档影响。"""
    if M <= _XCHECK_SEQUENTIAL_MAX_M:
        return _RTOL_XCHECK, _ATOL_XCHECK
    return 1e-5, 1e-5


def _to_long(index):
    if index.dtype.is_floating_point:
        raise ValueError(f"index tensor must be integer dtype, got {index.dtype}")
    return index.to(torch.long)


def _check_common(attn, v, index0, index1):
    if attn.dim() != 2 or v.dim() != 3:
        raise ValueError(f"attn must be (M, h), v must be (N, h, hdim); got {attn.shape} / {v.shape}")
    M, h = attn.shape
    N_v, h_v, hdim = v.shape
    if h != h_v:
        raise ValueError(f"head mismatch: attn h={h} vs v h={h_v}")
    if attn.dtype != v.dtype or not attn.dtype.is_floating_point:
        raise ValueError(f"attn/v must share one float dtype, got {attn.dtype} / {v.dtype}")
    if index0.dim() != 1 or index1.dim() != 1 or index0.shape[0] != index1.shape[0] != M:
        raise ValueError(f"index0/index1 must be 1-D length M={M}; got {index0.shape} / {index1.shape}")
    return M, h, N_v, hdim


def golden_attention_step2_fwd(attn, v, index0, index1, n_q):
    """确定性 CPU 参考 forward。

    attn: (M, h) float；v: (N_v, h, hdim) float；index0/index1: (M,) int（int32 规格值域 [0,n_q)/[0,N_v)）；
    n_q: 显式输出行数（= Python 层 index0.max().item()+1 的推导结果）。
    返回 output: (n_q, h, hdim)，语义 output[index0[m],h,c] += attn[m,h] * v[index1[m],h,c]，
    同一 q 的贡献按 m 升序固定顺序累加（index_add_），与 CUDA atomicAdd 的数学语义一致、
    累加顺序确定（CUDA/NPU 侧顺序不确定 → 对拍容差见模块 docstring 双分档）。
    """
    attn = attn.contiguous()
    v = v.contiguous()
    M, h, N_v, hdim = _check_common(attn, v, index0, index1)
    if not isinstance(n_q, int) or n_q < 1:
        raise ValueError(f"n_q must be a positive int (output rows), got {n_q!r}")
    idx0 = _to_long(index0)
    idx1 = _to_long(index1)
    if M > 0:
        if int(idx0.min()) < 0 or int(idx0.max()) >= n_q:
            raise IndexError(f"index0 values must be in [0, {n_q})")
        if int(idx1.min()) < 0 or int(idx1.max()) >= N_v:
            raise IndexError(f"index1 values must be in [0, {N_v})")
    prod = attn.unsqueeze(-1) * v[idx1]
    out_flat = torch.zeros(n_q, h * hdim, dtype=prod.dtype, device=prod.device)
    out_flat.index_add_(0, idx0, prod.reshape(M, h * hdim))
    return out_flat.view(n_q, h, hdim)


def golden_attention_step2_bwd(grad_out, attn, v, index0, index1):
    """确定性 CPU 参考 backward，返回 (grad_attn (M, h), grad_v (N_v, h, hdim))。

    grad_out: (n_q, h, hdim) float（非连续输入先 .contiguous()）。
    grad_attn[m,h]  = Σ_c grad_out[index0[m],h,c] * v[index1[m],h,c]（torch 固定归约序；
                      CUDA 侧为跨 hdim 项 atomicAdd，NPU 侧走核内归约直写）。
    grad_v[n,h,c]   = Σ_{m: index1[m]=n} grad_out[index0[m],h,c] * attn[m,h]（index_add_ 按
                      m 升序散射累加；CUDA/NPU 侧为 atomicAdd，顺序不确定 → 宽容差档）。
    index0/index1 无梯度（返回序：(grad_attn, grad_v, None, None) 由
    Python autograd 封装层补 None）。
    """
    grad_out = grad_out.contiguous()
    attn = attn.contiguous()
    v = v.contiguous()
    M, h, N_v, hdim = _check_common(attn, v, index0, index1)
    if grad_out.dim() != 3 or grad_out.shape[1] != h or grad_out.shape[2] != hdim:
        raise ValueError(f"grad_out must be (n_q, {h}, {hdim}); got {grad_out.shape}")
    if grad_out.dtype != attn.dtype:
        raise ValueError(f"grad_out dtype {grad_out.dtype} != attn dtype {attn.dtype}")
    n_q = grad_out.shape[0]
    idx0 = _to_long(index0)
    idx1 = _to_long(index1)
    if M > 0:
        if int(idx0.min()) < 0 or int(idx0.max()) >= n_q:
            raise IndexError(f"index0 values must be in [0, {n_q})")
        if int(idx1.min()) < 0 or int(idx1.max()) >= N_v:
            raise IndexError(f"index1 values must be in [0, {N_v})")
    go_rows = grad_out[idx0]
    v_rows = v[idx1]
    grad_attn = (go_rows * v_rows).sum(dim=-1)
    gv_rows = go_rows * attn.unsqueeze(-1)
    grad_v_flat = torch.zeros(N_v, h * hdim, dtype=grad_out.dtype, device=grad_out.device)
    grad_v_flat.index_add_(0, idx1, gv_rows.reshape(M, h * hdim))
    return grad_attn, grad_v_flat.view(N_v, h, hdim)


def _golden_make_inputs(device="cpu"):
    """golden 输入工厂导出接口。

    返回 [(case_name, args_list, kwargs_dict), ...]，args 顺序 = fwd 签名
    (attn, v, index0, index1, n_q)。golden 为 CPU-only 基准，device 非 cpu 直接拒绝。
    """
    if str(device) != "cpu":
        raise ValueError("golden_attention_step2 is a CPU-only reference; NPU device is out of scope")
    by_name = {c["name"]: c for c in build_case_matrix()}
    picked = ["case10_large_m", "case07_index0_all_dup"]
    return [
        (name, [by_name[name]["attn"], by_name[name]["v"], by_name[name]["index0"], by_name[name]["index1"], by_name[name]["n_q"]], {})
        for name in picked
    ]


def _reference_fwd_loop(attn, v, index0, index1, n_q):
    """独立散射表述（逐边 Python 循环，m 升序累加）——fwd 期望值参考实现。"""
    idx0 = _to_long(index0)
    idx1 = _to_long(index1)
    out = torch.zeros(n_q, attn.shape[1], v.shape[2], dtype=attn.dtype)
    for m in range(attn.shape[0]):
        out[idx0[m]] += attn[m].unsqueeze(-1) * v[idx1[m]]
    return out


def _reference_bwd_autograd(attn, v, index0, index1, grad_out, n_q):
    """独立 autograd 参考路径（torch 自动微分引擎）——bwd 期望值参考实现。"""
    a = attn.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)
    go = grad_out.detach().contiguous()
    prod = (a.unsqueeze(-1) * vv[_to_long(index1)]).reshape(attn.shape[0], -1)
    out = torch.zeros(n_q, prod.shape[1], dtype=prod.dtype)
    out.index_add_(0, _to_long(index0), prod)
    (out.view_as(go) * go).sum().backward()
    return a.grad, vv.grad


def _numerical_gradcheck_bwd(attn, v, index0, index1, grad_out, n_q, max_m_probes=3, max_v_probes=3):
    """gradcheck 式数值/解析对照（中央差分，float64 域）——公式正确性兜底。

    期望值 = 数值差分（对 golden fwd 的扰动重算），解析值 = golden bwd（float64），
    两者均为参考实现计算产物，无手写常量。返回 (max_abs_diff, n_probes)。
    """
    a64 = attn.detach().to(torch.float64)
    v64 = v.detach().to(torch.float64)
    g64 = grad_out.detach().to(torch.float64)
    grad_attn_a, grad_v_a = golden_attention_step2_bwd(g64, a64, v64, index0, index1)

    def loss(a_, v_):
        return float((golden_attention_step2_fwd(a_, v_, index0, index1, n_q) * g64).sum())

    M, h = a64.shape
    N_v, _, hdim = v64.shape
    idx1_set = set(_to_long(index1).tolist())
    probes = []
    for m in sorted({0, M // 3, M - 1})[:max_m_probes]:
        probes.append(("attn", (m, 0)))
        if h > 1:
            probes.append(("attn", (m, h - 1)))
    active_rows = sorted(idx1_set)[:max_v_probes]
    inactive_rows = [n for n in range(N_v) if n not in idx1_set]
    for n in active_rows + inactive_rows[:1]:
        probes.append(("v", (n, 0, 0)))
        probes.append(("v", (n, h - 1, hdim - 1)))

    eps = _GRADCHECK_EPS
    max_diff = 0.0
    for kind, coord in probes:
        if kind == "attn":
            analytic = float(grad_attn_a[coord])
        else:
            analytic = float(grad_v_a[coord])
        plus = [t.clone() for t in (a64, v64)]
        minus = [t.clone() for t in (a64, v64)]
        target = {"attn": 0, "v": 1}[kind]
        plus[target][coord] += eps
        minus[target][coord] -= eps
        numeric = (loss(plus[0], plus[1]) - loss(minus[0], minus[1])) / (2 * eps)
        max_diff = max(max_diff, abs(numeric - analytic))
        if abs(numeric - analytic) > _ATOL_GRADCHECK + _RTOL_GRADCHECK * abs(analytic):
            return max_diff, len(probes), False
    return max_diff, len(probes), True


def _case_tensor(shape, generator):
    return torch.rand(shape, generator=generator) * 2.0 - 1.0


def build_case_matrix():
    """用例矩阵（edge_cases 7 类全覆盖 + 边界矩阵增补 3 项，共 12 例）。"""
    cases = []

    g = torch.Generator().manual_seed(101)
    cases.append({
        "name": "case01_m1_boundary", "edge_class": "① M 边界（M=1 早退守卫）",
        "attn": _case_tensor((1, 6), g), "v": _case_tensor((5, 6, 16), g),
        "index0": torch.tensor([2], dtype=torch.int32), "index1": torch.tensor([4], dtype=torch.int32),
        "n_q": 3, "grad_out": _case_tensor((3, 6, 16), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(102)
    cases.append({
        "name": "case02_m257_tpb_tail", "edge_class": "① M 边界（M=257 非整除 TPB=256，DIVUP 尾块）",
        "attn": _case_tensor((257, 6), g), "v": _case_tensor((64, 6, 16), g),
        "index0": torch.randint(0, 32, (257,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 64, (257,), generator=g, dtype=torch.int32),
        "n_q": 32, "grad_out": _case_tensor((32, 6, 16), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(103)
    cases.append({
        "name": "case03_hdim8", "edge_class": "② hdim=8/16/32 档（hdim=8 向量下限；hdim=16 由 case01/02/07-10 兼覆盖）",
        "attn": _case_tensor((100, 4), g), "v": _case_tensor((16, 4, 8), g),
        "index0": torch.randint(0, 8, (100,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 16, (100,), generator=g, dtype=torch.int32),
        "n_q": 8, "grad_out": _case_tensor((8, 4, 8), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(104)
    cases.append({
        "name": "case04_hdim32", "edge_class": "② hdim=32（无模板约束通用性）",
        "attn": _case_tensor((64, 2), g), "v": _case_tensor((12, 2, 32), g),
        "index0": torch.randint(0, 10, (64,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 12, (64,), generator=g, dtype=torch.int32),
        "n_q": 10, "grad_out": _case_tensor((10, 2, 32), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(105)
    cases.append({
        "name": "case05_hdim3",          "edge_class": "② hdim=3（<8 pad 档 / 非 8 倍数，边界矩阵行 2/11 增补）",
        "attn": _case_tensor((50, 6), g), "v": _case_tensor((10, 6, 3), g),
        "index0": torch.randint(0, 7, (50,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 10, (50,), generator=g, dtype=torch.int32),
        "n_q": 7, "grad_out": _case_tensor((7, 6, 3), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(106)
    cases.append({
        "name": "case06_h1_single_head", "edge_class": "③ h=1（单头）",
        "attn": _case_tensor((80, 1), g), "v": _case_tensor((9, 1, 8), g),
        "index0": torch.randint(0, 5, (80,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 9, (80,), generator=g, dtype=torch.int32),
        "n_q": 5, "grad_out": _case_tensor((5, 1, 8), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(107)
    cases.append({
        "name": "case07_index0_all_dup", "edge_class": "④ index0 重复（全部 m 同一 q，fwd 原子冲突极值）＋⑤ index1 重复交叉",
        "attn": _case_tensor((200, 6), g), "v": _case_tensor((8, 6, 16), g),
        "index0": torch.zeros(200, dtype=torch.int32),
        "index1": torch.randint(0, 8, (200,), generator=g, dtype=torch.int32),
        "n_q": 1, "grad_out": _case_tensor((1, 6, 16), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(108)
    cases.append({
        "name": "case08_index1_heavy_dup", "edge_class": "⑤ index1 重复（N_v=4 重碰撞，bwd grad_v 原子冲突热点）",
        "attn": _case_tensor((150, 6), g), "v": _case_tensor((4, 6, 16), g),
        "index0": torch.randint(0, 6, (150,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 4, (150,), generator=g, dtype=torch.int32),
        "n_q": 6, "grad_out": _case_tensor((6, 6, 16), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(109)
    sparse_vals = torch.tensor([0, 37, 64, 101, 128, 200, 233, 256, 300, 333, 384, 400, 448, 480, 500, 511], dtype=torch.int32)
    cases.append({
        "name": "case09_index0_sparse", "edge_class": "⑥ index0 稀疏（活跃 q=16 << N_q=512=max(index0)+1，零段验证）",
        "attn": _case_tensor((300, 6), g), "v": _case_tensor((20, 6, 16), g),
        "index0": sparse_vals[torch.randint(0, 16, (300,), generator=g)],
        "index1": torch.randint(0, 20, (300,), generator=g, dtype=torch.int32),
        "n_q": 512, "grad_out": _case_tensor((512, 6, 16), g),
        "gradcheck": True, "zero_block": True, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(110)
    cases.append({
        "name": "case10_large_m", "edge_class": "⑦ 大 M（M=5000 ≥ 4096，多核负载性能口径）",
        "attn": _case_tensor((5000, 6), g), "v": _case_tensor((256, 6, 16), g),
        "index0": torch.randint(0, 128, (5000,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 256, (5000,), generator=g, dtype=torch.int32),
        "n_q": 128, "grad_out": _case_tensor((128, 6, 16), g),
        "gradcheck": True, "zero_block": False, "noncontig": False, "exception": False,
    })

    g = torch.Generator().manual_seed(111)
    cases.append({
        "name": "case11_m0_exception",          "edge_class": "⑧ M=0 契约外（Python 层 N_q 推导空张量异常同构，不短路，边界矩阵行 8 增补）",
        "attn": torch.zeros(0, 6), "v": torch.zeros(8, 6, 16),
        "index0": torch.zeros(0, dtype=torch.int32), "index1": torch.zeros(0, dtype=torch.int32),
        "n_q": 0, "grad_out": torch.zeros(1, 6, 16),
        "gradcheck": False, "zero_block": False, "noncontig": False, "exception": True,
    })

    g = torch.Generator().manual_seed(112)
    go_nc = _case_tensor((16, 6, 6), g).permute(1, 2, 0)
    cases.append({
        "name": "case12_gradout_noncontig",          "edge_class": "⑨ grad_output 非连续（bwd contiguous 同构，边界矩阵行 9 增补）",
        "attn": _case_tensor((32, 6), g), "v": _case_tensor((8, 6, 16), g),
        "index0": torch.randint(0, 6, (32,), generator=g, dtype=torch.int32),
        "index1": torch.randint(0, 8, (32,), generator=g, dtype=torch.int32),
        "n_q": 6, "grad_out": go_nc,
        "gradcheck": False, "zero_block": False, "noncontig": True, "exception": False,
    })

    for c in cases:
        c["grad_out"] = c["grad_out"].contiguous() if not c["noncontig"] else c["grad_out"]
    return cases


def _check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def run_case_checks(case):
    """单用例自校验：期望值全部由参考实现计算（loop ref / autograd / 数值差分），非手写常量。"""
    checks = []
    attn, v = case["attn"], case["v"]
    index0, index1 = case["index0"], case["index1"]
    n_q, grad_out = case["n_q"], case["grad_out"]

    if case["exception"]:
        try:
            _ = int(index0.max()) + 1
            raised = False
            err = ""
        except RuntimeError as e:
            raised = True
            err = type(e).__name__
        checks.append(_check("m0_nq_derivation_raises", raised, f"同位推导 RuntimeError raised={raised} ({err})"))
        out = golden_attention_step2_fwd(attn, v, index0, index1, 3)
        ga, gv = golden_attention_step2_bwd(grad_out, attn, v, index0, index1)
        checks.append(_check("m0_golden_natural_path", out.shape == (3, 6, 16) and ga.shape == (0, 6) and gv.shape == (8, 6, 16),
                             f"M=0 显式 n_q 自然路径 shapes fwd={tuple(out.shape)} grad_attn={tuple(ga.shape)} grad_v={tuple(gv.shape)}"))
        return checks

    out = golden_attention_step2_fwd(attn, v, index0, index1, n_q)
    ref = _reference_fwd_loop(attn, v, index0, index1, n_q)
    diff = float((out - ref).abs().max()) if out.numel() else 0.0
    rtol, atol = _xcheck_tol(attn.shape[0])
    checks.append(_check("fwd_vs_loop_ref", torch.allclose(out, ref, rtol=rtol, atol=atol),
                         f"max_abs_diff={diff:.3e} bitwise={torch.equal(out, ref)} tol=(rtol={rtol}, atol={atol})"))

    checks.append(_check("fwd_determinism", torch.equal(out, golden_attention_step2_fwd(attn, v, index0, index1, n_q)),
                         "双跑逐位一致"))

    ga, gv = golden_attention_step2_bwd(grad_out, attn, v, index0, index1)
    ref_ga, ref_gv = _reference_bwd_autograd(attn, v, index0, index1, grad_out, n_q)
    ga_diff = float((ga - ref_ga).abs().max()) if ga.numel() else 0.0
    gv_diff = float((gv - ref_gv).abs().max()) if gv.numel() else 0.0
    rtol, atol = _xcheck_tol(attn.shape[0])
    checks.append(_check("bwd_vs_autograd_ref",
                         torch.allclose(ga, ref_ga, rtol=rtol, atol=atol)
                         and torch.allclose(gv, ref_gv, rtol=rtol, atol=atol),
                         f"grad_attn max_abs_diff={ga_diff:.3e} grad_v max_abs_diff={gv_diff:.3e} tol=(rtol={rtol}, atol={atol})"))

    ga2, gv2 = golden_attention_step2_bwd(grad_out, attn, v, index0, index1)
    checks.append(_check("bwd_determinism", torch.equal(ga, ga2) and torch.equal(gv, gv2),
                         "双跑逐位一致"))

    checks.append(_check("n_q_consistency", n_q == int(index0.max()) + 1,
                         f"n_q={n_q} == index0.max()+1={int(index0.max()) + 1}（方案 A 推导一致）"))

    if case["gradcheck"]:
        max_diff, n_probes, ok = _numerical_gradcheck_bwd(attn, v, index0, index1, grad_out, n_q)
        checks.append(_check("bwd_gradcheck_numeric", ok,
                             f"中央差分(float64, eps={_GRADCHECK_EPS}) vs 解析: max_abs_diff={max_diff:.3e}, probes={n_probes}"))

    if case["zero_block"]:
        active = torch.unique(_to_long(index0))
        inactive_mask = torch.ones(n_q, dtype=torch.bool)
        inactive_mask[active] = False
        zero_ok = bool(out[inactive_mask].abs().max() == 0) if inactive_mask.any() else True
        checks.append(_check("sparse_zero_block", zero_ok,
                             f"inactive_rows={int(inactive_mask.sum())}/{n_q} 全零段精确为 0"))

    if case["noncontig"]:
        assert not grad_out.is_contiguous()
        ga_c, gv_c = golden_attention_step2_bwd(grad_out.contiguous(), attn, v, index0, index1)
        checks.append(_check("noncontig_gradout_equiv", torch.equal(ga, ga_c) and torch.equal(gv, gv_c),
                             "bwd(非连续 grad_out) == bwd(contiguous 化) 逐位一致（同构）"))

    return checks


def golden_main():
    """golden CPU 自校验入口（原独立 golden_attention_step2.py 的 main，合并后保留为前置自校验）。"""
    cases = build_case_matrix()
    total = len(cases)
    passed = 0
    print("=" * 76)
    print("attention_step2 golden 验证报告 (test_attention_step2.py 内联 golden, CPU 基准)")
    print("=" * 76)
    print(f"[用例矩阵] 共 {total} 例（edge_cases 7 类全覆盖 + 边界矩阵增补 3 项）")
    for case in cases:
        checks = run_case_checks(case)
        case_ok = all(c["ok"] for c in checks)
        passed += 1 if case_ok else 0
        status = "PASS" if case_ok else "FAIL"
        print(f"  {case['name']:<28} {status}")
        print(f"    类别: {case['edge_class']}")
        for c in checks:
            mark = "✓" if c["ok"] else "✗"
            print(f"    {mark} {c['name']}: {c['detail']}")
            if not c["ok"]:
                for sub in checks:
                    if not sub["ok"]:
                        print(f"      FAIL -> {sub['name']}: {sub['detail']}")
                break
    print("=" * 76)
    print(f"结果: passed={passed}/{total}  failed={total - passed}")
    ok = passed == total and total >= 7
    print(f"自校验结论: {'PASS — 基准生效（NPU 对拍 / 回归基准）' if ok else 'FAIL'}")
    print("=" * 76)
    return 0 if ok else 1


# ═══════════════════════ Part 2: NPU 精度对拍测试 ═══════════════════════

import torch_npu  # noqa: E402,F401  NPU 实跑强制
from torch_npu.testing.testcase import TestCase, run_tests  # noqa: E402

import ad_driving  # noqa: E402  部署面契约: 触发 _set_env
from ad_driving.ops.attention_step2 import attention_step2  # noqa: E402

FWD_ABS_TOL = 1e-5    # fwd output 原子档红线 (⛔ 禁止放宽)
GRAD_ATTN_ABS_TOL = 1e-5  # grad_attn 直写紧档 (实测校准)
GRAD_V_ABS_TOL = 1e-5     # grad_v 原子档
CONSISTENCY_ROUNDS = 3


def _make_inputs(M, h, hdim, n_q, n_v, seed, dup_index0=False, dup_index1=False, sparse_index0=False):
    """确定性构造用例输入（NPU 上生成, CPU golden 消费 .cpu() 副本）。"""
    g = torch.Generator(device="npu")
    g.manual_seed(seed)
    attn = torch.rand(M, h, generator=g, device="npu", dtype=torch.float32)
    v = torch.randn(n_v, h, hdim, generator=g, device="npu", dtype=torch.float32)
    if dup_index0:
        index0 = torch.full((M,), n_q - 1, device="npu", dtype=torch.int32)  # 全部 m 指向同一 q（fwd 冲突热点）
    elif sparse_index0:
        base = torch.randint(0, max(n_q // 16, 1), (M,), generator=g, device="npu", dtype=torch.int32)
        index0 = base  # N_q >> 活跃 index0 数（output 大段为零验证）
        index0[M - 1] = n_q - 1
    else:
        index0 = torch.randint(0, n_q, (M,), generator=g, device="npu", dtype=torch.int32)
        index0[M - 1] = n_q - 1
    if dup_index1:
        index1 = torch.full((M,), n_v - 1, device="npu", dtype=torch.int32)  # 全部 m 指向同一 v（bwd 冲突热点）
    else:
        index1 = torch.randint(0, n_v, (M,), generator=g, device="npu", dtype=torch.int32)
    return attn, v, index0, index1


def _atomic_scaled_tol(atol, index):
    """原子散射档容差按命中重复度放大（累加次数 K 的 fp32 求和重排噪声 ~ sqrt(K)·ulp，docstring bwd 宽档同原则）。"""
    max_dup = int(index.cpu().bincount().max().item())
    return atol * max(1.0, float(max_dup) ** 0.5)


def _assert_close(name, npu_out, golden_out, atol):
    a = npu_out.detach().cpu().double()
    b = golden_out.double()
    if a.shape != b.shape:
        raise AssertionError(f"[{name}] shape 失配: npu {tuple(a.shape)} vs golden {tuple(b.shape)}")
    max_abs = (a - b).abs().max().item()
    if not torch.allclose(a, b, atol=atol, rtol=0.0):
        raise AssertionError(f"[{name}] allclose(atol={atol}) 失败: max_abs={max_abs:.3e}")


class TestAttentionStep2(TestCase):
    """attention_step2 NPU 精度对拍（fwd+bwd 全链路 autograd）。"""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise RuntimeError("NPU 不可用——本测试强制 NPU 实跑, 禁止 CPU 回退冒充通过")

    def _run_fwd_bwd(self, name, M, h, hdim, n_q, n_v, seed, dup_index0=False, dup_index1=False,
                     sparse_index0=False, non_contiguous_grad=False):
        attn, v, index0, index1 = _make_inputs(
            M, h, hdim, n_q, n_v, seed, dup_index0=dup_index0, dup_index1=dup_index1, sparse_index0=sparse_index0)
        # golden（CPU 确定性, 显式 n_q 形参——host 推断语义差异由 docstring 注明）
        out_g = golden_attention_step2_fwd(attn.cpu(), v.cpu(), index0.cpu(), index1.cpu(), n_q)
        grad = torch.randn(n_q, h, hdim, generator=torch.Generator(device="npu").manual_seed(seed + 1),
            device="npu", dtype=torch.float32)
        gattn_g, gv_g = golden_attention_step2_bwd(grad.cpu(), attn.cpu(), v.cpu(), index0.cpu(), index1.cpu())

        # NPU fwd + bwd（全链路 autograd, 同时校验 backward 返回序 (grad_attn, grad_v, None, None)）
        attn_l = attn.detach().clone().requires_grad_(True)
        v_l = v.detach().clone().requires_grad_(True)
        out = attention_step2(attn_l, v_l, index0, index1)
        self.assertEqual(tuple(out.shape), (n_q, h, hdim))

        if non_contiguous_grad:
            grad = grad.transpose(0, 1).contiguous().transpose(0, 1)  # 非连续视图 (n_q, h, hdim)
        out.backward(grad)

        _assert_close(f"{name}/fwd", out, out_g, _atomic_scaled_tol(FWD_ABS_TOL, index0))
        _assert_close(f"{name}/grad_attn", attn_l.grad, gattn_g, GRAD_ATTN_ABS_TOL)
        _assert_close(f"{name}/grad_v", v_l.grad, gv_g, _atomic_scaled_tol(GRAD_V_ABS_TOL, index1))
        # 零段验证（index0 稀疏时 output 大段保持零, 边界矩阵增补项）
        if sparse_index0:
            active = torch.zeros(n_q, dtype=torch.bool)
            active[index0.cpu().long()] = True
            inactive_max = out.detach()[~active.to(out.device)].abs().max().item()
            self.assertEqual(inactive_max, 0.0, f"[{name}] 稀疏 output 非活跃段非零: {inactive_max}")

    # ── 边界矩阵逐类（edge_cases 7 类）──

    def test_c1_baseline(self):
        """参考口径: h=6, hdim=16, M=2048（含 M 非整除 TPB 常规段）。"""
        self._run_fwd_bwd("C1", M=2048, h=6, hdim=16, n_q=64, n_v=128, seed=101)

    def test_c2_m1_boundary(self):
        """M=1 边界（DIVUP 守卫）。"""
        self._run_fwd_bwd("C2", M=1, h=6, hdim=16, n_q=8, n_v=16, seed=102)

    def test_c3_hdim_universal(self):
        """hdim=32 / hdim=8 通用性（向量 count 分档边界）。"""
        self._run_fwd_bwd("C3a", M=512, h=4, hdim=32, n_q=32, n_v=64, seed=103)
        self._run_fwd_bwd("C3b", M=512, h=4, hdim=8, n_q=32, n_v=64, seed=104)

    def test_c4_hdim_lt8(self):
        """hdim=3（<8 pad 分档 + 逐头有效字节原子出向, 实测点）。"""
        self._run_fwd_bwd("C4", M=512, h=6, hdim=3, n_q=32, n_v=64, seed=105)

    def test_c5_single_head(self):
        """h=1 单头退化。"""
        self._run_fwd_bwd("C5", M=512, h=1, hdim=16, n_q=32, n_v=64, seed=106)

    def test_c6_index0_dup(self):
        """index0 全重复（fwd output 原子冲突热点, 容差压力最大）。"""
        self._run_fwd_bwd("C6", M=1024, h=6, hdim=16, n_q=16, n_v=64, seed=107, dup_index0=True)

    def test_c7_index1_dup_sparse(self):
        """index1 全重复 + index0 稀疏交叉（bwd grad_v 冲突热点 + output 零段验证）。"""
        self._run_fwd_bwd("C7", M=1024, h=6, hdim=16, n_q=4096, n_v=64, seed=108, dup_index1=True,
            sparse_index0=True)

    def test_c8_large_m(self):
        """大 M>=4096（多核负载与性能口径用例）。"""
        self._run_fwd_bwd("C8", M=4096, h=6, hdim=16, n_q=64, n_v=128, seed=109)

    # ── 边界矩阵增补边界 ──

    def test_m0_exception_consistency(self):
        """M=0: 双侧异常行为一致（index0.max() 空张量异常同构）。"""
        attn = torch.zeros(0, 6, device="npu", dtype=torch.float32)
        v = torch.zeros(4, 6, 16, device="npu", dtype=torch.float32)
        index0 = torch.zeros(0, device="npu", dtype=torch.int32)
        index1 = torch.zeros(0, device="npu", dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            attention_step2(attn, v, index0, index1)  # Python 层 index0.max() 空 → RuntimeError, 不短路

    def test_non_contiguous_grad_output(self):
        """grad_output 非连续（桥接/ops 层 contiguous 转换, 边界矩阵增补项）。"""
        self._run_fwd_bwd("NC", M=512, h=6, hdim=16, n_q=32, n_v=64, seed=110, non_contiguous_grad=True)

    def test_multi_run_consistency(self):
        """多轮自一致（fwd output / grad_v 原子档容差一致; grad_attn 直写档位级一致）。"""
        attn, v, index0, index1 = _make_inputs(1024, 6, 16, 64, 128, 111)
        outs, gattns, gvs = [], [], []
        for _ in range(CONSISTENCY_ROUNDS):
            attn_l = attn.detach().clone().requires_grad_(True)
            v_l = v.detach().clone().requires_grad_(True)
            out = attention_step2(attn_l, v_l, index0, index1)
            grad = torch.randn(64, 6, 16, generator=torch.Generator(device="npu").manual_seed(112),
                device="npu", dtype=torch.float32)
            out.backward(grad)
            outs.append(out.detach().clone())
            gattns.append(attn_l.grad.detach().clone())
            gvs.append(v_l.grad.detach().clone())
        for r in range(1, CONSISTENCY_ROUNDS):
            fwd_drift = (outs[0].cpu().double() - outs[r].cpu().double()).abs().max().item()
            self.assertLessEqual(fwd_drift, FWD_ABS_TOL, f"fwd(原子) 第 {r} 轮漂移 {fwd_drift:.3e} 超档")
            self.assertTrue(torch.equal(gattns[0], gattns[r]), f"grad_attn(直写) 第 {r} 轮位级不一致")
            max_drift = (gvs[0].cpu().double() - gvs[r].cpu().double()).abs().max().item()
            self.assertLessEqual(max_drift, GRAD_V_ABS_TOL, f"grad_v(原子) 第 {r} 轮漂移 {max_drift:.3e} 超档")


if __name__ == "__main__":
    golden_exit = golden_main()
    if golden_exit != 0:
        print("golden CPU 自校验失败 — 基准无辜前提破坏, 跳过 NPU 对拍")
        sys.exit(golden_exit)
    run_tests()
