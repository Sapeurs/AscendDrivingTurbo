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
"""dot_prod_with_idx_v3 NPU 测试 + golden 基准（精度对拍，单文件合并版）。

合并说明（对齐仓内 test_dot_prod_with_idx.py 单文件约定）：
  原独立 golden 文件（纯 torch CPU golden）已并入本文件，
  golden 自校验入口转为常驻用例 test_golden_self_validation，基准契约由本文件 git 版本管理承载；
  golden 区段本体保持纯 torch CPU（torch_npu 导入仅服务 NPU 测试区段）。
  D 档 v1 交叉基准改从同目录 test_dot_prod_with_idx.py（v1 单文件合并版）加载
  golden_dot_prod_with_idx_fwd / golden_dot_prod_with_idx_bwd（不可达时跳过 D 档）。

NPU 测试语义真源：
  - 前向: output[m, h] = Σ_i q[q_idx,h,i]·tq_scalar_i + k[index_k[m],h,i]·tk_scalar_i
          tq_scalar_i = table_q[r1,h,i,0]+table_q[r2,h,i,1]+table_q[r3,h,i,2]（tk 同构）
  - 反向四梯度: grad_q 直写（空段行为 0）/ grad_k·grad_table_q·grad_table_k 原子累加
  - 确定性分档：fwd 每 m 独立写出 → 紧容差；bwd GM 原子累加序不定 → 宽容差

NPU 用例矩阵（边界矩阵 15 项映射）：
  TC1 hdim=16/32 双分支（#2）          TC2 M=1 / 非整除 chunkB 尾块（#12 单路径无独立分支）
  TC3 h=1 最小配置（#4）               TC4 L=1 + rel_idx 全 0（merged 满行路径 + grad_table 高冲突）
  TC5 index_k 重复（grad_k 跨 m 冲突）  TC6 rel_idx 重复（grad_table 行冲突热点）
  TC7 大 M 多核（#7 密段）             TC8 空段 + 密段混合（#1/#7：offsets 含 start==end）
  TC9 autograd 返回结构（backward 序 = (grad_q, None, None, grad_k, None, grad_table_q, grad_table_k, None)）
  TC10 rel_idx=L-1 边界（#5）
  hdim=8（约束外）不进 NPU 用例：op_host InferShape 拒绝（#3 报错路径，golden 自校验单独覆盖）

---------------------------------------------------------------------------
以下为内嵌 golden 基准说明（原独立 golden 模块 docstring）：

语义真源（零漂移复刻）:
  - fwd kernel:
      grid=(N,h)，线程 n_idx 覆盖 q 段 [index_q_offsets[q], index_q_offsets[q+1])：
        tq_scalar_i = table_q[r1,h,i,0] + table_q[r2,h,i,1] + table_q[r3,h,i,2]
        tk_scalar_i = table_k[r1,h,i,0] + table_k[r2,h,i,1] + table_k[r3,h,i,2]
        sum += q[q_idx,h,i]*tq_scalar_i;  sum += k[k_idx,h,i]*tk_scalar_i
        output[m_idx,h] = sum
      每 m 独立写出（无跨线程累加）→ fwd 确定序，golden 按 c 升序交错复刻（位级同 op 序）。
  - bwd kernel:
        g = grad_out[m,h]
        grad_q[q_idx,h,i]       += tq_scalar_i · g   （shared atomicAdd 块内归约，块尾直写）
        grad_k[k_idx,h,i]       += tk_scalar_i · g   （GM atomicAdd）
        grad_table_q[r_j,h,i,j] += q[q_idx,h,i] · g  （三路 GM atomicAdd）
        grad_table_k[r_j,h,i,j] += k[k_idx,h,i] · g  （三路 GM atomicAdd）
      空段（start==end）线程跳过原子段但仍执行块尾直写 → grad_q 空段行为 0（非未定义）；
      golden bwd 用 m 升序确定性 scatter-add 复刻，空段目标行保持初始 0。
  - Python API: 桥接侧四梯度 .zero_() 初始化；backward 返回序
      (grad_q, None, None, grad_k, None, grad_table_q, grad_table_k, None)
      → q/k/table_q/table_k 有梯度，index_q_offsets/n_max/index_k/rel_idx 无梯度。
  - 参考测试语义: q/k (N,h,hdim)、table (L,h,hdim,3)、rel_idx (M,3)∈[0,L)、
      index_q sorted → bincount → cumsum → prepend 0 → index_q_offsets (N+1,)；
      v3 数值 ≡ v1 算子 q 侧 + k 侧之和（本文件加载 v1 golden 作独立交叉基准）。

table 索引展开对照（CUDA 展平偏移 ≡ 四维索引）:
  CUDA: table[r*C*3 + h*d*3 + c*3 + j]（C = h*d）≡ torch: table[r, h, c, j]（逐项恒等）
  三路映射: rel_idx[m,0]→j=0、rel_idx[m,1]→j=1、rel_idx[m,2]→j=2（r_idx1/2/3 偏移 +0/+1/+2）。

展开语义（golden 逐项实现，求和顺序固定）:
  output[m,h] = acc 自 c=0..hdim-1 升序: acc += q[q_idx,h,c]·tq_scalar_c; acc += k[k_idx,h,c]·tk_scalar_c
  tq_scalar_c = (table_q[r1,h,c,0] + table_q[r2,h,c,1]) + table_q[r3,h,c,2]（左结合，同 CUDA 序）

确定性声明:
  golden 为确定性 CPU 实现：fwd 每 m 独立求和（c 升序交错）；bwd 用确定性 scatter-add
  顺序实现（index_add_ CPU 顺序散射，且与逐 m 标量镜像位级对照实证）。同输入跨进程逐位
  复现（自校验输出 md5，两次实跑一致）。NPU/CUDA 侧 bwd 为原子并发累加（grad_q 在 CUDA
  侧亦为 shared atomicAdd 块内并发归约）、顺序不确定 → 对拍必须容差分档：fwd 紧容差
  （累加深度 ~2·hdim，仅存 CUDA FMA 收缩风险）/ bwd 宽容差（原子序不确定，累加深度
  O(段长)/O(M)）。

hdim 约束:
  hdim ∈ {16, 32}（kernel launcher 抛 `default: throw "d != 16 and d != 32"`）；
  golden 对 hdim∉{16,32} 抛 RuntimeError（报错路径形态 = 抛异常断言，非数值输出）。

edge_cases 用例矩阵（7 类边界全覆盖，类号 ↔ 用例）:
  类1 空 m 段      : c1_empty_segments（空段在头/中/尾；grad_q 空段行位级 0 断言）
  类2 hdim 16/32   : c2_hdim16_32（两分支各一子 shape）
  类3 hdim=8 报错  : c3_hdim8_raises（fwd/bwd 双入口抛 RuntimeError 断言）
  类4 h=1 最小配置 : c4_h1_minimal
  类5 rel_idx 边界 : c5_rel_idx_boundary（rel_idx 取 0 与 L-1 双端）
  类6 n_max 不齐   : c6_nmax_mismatch（段长不齐、声明 n_max 远大于实际；golden 无 n_max 形参，
                     本用例验证 golden 输出与 n_max 无关、仅由 offsets 段语义决定）
  类7 大M小N/大N小M: c7_one_query_many_m（单 query 多 m 段）+ c1 子 shape b（多 query 空段混合）

运行（golden 自校验单跑，无 NPU 设备亦可；NPU 全量按 torch_npu.testing 惯例直跑本文件）:
  python3 test_dot_prod_with_idx_v3.py TestDotProdWithIdxV3.test_golden_self_validation
"""
import hashlib
import importlib.util
import os

import numpy as np
import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
import ad_driving.ops  # noqa: F401  (dot_prod_with_idx_v3 导出于 ops 层)

# ---------------------------------------------------------------------------
# 独立交叉基准：v1 同族 golden（由同目录 test_dot_prod_with_idx.py 单文件合并版承载；
# v3 ≡ v1(q侧)+v1(k侧)，故 v1 golden 可作为 v3 语义的第三方对照。
# v1 模块不可达时（如最小 CPU 环境）跳过 D 档交叉，A/B/C 档不依赖 v1）
# ---------------------------------------------------------------------------
_V1_GOLDEN_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "test_dot_prod_with_idx.py"
)
try:
    _v1_spec = importlib.util.spec_from_file_location("golden_dot_prod_with_idx_v1", _V1_GOLDEN_PATH)
    v1 = importlib.util.module_from_spec(_v1_spec)
    _v1_spec.loader.exec_module(v1)
except (OSError, ImportError):
    v1 = None

# 容差分档：fwd 紧 / bwd 宽（bwd 原子累加顺序不确定）
TOL_FWD = 1e-5
TOL_BWD = 1e-4


# ======================== Golden 参考实现（原独立文件并入） ========================

HDIM_SUPPORTED = (16, 32)

# 自校验容差分档（golden 侧自身校验，远紧于 NPU 对拍容差档）:
#   A 档 位级: golden 主实现 vs numpy 标量镜像（同 op 序）→ max diff 必须 == 0.0
#   B 档 1e-9: bwd 闭式 vs float64 autograd 解析梯度（公式正确性）
#   C 档 1e-6: bwd 闭式 vs float64 中心差分数值梯度（小 eps 兜底）
#   D 档 1e-4: v3 vs v1 交叉（不同求和组合顺序 → 非位级容差比对）
TOL_BIT = 0.0
TOL_AUTOGRAD_REL = 1e-9
TOL_NUMGRAD_REL = 1e-6
TOL_V1CROSS_REL = 1e-4


# ---------------------------------------------------------------------------
# 输入校验与索引构造（golden-only 加固守卫；CUDA 侧越界为 UB，golden 显式报错）
# ---------------------------------------------------------------------------
def _q_index_per_m(index_q_offsets):
    """由 offsets (N+1,) 展开每 m 的 q_idx（long (M,)），段语义 = [offsets[q], offsets[q+1])。"""
    off = index_q_offsets.to(torch.long)
    seg = off[1:] - off[:-1]
    return torch.repeat_interleave(torch.arange(off.shape[0] - 1, dtype=torch.long), seg)


def _check_inputs(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, grad_out=None):
    """共享守卫：shape/dtype/值域/hdim∈{16,32}；返回 (N, h, hdim, M, L, idx_q)。"""
    if q.dim() != 3 or k.shape != q.shape:
        raise ValueError(f"q/k must be (N,h,hdim) with same shape, got {tuple(q.shape)}/{tuple(k.shape)}")
    if not (q.is_floating_point() and k.is_floating_point()
            and table_q.is_floating_point() and table_k.is_floating_point()):
        raise ValueError("q/k/table_q/table_k must be floating point tensors")
    N, h, hdim = q.shape
    if hdim not in HDIM_SUPPORTED:
        raise RuntimeError(f"hdim={hdim}: d != 16 and d != 32 (CUDA launcher throws, cu:L252-254)")
    L = table_q.shape[0]
    if table_q.dim() != 4 or tuple(table_k.shape) != (L, h, hdim, 3):
        raise ValueError(f"table_q/table_k must be (L,h,hdim,3), got {tuple(table_q.shape)}/{tuple(table_k.shape)}")
    if index_q_offsets.dim() != 1 or index_q_offsets.shape[0] != N + 1:
        raise ValueError(f"index_q_offsets must be ({N + 1},), got {tuple(index_q_offsets.shape)}")
    if index_k.dim() != 1 or tuple(rel_idx.shape) != (index_k.shape[0], 3):
        raise ValueError(f"index_k (M,) / rel_idx (M,3) mismatch: {tuple(index_k.shape)}/{tuple(rel_idx.shape)}")
    M = index_k.shape[0]
    off = index_q_offsets.to(torch.long)
    if int(off[0]) != 0 or int(off[-1]) != M:
        raise ValueError(f"offsets[0]==0 and offsets[-1]==M required, got {int(off[0])}/{int(off[-1])}, M={M}")
    if M > 0 and int((off[1:] - off[:-1]).min()) < 0:
        raise ValueError("index_q_offsets must be non-decreasing")
    if M > 0:
        ik = index_k.to(torch.long)
        if int(ik.min()) < 0 or int(ik.max()) >= N:
            raise ValueError(f"index_k values must be in [0,{N})")
        ri = rel_idx.to(torch.long)
        if int(ri.min()) < 0 or int(ri.max()) >= L:
            raise ValueError(f"rel_idx values must be in [0,{L})")
    if grad_out is not None:
        if grad_out.shape != torch.Size([M, h]) or not grad_out.is_floating_point():
            raise ValueError(f"grad_out must be floating ({M},{h}), got {tuple(grad_out.shape)}")
    idx_q = _q_index_per_m(index_q_offsets)
    return N, h, hdim, M, L, idx_q


def _table_scalar(table, rel_idx):
    """三路标量 (t[r1,h,c,0]+t[r2,h,c,1])+t[r3,h,c,2]（左结合，同 CUDA 求和序）→ (M,h,hdim)。"""
    tg = table[rel_idx.to(torch.long)]              # (M,3,h,hdim,3)
    return (tg[:, 0, :, :, 0] + tg[:, 1, :, :, 1]) + tg[:, 2, :, :, 2]


# ---------------------------------------------------------------------------
# golden 主实现（基准本体；签名与 v3 参考契约一致但省略 n_max）
# ---------------------------------------------------------------------------
def golden_dot_prod_with_idx_v3_fwd(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
    """dot_prod_with_idx_v3 前向 golden（纯 torch CPU，确定性，c 升序交错求和）。

    input:  q (N,h,hdim), index_q_offsets (N+1,), k (N,h,hdim), index_k (M,),
            table_q/table_k (L,h,hdim,3), rel_idx (M,3)
    output: output (M,h)
    注: 无 n_max 形参（纯 CPU 参考无线程数语义，见模块 docstring ⚠️）。
    对应 CUDA kernel 的 v3 前向语义。
    """
    for t in (q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
        if not t.is_contiguous():
            raise ValueError("all inputs must be contiguous (v3 contiguity contract)")
    N, h, hdim, M, L, idx_q = _check_inputs(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx)
    idx_k = index_k.to(torch.long)

    qg = q[idx_q]                                   # (M,h,hdim) = q[q_idx]
    kg = k[idx_k]                                   # (M,h,hdim) = k[index_k[m]]
    tqs = _table_scalar(table_q, rel_idx)           # (M,h,hdim)
    tks = _table_scalar(table_k, rel_idx)

    # 复刻 CUDA kernel 交错序: acc=0; for c: acc += q·tq_scalar; acc += k·tk_scalar
    acc = torch.zeros(M, h, dtype=q.dtype)
    for c in range(hdim):
        acc = acc + qg[:, :, c] * tqs[:, :, c]
        acc = acc + kg[:, :, c] * tks[:, :, c]
    return acc


def golden_dot_prod_with_idx_v3_bwd(grad_out, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
    """dot_prod_with_idx_v3 反向 golden（纯 torch CPU，确定性 scatter-add 顺序实现，四梯度）。

    input:  grad_out (M,h) + 同 fwd 七参
    output: (grad_q, grad_k, grad_table_q, grad_table_k)
            grad_q/grad_k: (N,h,hdim)；grad_table_q/grad_table_k: (L,h,hdim,3)
    语义（CUDA kernel 展开式，四梯度无遗漏）:
      grad_q[q_idx,h,c]       = Σ_{m∈seg(q)} tq_scalar_c(m)·grad_out[m,h]   （shared 块内归约→块尾直写）
      grad_k[k_idx,h,c]       = Σ_{m: index_k[m]=k_idx} tk_scalar_c(m)·g    （GM atomicAdd）
      grad_table_q[r_j,h,c,j] = Σ_{m: rel_idx[m,j]=r_j} q[q_idx,h,c]·g      （三路 GM atomicAdd）
      grad_table_k[r_j,h,c,j] = Σ_{m: rel_idx[m,j]=r_j} k[k_idx,h,c]·g      （三路 GM atomicAdd）
    确定性: index_add_ CPU 顺序散射（m 升序），重复 index/rel_idx 按序累加；
    NPU/CUDA 为原子并发序 → 对拍宽容差。
    index_q_offsets/index_k/rel_idx 无梯度（backward 返回序）。
    """
    for t in (grad_out, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
        if not t.is_contiguous():
            raise ValueError("all inputs must be contiguous (v3 contiguity contract)")
    N, h, hdim, M, L, idx_q = _check_inputs(
        q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, grad_out=grad_out)
    idx_k = index_k.to(torch.long)
    ridx = rel_idx.to(torch.long)
    go = grad_out

    qg = q[idx_q]                                   # (M,h,hdim)
    kg = k[idx_k]
    tqs = _table_scalar(table_q, rel_idx)
    tks = _table_scalar(table_k, rel_idx)

    # grad_q / grad_k: 每 (m,h,c) 贡献 = scalar·g，按 m 升序确定性散射（桥接 zero_ 契约）
    grad_q = torch.zeros(N, h * hdim, dtype=q.dtype)
    grad_q.index_add_(0, idx_q, (tqs * go[:, :, None]).reshape(M, h * hdim))
    grad_q = grad_q.view(N, h, hdim)
    grad_k = torch.zeros(N, h * hdim, dtype=q.dtype)
    grad_k.index_add_(0, idx_k, (tks * go[:, :, None]).reshape(M, h * hdim))
    grad_k = grad_k.view(N, h, hdim)

    # grad_table_{q,k}: j 槽散射（contrib 仅 j 通道非零 → (L, h*hdim*3) 平铺 index_add_，
    # cu 展平偏移 r*C*3+h*d*3+c*3+j ≡ 平铺行 r 的列 h*hdim*3+c*3+j）
    qt = go[:, :, None] * qg                        # (M,h,hdim)
    kt = go[:, :, None] * kg
    grad_table_q = torch.zeros(L, h * hdim * 3, dtype=q.dtype)
    grad_table_k = torch.zeros(L, h * hdim * 3, dtype=q.dtype)
    for j in range(3):
        cq = torch.zeros(M, h, hdim, 3, dtype=q.dtype)
        cq[:, :, :, j] = qt
        grad_table_q.index_add_(0, ridx[:, j], cq.reshape(M, h * hdim * 3))
        ck = torch.zeros(M, h, hdim, 3, dtype=q.dtype)
        ck[:, :, :, j] = kt
        grad_table_k.index_add_(0, ridx[:, j], ck.reshape(M, h * hdim * 3))
    grad_table_q = grad_table_q.view(L, h, hdim, 3)
    grad_table_k = grad_table_k.view(L, h, hdim, 3)
    return grad_q, grad_k, grad_table_q, grad_table_k


# ---------------------------------------------------------------------------
# 参考镜像（自校验用，numpy float32 同 op 序独立形态，期望位级一致）
# ---------------------------------------------------------------------------
def _table_scalar_f32(t, r1, r2, r3, hh, c):
    return np.float32(np.float32(
        np.float32(t[r1, hh, c, 0]) + np.float32(t[r2, hh, c, 1])) + np.float32(t[r3, hh, c, 2]))


def _fwd_scalar_mirror(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
    """fwd 标量镜像：逐 (m,h) 复刻 CUDA kernel op 序（numpy float32）。"""
    assert q.dtype == torch.float32
    qn, kn = q.numpy(), k.numpy()
    tqn, tkn = table_q.numpy(), table_k.numpy()
    off = index_q_offsets.to(torch.long).numpy()
    N, h, hdim = qn.shape
    M = index_k.shape[0]
    out = np.zeros((M, h), dtype=np.float32)
    m = 0
    for qi in range(N):
        for _ in range(int(off[qi + 1] - off[qi])):   # 段内 m 升序；空段自然跳过
            ki = int(index_k[m])
            r1, r2, r3 = int(rel_idx[m, 0]), int(rel_idx[m, 1]), int(rel_idx[m, 2])
            for hh in range(h):
                acc = np.float32(0.0)
                for c in range(hdim):
                    tq_s = _table_scalar_f32(tqn, r1, r2, r3, hh, c)
                    tk_s = _table_scalar_f32(tkn, r1, r2, r3, hh, c)
                    acc = np.float32(acc + np.float32(np.float32(qn[qi, hh, c]) * tq_s))
                    acc = np.float32(acc + np.float32(np.float32(kn[ki, hh, c]) * tk_s))
                out[m, hh] = acc
            m += 1
    assert m == M
    return torch.from_numpy(out.copy())


def _bwd_scalar_mirror(grad_out, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
    """bwd 标量镜像：m 升序逐 (m,h,c) 复刻 CUDA kernel op 序（numpy float32，确定性散射）。"""
    assert q.dtype == torch.float32
    qn, kn = q.numpy(), k.numpy()
    tqn, tkn = table_q.numpy(), table_k.numpy()
    gon = grad_out.numpy()
    off = index_q_offsets.to(torch.long).numpy()
    N, h, hdim = qn.shape
    M = index_k.shape[0]
    L = tqn.shape[0]
    gq = np.zeros((N, h, hdim), dtype=np.float32)
    gk = np.zeros((N, h, hdim), dtype=np.float32)
    gtq = np.zeros((L, h, hdim, 3), dtype=np.float32)
    gtk = np.zeros((L, h, hdim, 3), dtype=np.float32)
    m = 0
    for qi in range(N):
        for _ in range(int(off[qi + 1] - off[qi])):   # m 升序 = golden index_add_ 散射序
            ki = int(index_k[m])
            r1, r2, r3 = int(rel_idx[m, 0]), int(rel_idx[m, 1]), int(rel_idx[m, 2])
            for hh in range(h):
                g = np.float32(gon[m, hh])
                for c in range(hdim):
                    tq_s = _table_scalar_f32(tqn, r1, r2, r3, hh, c)
                    tk_s = _table_scalar_f32(tkn, r1, r2, r3, hh, c)
                    gq[qi, hh, c] = np.float32(gq[qi, hh, c] + np.float32(tq_s * g))
                    gk[ki, hh, c] = np.float32(gk[ki, hh, c] + np.float32(tk_s * g))
                    qg = np.float32(qn[qi, hh, c])
                    kg = np.float32(kn[ki, hh, c])
                    gtq[r1, hh, c, 0] = np.float32(gtq[r1, hh, c, 0] + np.float32(qg * g))
                    gtq[r2, hh, c, 1] = np.float32(gtq[r2, hh, c, 1] + np.float32(qg * g))
                    gtq[r3, hh, c, 2] = np.float32(gtq[r3, hh, c, 2] + np.float32(qg * g))
                    gtk[r1, hh, c, 0] = np.float32(gtk[r1, hh, c, 0] + np.float32(kg * g))
                    gtk[r2, hh, c, 1] = np.float32(gtk[r2, hh, c, 1] + np.float32(kg * g))
                    gtk[r3, hh, c, 2] = np.float32(gtk[r3, hh, c, 2] + np.float32(kg * g))
            m += 1
    assert m == M
    return (torch.from_numpy(gq.copy()), torch.from_numpy(gk.copy()),
            torch.from_numpy(gtq.copy()), torch.from_numpy(gtk.copy()))


# ---------------------------------------------------------------------------
# 公式正确性兜底（float64 autograd 解析对照 + 小 eps 中心差分数值梯度）
# ---------------------------------------------------------------------------
def _autograd_check(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, seed=0):
    """float64 上游：golden_bwd 闭式梯度 vs autograd(golden_fwd) 解析梯度，rel ≤ 1e-9。"""
    q64 = q.detach().clone().double().requires_grad_(True)
    k64 = k.detach().clone().double().requires_grad_(True)
    tq64 = table_q.detach().clone().double().requires_grad_(True)
    tk64 = table_k.detach().clone().double().requires_grad_(True)
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(index_k.shape[0], q.shape[1], dtype=torch.float64, generator=gen)
    out = golden_dot_prod_with_idx_v3_fwd(q64, index_q_offsets, k64, index_k, tq64, tk64, rel_idx)
    (out * w).sum().backward()
    analytic = (q64.grad, k64.grad, tq64.grad, tk64.grad)
    closed = golden_dot_prod_with_idx_v3_bwd(
        w, q64.detach(), index_q_offsets, k64.detach(), index_k, tq64.detach(), tk64.detach(), rel_idx)
    worst = 0.0
    for a, b in zip(analytic, closed):
        scale = b.abs().max().item() + 1e-12
        worst = max(worst, (a - b).abs().max().item() / scale)
    return worst


def _numeric_grad_check(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, seed=0,
                        n_coords=3, eps=1e-6):
    """float64 中心差分（小 eps 数值梯度）抽查四梯度各 n_coords 个坐标，rel ≤ 1e-6。"""
    base = [t.detach().clone().double() for t in (q, k, table_q, table_k)]
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(index_k.shape[0], q.shape[1], dtype=torch.float64, generator=gen)

    def loss_of():
        out = golden_dot_prod_with_idx_v3_fwd(
            base[0], index_q_offsets, base[1], index_k, base[2], base[3], rel_idx)
        return (out * w).sum().item()

    analytic = golden_dot_prod_with_idx_v3_bwd(
        w, base[0], index_q_offsets, base[1], index_k, base[2], base[3], rel_idx)
    worst = 0.0
    for gi in range(4):
        flat = base[gi].reshape(-1)
        ref = analytic[gi].reshape(-1)
        coords = torch.randperm(flat.shape[0], generator=gen)[:n_coords]
        for ci in coords.tolist():
            orig = flat[ci].item()
            flat[ci] = orig + eps
            lp = loss_of()
            flat[ci] = orig - eps
            lm = loss_of()
            flat[ci] = orig
            num = (lp - lm) / (2 * eps)
            ana = ref[ci].item()
            worst = max(worst, abs(num - ana) / max(abs(ana), 1e-8))
    return worst


# ---------------------------------------------------------------------------
# v1 独立交叉基准（v3 ≡ v1(q侧) + v1(k侧)；v1 None 时调用方跳过）
# ---------------------------------------------------------------------------
def _rel(a, b):
    return ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()


def _v1_cross_check(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx):
    idx_q = _q_index_per_m(index_q_offsets)
    out = v1.golden_dot_prod_with_idx_fwd(q, idx_q, table_q, rel_idx) \
        + v1.golden_dot_prod_with_idx_fwd(k, index_k.to(torch.long), table_k, rel_idx)
    worst = _rel(out, golden_dot_prod_with_idx_v3_fwd(q, index_q_offsets, k, index_k, table_q, table_k, rel_idx))
    go = torch.randn(index_k.shape[0], q.shape[1], dtype=q.dtype, generator=torch.Generator().manual_seed(7))
    gq1, gtq1 = v1.golden_dot_prod_with_idx_bwd(go, q, idx_q, table_q, rel_idx)
    gk1, gtk1 = v1.golden_dot_prod_with_idx_bwd(go, k, index_k.to(torch.long), table_k, rel_idx)
    gq2, gk2, gtq2, gtk2 = golden_dot_prod_with_idx_v3_bwd(
        go, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx)
    for a, b in ((gq1, gq2), (gk1, gk2), (gtq1, gtq2), (gtk1, gtk2)):
        worst = max(worst, _rel(a, b))
    return worst


# ---------------------------------------------------------------------------
# 用例矩阵（7 类边界 ↔ 7 用例；期望值一律由参考实现计算，无手写常量）
# ---------------------------------------------------------------------------
class GoldenCase:
    def __init__(self, name, edge_class, builders, expects=(), note=""):
        self.name = name
        self.edge_class = edge_class          # 边界类号（1..7）
        self.builders = builders              # 子 shape 构造器列表（各返回输入 dict）
        self.expects = expects                # 附加断言回调(inputs, out, grads)
        self.note = note


def _make_offsets(seg):
    c = torch.tensor(seg, dtype=torch.int64).cumsum(0)
    return torch.cat([torch.zeros(1, dtype=torch.int64), c]).to(torch.int32)


def _rand_tensors(seed, N, h, hdim, L, M):
    gen = torch.Generator().manual_seed(seed)
    q = torch.rand(N, h, hdim, generator=gen)
    k = torch.rand(N, h, hdim, generator=gen)
    tq = torch.rand(L, h, hdim, 3, generator=gen)
    tk = torch.rand(L, h, hdim, 3, generator=gen)
    ik = torch.randint(0, N, (M,), generator=gen, dtype=torch.int32)
    ri = torch.randint(0, L, (M, 3), generator=gen, dtype=torch.int32)
    return q, k, tq, tk, ik, ri


def _assert_empty_rows_zero(inputs, out, grads):
    """空段 grad_q 行位级 0（块尾直写语义；边界类1）。"""
    seg = inputs["offsets"].to(torch.long)
    empty = [qi for qi in range(seg.shape[0] - 1) if int(seg[qi + 1] - seg[qi]) == 0]
    assert empty, "case must contain empty segments"
    for qi in empty:
        assert grads[0][qi].abs().max().item() == 0.0, f"grad_q empty row {qi} must be bit-zero"


def generate_case_matrix():
    cases = []

    # 类1 空 m 段（空段在头/中/尾）+ 类7 大N小M 子 shape（多 query 空段混合）
    def b1a():
        q, k, tq, tk, ik, ri = _rand_tensors(11, 5, 2, 16, 8, 3)
        return dict(q=q, offsets=_make_offsets([0, 2, 0, 1, 0]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    def b1b():
        q, k, tq, tk, ik, ri = _rand_tensors(12, 10, 2, 16, 6, 6)
        return dict(q=q, offsets=_make_offsets([1, 0, 1, 1, 0, 1, 0, 1, 1, 0]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c1_empty_segments", 1, [b1a, b1b],
                            expects=[_assert_empty_rows_zero],
                            note="空段头/中/尾(grad_q 行位级 0) + 大N小M 多 query 空段混合"))

    # 类2 hdim 16 / 32 两分支（各一子 shape）
    def b2a():
        q, k, tq, tk, ik, ri = _rand_tensors(21, 3, 2, 16, 8, 7)
        return dict(q=q, offsets=_make_offsets([2, 0, 5]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    def b2b():
        q, k, tq, tk, ik, ri = _rand_tensors(22, 3, 2, 32, 8, 7)
        return dict(q=q, offsets=_make_offsets([4, 3, 0]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c2_hdim16_32", 2, [b2a, b2b], note="hdim=16 与 hdim=32 两模板分支"))

    # 类3 hdim=8 约束外 → 报错路径（fwd/bwd 双入口抛 RuntimeError，非数值输出）
    def b3():
        q, k, tq, tk, ik, ri = _rand_tensors(31, 3, 2, 8, 8, 5)
        return dict(q=q, offsets=_make_offsets([2, 1, 2]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c3_hdim8_raises", 3, [b3], note="hdim=8 → RuntimeError(fwd/bwd 双入口)"))

    # 类4 h=1 最小配置
    def b4():
        q, k, tq, tk, ik, ri = _rand_tensors(41, 2, 1, 16, 4, 3)
        return dict(q=q, offsets=_make_offsets([2, 1]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c4_h1_minimal", 4, [b4], note="h=1 最小头数"))

    # 类5 rel_idx 边界值（0 与 L-1 双端；含 (L-1,L-1,L-1) 全边界行）
    def b5():
        q, k, tq, tk, ik, ri = _rand_tensors(51, 3, 2, 16, 5, 8)
        ri[:, :] = 4                                   # L-1 全边界
        ri[0, :] = torch.tensor([0, 4, 0])
        ri[3, :] = torch.tensor([4, 0, 4])
        return dict(q=q, offsets=_make_offsets([3, 2, 3]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c5_rel_idx_boundary", 5, [b5], note="rel_idx ∈ {0, L-1} 双端边界"))

    # 类6 n_max 与实际段长不齐：段长不齐（max=7），声明 n_max=64 远大于实际；
    # golden 无 n_max 形参 → 本用例验证输出仅由 offsets 段语义决定（与 n_max 无关）
    def b6():
        q, k, tq, tk, ik, ri = _rand_tensors(61, 5, 2, 16, 8, 13)
        return dict(q=q, offsets=_make_offsets([3, 1, 7, 0, 2]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri,
                    n_max_declared=64)

    cases.append(GoldenCase("c6_nmax_mismatch", 6, [b6],
                            note="段长不齐(max=7) vs 声明 n_max=64；golden 输出与 n_max 无关"))

    # 类7 大M小N：单 query 多 m 段（N=2, M=96, 单段 93）
    def b7():
        q, k, tq, tk, ik, ri = _rand_tensors(71, 2, 2, 16, 8, 96)
        return dict(q=q, offsets=_make_offsets([3, 93]), k=k, index_k=ik, tq=tq, tk=tk, rel_idx=ri)

    cases.append(GoldenCase("c7_one_query_many_m", 7, [b7], note="大M小N 单 query 多 m 段(段长 93)"))
    return cases


def _make_case_inputs(inputs):
    """按 golden 签名展开输入 dict → (args_list, kwargs_dict)（golden 无 kwargs）。"""
    return [inputs["q"], inputs["offsets"], inputs["k"], inputs["index_k"],
            inputs["tq"], inputs["tk"], inputs["rel_idx"]], {}


def check_case(case, verbose=True):
    ok, notes = True, []
    for bi, builder in enumerate(case.builders):
        inputs = builder()
        tag = case.name if len(case.builders) == 1 else f"{case.name}{'ab'[bi]}"
        q, offsets, k, ik, tq, tk, ri = (inputs["q"], inputs["offsets"], inputs["k"],
                                         inputs["index_k"], inputs["tq"], inputs["tk"], inputs["rel_idx"])
        M = ik.shape[0]

        if case.edge_class == 3:
            # 报错路径：抛异常断言（非数值输出），fwd/bwd 双入口
            try:
                golden_dot_prod_with_idx_v3_fwd(q, offsets, k, ik, tq, tk, ri)
                ok = False
                notes.append(f"{tag}: fwd did NOT raise")
            except RuntimeError:
                notes.append(f"{tag}: fwd raised RuntimeError(hdim=8)")
            try:
                go = torch.randn(M, q.shape[1])
                golden_dot_prod_with_idx_v3_bwd(go, q, offsets, k, ik, tq, tk, ri)
                ok = False
                notes.append(f"{tag}: bwd did NOT raise")
            except RuntimeError:
                notes.append(f"{tag}: bwd raised RuntimeError(hdim=8)")
            continue

        go = torch.randn(M, q.shape[1], dtype=q.dtype, generator=torch.Generator().manual_seed(3))
        out = golden_dot_prod_with_idx_v3_fwd(q, offsets, k, ik, tq, tk, ri)
        grads = golden_dot_prod_with_idx_v3_bwd(go, q, offsets, k, ik, tq, tk, ri)

        # A 档 位级: 主实现 vs numpy 标量镜像（同 op 序，同一 go）
        out_m = _fwd_scalar_mirror(q, offsets, k, ik, tq, tk, ri)
        grads_m = _bwd_scalar_mirror(go, q, offsets, k, ik, tq, tk, ri)
        ok &= out.shape == torch.Size([M, q.shape[1]])
        d1 = (out - out_m).abs().max().item()
        ok &= d1 == TOL_BIT
        notes.append(f"{tag}: fwd_bit={d1}")
        for gi in range(4):
            dg = (grads[gi] - grads_m[gi]).abs().max().item()
            ok &= dg == TOL_BIT
            notes.append(f"g{gi}_bit={dg}")

        # D 档 v1 交叉（不同求和组合序 → 容差比对；v1 golden 不可达时跳过）
        if v1 is not None:
            r = _v1_cross_check(q, offsets, k, ik, tq, tk, ri)
            ok &= r <= TOL_V1CROSS_REL
            notes.append(f"v1_rel={r:.2e}")

        # B/C 档 公式正确性（float64 autograd + 中心差分）
        ra = _autograd_check(q, offsets, k, ik, tq, tk, ri)
        ok &= ra <= TOL_AUTOGRAD_REL
        notes.append(f"ag_rel={ra:.2e}")
        rn = _numeric_grad_check(q, offsets, k, ik, tq, tk, ri)
        ok &= rn <= TOL_NUMGRAD_REL
        notes.append(f"ng_rel={rn:.2e}")

        for e in case.expects:
            e(inputs, out, grads)
        notes.append(f"{tag}: expects_ok")

        # 跨进程确定性证据：output+四梯度 float32 字节 md5
        blob = b"".join(t.contiguous().numpy().tobytes() for t in (out, *grads))
        notes.append(f"{tag}: md5={hashlib.md5(blob).hexdigest()}")

    if verbose and case.note:
        notes.append(f"[{case.note}]")
    return ok, notes


def run_self_check():
    cases = generate_case_matrix()
    covered, passed = set(), 0
    for case in cases:
        ok, _ = check_case(case)
        passed += int(ok)
        covered.add(case.edge_class)
        print(f"CASE {case.name} (edge_class {case.edge_class}): {'PASS' if ok else 'FAIL'}")
    total = len(cases)
    missing = sorted(set(range(1, 8)) - covered)
    print(f"EDGE CLASS COVERAGE: {len(covered)}/7" + (f" missing={missing}" if missing else ""))
    print(f"PASSED {passed}/{total}, ERRORS {total - passed}")
    all_ok = passed == total and not missing
    print(f"SELF-CHECK RESULT: {'PASS' if all_ok else 'FAIL'}")
    return passed, total, all_ok


# ======================== NPU 测试 ========================


def make_offsets(seg_lens):
    """由段长序列构造 index_q_offsets (N+1,)（N = len(seg_lens)，第 q 段 = [offsets[q], offsets[q+1])）。"""
    offsets = [0]
    for s in seg_lens:
        offsets.append(offsets[-1] + s)
    assert offsets[-1] == sum(seg_lens)
    return torch.tensor(offsets, dtype=torch.int32).contiguous()


def make_inputs(n, m, h, hdim, l, seg_lens=None, seed=2026):
    """构造合法输入组：index_q 段由 offsets 定义，index_k/rel_idx 随机（值域合法）。"""
    gen = torch.Generator().manual_seed(seed)
    if seg_lens is None:
        seg_lens = [m // n] * n
        seg_lens[-1] += m - sum(seg_lens)
    offsets = make_offsets(seg_lens)
    q = torch.randn(n, h, hdim, generator=gen).contiguous()
    k = torch.randn(n, h, hdim, generator=gen).contiguous()
    index_k = torch.randint(0, n, (m,), generator=gen).to(torch.int32).contiguous()
    table_q = torch.randn(l, h, hdim, 3, generator=gen).contiguous()
    table_k = torch.randn(l, h, hdim, 3, generator=gen).contiguous()
    rel_idx = torch.randint(0, l, (m, 3), generator=gen).to(torch.int32).contiguous()
    n_max = max(seg_lens) if seg_lens else 0
    return q, offsets, n_max, k, index_k, table_q, table_k, rel_idx


class TestDotProdWithIdxV3(TestCase):
    seed = 2026

    def setUp(self):
        torch.manual_seed(self.seed)

    def check_common(self, q, offsets, n_max, k, index_k, table_q, table_k, rel_idx, grad_out=None):
        m = index_k.shape[0]
        # A1 fwd：dtype/shape + golden 紧容差
        out = ad_driving.ops.dot_prod_with_idx_v3(q.npu(), offsets.npu(), n_max, k.npu(), index_k.npu(),
            table_q.npu(), table_k.npu(), rel_idx.npu())
        self.assertEqual(out.shape, (m, q.shape[1]))
        self.assertEqual(out.dtype, torch.float32)
        out_cpu = out.detach().cpu()
        golden_out = golden_dot_prod_with_idx_v3_fwd(q, offsets, k, index_k, table_q, table_k, rel_idx)
        self.assertTrue(torch.allclose(out_cpu, golden_out, atol=TOL_FWD, rtol=TOL_FWD),
                        f"fwd mismatch: max_diff={(out_cpu - golden_out).abs().max().item()}")
        # A2 bwd：NPU autograd 反传（自定义 grad_out 注入）+ golden 四梯度宽容差
        q_npu = q.npu().requires_grad_(True)
        k_npu = k.npu().requires_grad_(True)
        tq_npu = table_q.npu().requires_grad_(True)
        tk_npu = table_k.npu().requires_grad_(True)
        out2 = ad_driving.ops.dot_prod_with_idx_v3(q_npu, offsets.npu(), n_max, k_npu, index_k.npu(),
            tq_npu, tk_npu, rel_idx.npu())
        go = (torch.ones_like(out2) if grad_out is None else grad_out.npu())
        out2.backward(go)
        go_cpu = go.detach().cpu()
        golden_gq, golden_gk, golden_gtq, golden_gtk = golden_dot_prod_with_idx_v3_bwd(
            go_cpu, q, offsets, k, index_k, table_q, table_k, rel_idx)
        for name, got, want in (("grad_q", q_npu.grad, golden_gq), ("grad_k", k_npu.grad, golden_gk),
                                ("grad_table_q", tq_npu.grad, golden_gtq), ("grad_table_k", tk_npu.grad, golden_gtk)):
            got = got.detach().cpu()
            self.assertTrue(torch.allclose(got, want, atol=TOL_BWD, rtol=TOL_BWD),
                            f"{name} mismatch: max_diff={(got - want).abs().max().item()}")

    def test_golden_self_validation(self):
        # golden 区段自校验（原独立 golden 文件入口）:
        # A 位级镜像 / B autograd 解析 / C 中心差分 / D v1 交叉（v1 不可达时跳过）
        # 期望值推导不依赖被测 NPU kernel，失败由 unittest 记为 error
        _, total, ok = run_self_check()
        self.assertTrue(ok, f"golden self-check failed ({total} cases)")

    def test_tc1_hdim_16_32(self):
        # 边界 #2：hdim ∈ {16, 32} 模板特化双分支
        for hdim in (16, 32):
            inputs = make_inputs(64, 96, 2, hdim, 32, seed=self.seed + hdim)
            self.check_common(*inputs)

    def test_tc2_m1_and_tail_chunk(self):
        # 边界 #12：M=1 与尾块 b<chunkB（单路径设计：per-m 计算与 chunkB 无关，无独立尾块分支）
        self.check_common(*make_inputs(8, 1, 2, 16, 4, seg_lens=[1, 0, 0, 0, 0, 0, 0, 0]))
        self.check_common(*make_inputs(16, 37, 2, 16, 9))  # 37 % 16 = 5 → 尾块 b=5 < 8

    def test_tc3_single_head(self):
        # 边界 #4：h=1 最小配置（output/grad_out 行 4B pad）
        self.check_common(*make_inputs(32, 50, 1, 16, 8))

    def test_tc4_l1_merged(self):
        # 边界 #5 + merged 满行路径：L=1 → rel_idx 全 0，三 r 同值
        inputs = make_inputs(16, 24, 2, 16, 1)
        self.assertTrue(bool((inputs[7] == 0).all()))
        self.check_common(*inputs)

    def test_tc5_duplicate_index_k(self):
        # grad_k 冲突热点：多 m 指向同一 k 行（原子累加）
        q, offsets, n_max, k, _, table_q, table_k, rel_idx = make_inputs(4, 32, 2, 16, 8)
        index_k = torch.randint(0, 4, (32,), generator=torch.Generator().manual_seed(7)).to(torch.int32).contiguous()
        self.check_common(q, offsets, n_max, k, index_k, table_q, table_k, rel_idx)

    def test_tc6_duplicate_rel_idx(self):
        # grad_table 行冲突热点（rel_idx 值域压缩到 {0,1}）
        q, offsets, n_max, k, index_k, table_q, table_k, _ = make_inputs(16, 32, 2, 16, 4)
        rel_idx = torch.randint(0, 2, (32, 3), generator=torch.Generator().manual_seed(9)).to(torch.int32).contiguous()
        self.check_common(q, offsets, n_max, k, index_k, table_q, table_k, rel_idx)

    def test_tc7_large_m_multicore(self):
        # 边界 #7：大 M（≥4096，多核 avg/tail 连续分块）
        self.check_common(*make_inputs(128, 4096, 2, 16, 64))

    def test_tc8_empty_and_dense_mixed(self):
        # 边界 #1/#7：空段（start==end）与密段混合——空段 fwd 无输出行、bwd grad_q 行保持 0
        seg_lens = [3, 0, 5, 0, 0, 2, 0, 1]
        self.check_common(*make_inputs(8, sum(seg_lens), 2, 16, 8, seg_lens=seg_lens))

    def test_tc9_backward_return_structure(self):
        # backward 返回序 = (grad_q, None, None, grad_k, None, grad_table_q, grad_table_k, None)（API 契约）
        q, offsets, n_max, k, index_k, table_q, table_k, rel_idx = make_inputs(16, 24, 2, 16, 8)
        func = ad_driving.ops.dot_prod_with_idx_v3.DotProdWithIdxV3.apply
        q_npu = q.npu().requires_grad_(True)
        k_npu = k.npu().requires_grad_(True)
        tq_npu = table_q.npu().requires_grad_(True)
        tk_npu = table_k.npu().requires_grad_(True)
        out = func(q_npu, offsets.npu(), n_max, k_npu, index_k.npu(), tq_npu, tk_npu, rel_idx.npu())
        out.sum().backward()
        grads = (q_npu.grad, k_npu.grad, tq_npu.grad, tk_npu.grad)
        for g, ref in zip(grads, (q, k, table_q, table_k)):
            self.assertIsNotNone(g)
            self.assertEqual(g.shape, ref.shape)

    def test_tc10_rel_idx_l_minus_1(self):
        # 边界 #5：rel_idx 取 L-1 边界值（table 行基址在界内）
        q, offsets, n_max, k, index_k, table_q, table_k, _ = make_inputs(16, 24, 2, 16, 8)
        rel_idx = torch.full((24, 3), 7, dtype=torch.int32).contiguous()
        self.check_common(q, offsets, n_max, k, index_k, table_q, table_k, rel_idx)


if __name__ == "__main__":
    run_tests()
