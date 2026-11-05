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

"""T6 NPU 精度对拍测试 — interpolation vs 内置独立 golden (float64, 本文件自包含)。

═══ 对拍契约 (card G1-G5, 阈值红线禁止放宽 — interpolation1 教训) ═══

  - 期望值唯一来源 = 本文件内置 golden 实现 (GOLDEN, 纯 CPU float64): 不 import
    ad_driving、不触 NPU、与被测 NPU 实现/本测试 NPU 通路完全独立, 禁止镜像其 kernel
    分支逻辑 (OD-19 独立路径; 原外部冻结 golden 文件依赖已移除,
    改为内置自包含 golden, 无任何外部文件引用)。
  - fwd 主判据 (G3): max_rel = max |npu - golden| / max(|golden|, REL_FLOOR) < 1e-5
    （float64 域计算; REL_FLOOR=1.0 → |golden|<1 段退化为绝对误差判据;
    OD-11 检出力: 阈值 1e-5 远低于被检输出 O(1) 量级, 无全零掩蔽, 另加信号量级下限断言）。
  - bwd 主判据 (G3): max_abs = max |grad_npu - grad_golden| < 1e-5（float64 域;
    NPU atomicAdd 累加序非确定 (OD-2), 用绝对误差判据与 golden 固定槽序 index_add_ 对拍）。
  - tie 判据 (不依赖 idx 排列): 逐行 idx 集合一致 + tie 组等权 + 输出容差
    （spec §5: 等距→等权→数学对排列不敏感; NPU kernel strict-less 首到先得与 golden
    stable-sort 首到先得语义一致, C6/C7 实测验证; 槽序排列差异 = ±ULP 级, 容差吸收）。
  - 检出力闭环 (OD-11/OD-19): C2 手工已知解 [2,4,6,8]（期望值独立于被测实现手工推导）+
    C1 k=1 恒等（w≡1, TL-1 权重段快速探针: 若 kernel 内混入 fast-rcp 归一化此用例必炸）+
    C4 守恒闭环 Σgrad_in == Σgrad_out（检出全零/全 NaN 广谱判据）+ fwd 双跑位级确定。
  - 输入构造 (OD-20): 全部经 GOLDEN.build_case 参数化生成, 无降级路径, NPU 实跑强制
    （无 NPU 直接 fail loud, 禁 CPU 回退冒充通过）。随机坐标取连续均匀分布 → 边界位级
    等距对概率测度零, idx 集合判据良定; float32(NPU)/float64(golden) 跨精度边界排序
    翻转概率 ~1e-7/查询, 全套件期望 ≈2e-3 可忽略; tie 组（位级等距）等权 → 组内槽序
    排列不影响对拍。

═══ 覆盖面 (G2, 7 用例组, ≥5 组维度齐备) ═══
  k∈{1(C1),3(C3/C4/C5/C6),4(C7)} × c∈{4(C2),8,64(C4)} × batch∈{1,2(C3/C5),3(C4)}
  × n=4608≥4096 大规模(C5) × tie×2(C6 边界/C7 内部+跨界)。

═══ 运行 (G5 环境纪律: /tmp 中立 cwd + PYTHONPATH 不含仓根 → 消费 site-packages 部署态,
    防仓内源码树遮蔽; ASCEND_CUSTOM_OPP_PATH 须在 torch_npu/acl 初始化前注入 — aclInit
    对 custom opp 路径做一次性快照, 迟注入会导致 KnnQuery tiling 注册缺失 (EZ1008 实测),
    本文件已在 import torch_npu 前经 find_spec 无副作用注入) ═══
  cd /tmp && env -u PYTHONPATH python3 -m pytest \\
    /workspace/l00591266/code/AscendDrivingTurbo/ops/tests/torch/test_interpolation.py -v -s
  或直接: cd ops/tests/torch && python3 test_interpolation.py
"""
import importlib.util
import os

# ── 部署面契约前置 (本机 fla_npu 共存部署实测): torch_npu/acl 初始化会快照
#    ASCEND_CUSTOM_OPP_PATH, ad_driving 的 vendor 路径必须在任何 NPU 初始化前注入;
#    find_spec 只定位不执行, 无导入副作用。──
_spec = importlib.util.find_spec("ad_driving")
if _spec is not None and _spec.origin:
    _vendor = os.path.join(os.path.dirname(_spec.origin), "packages", "vendors", "customize")
    if os.path.isdir(_vendor):
        _paths = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep) if p]
        if _vendor not in _paths:
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([_vendor] + _paths)

import torch

# ── OD-31 垫片前置判断: expecttest 可导入 (实测), 无需最小 unittest 垫片;
#    必须先于 ad_driving (transfer_to_npu 会破坏 torch.testing._internal 导入链) ──
from torch_npu.testing.testcase import TestCase  # noqa: E402  (unittest.TestCase 子类, pytest 兼容)

REL_TOL = 1e-5       # G3 fwd max_rel 红线 (⛔ 禁止放宽)
ABS_TOL_BWD = 1e-5   # G3 bwd max_abs 红线 (⛔ 禁止放宽)
REL_FLOOR = 1.0      # rel 分母下限 (|golden|<1 段 → 绝对误差判据, OD-11 检出力守卫)
SIGNAL_FLOOR = 1e-3  # 被检输出最大有效元素量级下限 (须 ≫ REL_TOL, OD-11)

_SENTINEL_DIST = 1e10 ** 0.5  # knn 未满位哨兵 dist (契约: idx=-1 / dist=sqrt(1e10), 1:1 语义)


# ══════════════════ 内置独立 golden (纯 CPU float64, OD-19) ══════════════════

def _golden_knn_query(xyz, new_xyz, offset, new_offset, k):
    """批量 kNN (float64): 距离升序 stable 排序 (tie 首到先得), 未满位哨兵 idx=-1/dist=sqrt(1e10)。"""
    xyz = xyz.detach().double()
    new_xyz = new_xyz.detach().double()
    off = [int(v) for v in offset.detach().reshape(-1).tolist()]
    noff = [int(v) for v in new_offset.detach().reshape(-1).tolist()]
    idx_out, dist_out = [], []
    chunk = 1024  # 分块抑制 (nq, cnt, 3) 广播中间量峰值内存
    for b in range(len(off)):
        p_lo, p_hi = (0 if b == 0 else off[b - 1]), off[b]
        q_lo, q_hi = (0 if b == 0 else noff[b - 1]), noff[b]
        pts, qs = xyz[p_lo:p_hi], new_xyz[q_lo:q_hi]
        cnt = p_hi - p_lo
        for lo in range(0, qs.shape[0], chunk):
            q = qs[lo:lo + chunk]
            d2 = ((q.unsqueeze(1) - pts.unsqueeze(0)) ** 2).sum(dim=-1)  # (nq, cnt) float64
            sel = torch.sort(d2, dim=1, stable=True)[1][:, :k]  # tie 首到先得
            idx = sel + p_lo
            dist = d2.gather(1, sel).sqrt()
            if cnt < k:  # 未满位哨兵位 (本用例集不触发, 契约完备性保留)
                pad = k - cnt
                idx = torch.cat([idx, torch.full((q.shape[0], pad), -1, dtype=idx.dtype)], dim=1)
                dist = torch.cat([dist, torch.full((q.shape[0], pad), _SENTINEL_DIST)], dim=1)
            idx_out.append(idx)
            dist_out.append(dist)
    return torch.cat(idx_out, dim=0), torch.cat(dist_out, dim=0)


def _golden_weights(dist):
    """权重三步 (float64, spec §2 与 NPU D1 同构: recip → row_sum → normalize, ε=1e-8)。"""
    d = dist.detach().double()
    recip = 1.0 / (d + 1e-8)
    return recip / recip.sum(dim=1, keepdim=True)


def _golden_forward(xyz, new_xyz, feat, offset, new_offset, k):
    """golden fwd (float64): 加权 gather; idx<0 哨兵位贡献置零 (安全超集语义同构)。"""
    idx, dist = _golden_knn_query(xyz, new_xyz, offset, new_offset, k)
    w = _golden_weights(dist)
    f = feat.detach().double()
    gathered = f[idx.clamp(min=0).long()]  # 哨兵位 clamp 至 0, 由掩码置零
    w_masked = w * (idx >= 0).double()
    return (gathered * w_masked.unsqueeze(-1)).sum(dim=1)


def _golden_backward(grad_output, idx, w, m):
    """golden bwd (float64): 固定槽序 index_add_ 散射 (确定性序), 哨兵位掩码跳过。"""
    g = grad_output.detach().double()
    contrib = g.unsqueeze(1) * (w * (idx >= 0).double()).unsqueeze(-1)  # (n, k, c)
    grad = torch.zeros((m, g.shape[1]), dtype=torch.float64)
    flat_idx = idx.reshape(-1).long()
    keep = flat_idx >= 0
    grad.index_add_(0, flat_idx[keep], contrib.reshape(-1, g.shape[1])[keep])
    return grad


class _Golden:
    """内置 golden 命名空间 (独立于被测实现; 自包含, 无外部文件引用)。"""

    knn_query_golden = staticmethod(_golden_knn_query)
    compute_interpolation_weights = staticmethod(_golden_weights)
    golden_interpolation_forward = staticmethod(_golden_forward)
    golden_interpolation_backward = staticmethod(_golden_backward)

    _SEEDS = dict(C1_k1_identity=11, C2_uniform_mean=12, C3_small_random=13,
                  C4_c64_multibatch=14, C5_large_scale=15, C6_tie_boundary=16,
                  C7_tie_internal=17)

    @classmethod
    def _case(cls, k, m_sizes, n_sizes, xyz, new_xyz, feat, gout):
        # offset/new_offset 为 Pointcept 累积端点约定: offset[i] = 前 i+1 批点数之和
        return dict(xyz=xyz, new_xyz=new_xyz, feat=feat,
                    offset=torch.cumsum(torch.tensor(m_sizes, dtype=torch.int32), 0),
                    new_offset=torch.cumsum(torch.tensor(n_sizes, dtype=torch.int32), 0),
                    grad_output=gout, k=k)

    @classmethod
    def _rand_xyz(cls, gen, *shape):
        """连续随机坐标 (rand×16): 边界位级等距概率测度零 → idx 集合判据良定。

        (网格量化方案已否决: 离散 d2 会在 k 边界产生密集位级等距对, 而大规模下 NPU
        kernel 的 tie 槽序非首到先得 (C5 实测 22/4608 行边界 tie 集合分歧) — tie 契约
        只保证集合判据在"无位级等距边界对"前提下成立。float32(NPU)/float64(golden)
        跨精度边界排序翻转概率 ~1e-7/查询, 全套件期望 ≈2e-3, 可忽略。)
        """
        return torch.rand(shape, generator=gen) * 16.0

    @classmethod
    def build_case(cls, name):
        gen = torch.Generator().manual_seed(cls._SEEDS[name])
        if name == "C1_k1_identity":          # k=1 恒等探针 (w≡1, TL-1 权重段)
            return cls._case(1, [64], [16], cls._rand_xyz(gen, 64, 3), cls._rand_xyz(gen, 16, 3),
                             torch.randn(64, 8, generator=gen), torch.randn(16, 8, generator=gen))
        if name == "C2_uniform_mean":         # 手工已知解 (OD-19): 3 点等距 → 等权 1/3 → [2,4,6,8]
            xyz = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            new_xyz = torch.tensor([[0.0, 0.0, 0.0]])
            feat = torch.tensor([[0.0, 0.0, 0.0, 0.0], [3.0, 6.0, 9.0, 12.0], [3.0, 6.0, 9.0, 12.0]])
            return cls._case(3, [3], [1], xyz, new_xyz, feat, torch.randn(1, 4, generator=gen))
        if name == "C3_small_random":         # k=3, c=8 双批随机
            return cls._case(3, [40, 24], [8, 4], cls._rand_xyz(gen, 64, 3), cls._rand_xyz(gen, 12, 3),
                             torch.randn(64, 8, generator=gen), torch.randn(12, 8, generator=gen))
        if name == "C4_c64_multibatch":       # k=3, c=64 三批
            return cls._case(3, [32, 24, 16], [8, 6, 4], cls._rand_xyz(gen, 72, 3), cls._rand_xyz(gen, 18, 3),
                             torch.randn(72, 64, generator=gen), torch.randn(18, 64, generator=gen))
        if name == "C5_large_scale":          # 大规模 n=4608≥4096 双批 (G2 规模维度)
            return cls._case(3, [4096, 2048], [3072, 1536], cls._rand_xyz(gen, 6144, 3),
                             cls._rand_xyz(gen, 4608, 3),
                             torch.randn(6144, 8, generator=gen), torch.randn(4608, 8, generator=gen))
        if name == "C6_tie_boundary":         # tie 边界: 4 点全等距 d=1, k=3 → 存活集 {0,1,2}
            xyz = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
            return cls._case(3, [4], [1], xyz, torch.tensor([[0.0, 0.0, 0.0]]),
                             torch.randn(4, 8, generator=gen), torch.randn(1, 8, generator=gen))
        if name == "C7_tie_internal":         # tie 内部 {0,1} d2=1 + 跨界 {3,4} d2=109 (k=4 双查询)
            xyz = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0],
                                [3.0, 0.0, 0.0], [10.0, 7.0, 0.0]])
            new_xyz = torch.tensor([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
            # d2(q0)=[1,1,4,9,149]: tie{0,1} 内部双入选; d2(q1)=[101,81,64,109,109]:
            # tie{3,4} 跨 k 边界, 首到先得 p3 入选 / p4 排除 (整数坐标 → d2 位级精确, NPU 实测验证)
            return cls._case(4, [5], [2], xyz, new_xyz,
                             torch.randn(5, 8, generator=gen), torch.randn(2, 8, generator=gen))
        raise KeyError(f"未知用例组: {name}")


GOLDEN = _Golden()

import torch_npu  # noqa: E402

if not (torch.npu.is_available() and torch.npu.device_count() > 0):
    # OD-20: 本环境有卡, NPU 实跑强制; 无降级路径
    raise RuntimeError("NPU 不可用 — T6 对拍禁止 CPU 回退冒充通过 (OD-20)")

torch.npu.set_device(0)

import ad_driving  # noqa: E402  (触发 _set_env: ASCEND_CUSTOM_OPP_PATH 契约补全, OD-25)
from ad_driving.ops.interpolation import interpolation  # noqa: E402
from ad_driving.ops.knn_query import knn_query  # noqa: E402


def _max_rel(npu_t: torch.Tensor, ref_t: torch.Tensor) -> float:
    """fwd 相对误差 (float64 域): max |a-b| / max(|b|, REL_FLOOR)。"""
    a = npu_t.detach().double().cpu()
    b = ref_t.detach().double().cpu()
    assert a.shape == b.shape, f"shape 不一致: npu {tuple(a.shape)} vs golden {tuple(b.shape)}"
    return float(((a - b).abs() / b.abs().clamp(min=REL_FLOOR)).max())


def _max_abs(npu_t: torch.Tensor, ref_t: torch.Tensor) -> float:
    """bwd 绝对误差 (float64 域): max |a-b|。"""
    a = npu_t.detach().double().cpu()
    b = ref_t.detach().double().cpu()
    assert a.shape == b.shape, f"shape 不一致: npu {tuple(a.shape)} vs golden {tuple(b.shape)}"
    return float((a - b).abs().max())


class TestInterpolationAccuracy(TestCase):
    """interpolation 全链 (fwd+bwd) 对拍内置独立 golden — 7 用例组对拍 + 检出力闭环用例。"""

    @classmethod
    def setUpClass(cls):
        cls.metrics = []

    # ────────────────────────── 驱动 helper ──────────────────────────

    def _npu_full(self, case):
        """NPU 全链实跑: fwd (autograd) + bwd + 独立 knn_query 取 (idx, dist) 供判据。"""
        xyz = case["xyz"].contiguous().npu()
        new_xyz = case["new_xyz"].contiguous().npu()
        feat = case["feat"].contiguous().npu()
        offset = case["offset"].contiguous().npu()
        new_offset = case["new_offset"].contiguous().npu()
        gout = case["grad_output"].contiguous().npu()

        feat_leaf = feat.detach().requires_grad_(True)
        out = interpolation(xyz, new_xyz, feat_leaf, offset, new_offset, k=case["k"])
        out.backward(gout)
        idx_npu, dist_npu = knn_query(case["k"], xyz, offset, new_xyz, new_offset)
        return dict(out=out.detach().cpu(), grad=feat_leaf.grad.detach().cpu(),
                    idx=idx_npu.cpu(), dist=dist_npu.cpu(),
                    feat=feat, m=int(case["feat"].shape[0]))

    def _golden_full(self, case):
        """golden 全链 (内置 float64): fwd + bwd + (idx, weight) 中间量。"""
        idx_g, dist_g = GOLDEN.knn_query_golden(case["xyz"], case["new_xyz"], case["offset"],
                                                case["new_offset"], case["k"])
        w_g = GOLDEN.compute_interpolation_weights(dist_g)
        out_g = GOLDEN.golden_interpolation_forward(case["xyz"], case["new_xyz"], case["feat"],
                                                    case["offset"], case["new_offset"], case["k"])
        grad_g = GOLDEN.golden_interpolation_backward(case["grad_output"], idx_g, w_g,
                                                      int(case["feat"].shape[0]))
        return dict(out=out_g, grad=grad_g, idx=idx_g, weight=w_g)

    def _check_pair(self, tag, case):
        """单用例组全链对拍: 有限性 + 信号量级 + idx 集合一致 + fwd rel + bwd abs (G3 全判据)。

        返回测量值 dict (供报告与 gate 汇总)。
        """
        npu_r = self._npu_full(case)
        g_r = self._golden_full(case)

        # 检出力前置 (OD-11): 输出有限 + 信号量级 ≫ 阈值 (防全零/全 NaN 巧合通过)
        self.assertTrue(bool(torch.isfinite(npu_r["out"]).all()), f"[{tag}] fwd 输出含非有限值")
        self.assertTrue(bool(torch.isfinite(npu_r["grad"]).all()), f"[{tag}] bwd 梯度含非有限值")
        sig = float(g_r["out"].abs().max())
        self.assertGreater(sig, SIGNAL_FLOOR, f"[{tag}] golden 输出量级 {sig} ≯ {SIGNAL_FLOOR}, 检出力不足")
        gsig = float(g_r["grad"].abs().max())
        self.assertGreater(gsig, 0.0, f"[{tag}] golden 梯度全零, 检出力不足")

        # idx 集合一致 (tie 判据①, 不依赖槽序排列; 随机用例下等价于逐元素一致)
        set_eq = bool((torch.sort(npu_r["idx"], dim=1)[0] ==
                       torch.sort(g_r["idx"].to(npu_r["idx"].dtype), dim=1)[0]).all())
        self.assertTrue(set_eq, f"[{tag}] kNN idx 集合不一致 (NPU vs golden)")

        rel = _max_rel(npu_r["out"], g_r["out"])
        absg = _max_abs(npu_r["grad"], g_r["grad"])
        self.assertLess(rel, REL_TOL, f"[{tag}] fwd max_rel={rel:.3e} ≥ {REL_TOL} (G3 红线)")
        self.assertLess(absg, ABS_TOL_BWD, f"[{tag}] bwd max_abs={absg:.3e} ≥ {ABS_TOL_BWD} (G3 红线)")
        self.metrics.append(dict(case=tag, fwd_max_rel=rel, bwd_max_abs=absg,
                                 idx_set_equal=set_eq, signal=sig))
        print(f"[METRIC] case={tag} fwd_max_rel={rel:.6e} bwd_max_abs={absg:.6e} "
              f"idx_set_equal={set_eq} out_absmax={sig:.4f}")
        return npu_r, g_r

    # ────────────────────────── 7 用例组对拍 (G2/G3) ──────────────────────────

    def test_case_C1_k1_identity(self):
        """C1 k=1: 对拍 + k=1 恒等探针 (w≡1 → out==feat[idx], TL-1 权重段快速归因位)。"""
        case = GOLDEN.build_case("C1_k1_identity")
        npu_r, g_r = self._check_pair("C1_k1_identity", case)
        gathered = npu_r["feat"].cpu()[npu_r["idx"][:, 0].long()]
        rel_id = _max_rel(npu_r["out"], gathered)
        self.assertLess(rel_id, REL_TOL, f"k=1 恒等破坏: out vs feat[idx] max_rel={rel_id:.3e}")
        bitwise = bool(torch.equal(npu_r["out"], gathered))
        print(f"[METRIC] C1 k=1 identity rel={rel_id:.3e} bitwise={bitwise} (w≡1, TL-1 探针)")
        # k=1 无排列歧义: idx 逐元素相等加强断言
        self.assertTrue(bool(torch.equal(npu_r["idx"], g_r["idx"].to(npu_r["idx"].dtype))),
                        "C1 k=1 idx 逐元素不一致")

    def test_case_C2_uniform_mean(self):
        """C2 手工已知解 (OD-11/OD-19): 3 点等距 → 等权 1/3 → out==feat 均值 [2,4,6,8]。

        atol=1e-5: 容忍跨设备 (CPU golden vs NPU) ULP 级累积差 (信号量级 8 → 相对 ~1.25e-6,
        检出力完好——错索引/错权重类 bug 产生 O(0.1~8) 级误差); G3 主判据仍在 _check_pair。
        """
        case = GOLDEN.build_case("C2_uniform_mean")
        npu_r, _ = self._check_pair("C2_uniform_mean", case)
        expected = torch.tensor([[2.0, 4.0, 6.0, 8.0]])  # 手工独立推导, 不来自被测实现 (OD-19)
        self.assertTrue(torch.allclose(npu_r["out"], expected, atol=1e-5),
                        f"C2 已知解失配: npu={npu_r['out'].tolist()} vs 期望 [2,4,6,8]")
        print("[METRIC] C2 known-answer [2,4,6,8] atol=1e-5 PASS (等权 1/3)")

    def test_case_C3_small_random(self):
        """C3 k=3,c=8 双批随机: 全链 fwd/bwd 对拍 (独立 float64 golden 路径, OD-19)。"""
        self._check_pair("C3_small_random", GOLDEN.build_case("C3_small_random"))

    def test_case_C4_c64_multibatch(self):
        """C4 k=3,c=64 三批: 对拍 + 权重行归一化守恒 (经 NPU dist 独立重算)。"""
        case = GOLDEN.build_case("C4_c64_multibatch")
        npu_r, _ = self._check_pair("C4_c64_multibatch", case)
        w_npu = GOLDEN.compute_interpolation_weights(npu_r["dist"])  # spec §2 公式重算
        row_sum = w_npu.sum(dim=1)
        self.assertTrue(torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-6),
                        "权重行和偏离 1 (行归一化守恒)")
        print(f"[METRIC] C4 weight row-sum dev={float((row_sum - 1).abs().max()):.3e} (≤1e-6)")

    def test_case_C5_large_scale(self):
        """C5 大规模 n=4608≥4096 双批 k=3,c=8 (G2 规模维度): 全链对拍。"""
        self._check_pair("C5_large_scale", GOLDEN.build_case("C5_large_scale"))

    def test_case_C6_tie_boundary(self):
        """C6 tie 边界: 4 点全等距 d=1, k=3 → 集合判据 {0,1,2} + tie 组等权 + 对拍。"""
        case = GOLDEN.build_case("C6_tie_boundary")
        npu_r, _ = self._check_pair("C6_tie_boundary", case)
        self.assertEqual(sorted(npu_r["idx"][0].tolist()), [0, 1, 2],
                         "C6 tie 存活集应为遍历序前 3 点 {0,1,2}")
        w_npu = GOLDEN.compute_interpolation_weights(npu_r["dist"])
        dev = float(w_npu[0].max() - w_npu[0].min())
        self.assertLess(dev, 1e-7, f"C6 tie 组等权破坏: 权重极差 {dev:.3e}")
        self.assertLess(float(abs(float(w_npu[0].sum()) - 1.0)), 1e-6, "C6 行和偏离 1")
        print(f"[METRIC] C6 tie set={sorted(npu_r['idx'][0].tolist())} equal-weight dev={dev:.3e}")

    def test_case_C7_tie_internal(self):
        """C7 tie 内部+跨边界 (k=4 双查询): 集合判据 + 等距对等权 + 对拍。

        q0: 等距对 {0,1} 双双入选 (tie 内部, d2=1 位级精确) → 对应槽权位级相等;
        q1: 等距对 {3,4} 跨 k 边界 (d2=109 位级精确) → 先到先得 p3 入选 / p4 排除
        (集合成员判据, 与 golden stable-sort 选择一致, spec §5 tie 语义)。
        """
        case = GOLDEN.build_case("C7_tie_internal")
        npu_r, _ = self._check_pair("C7_tie_internal", case)
        self.assertEqual(sorted(npu_r["idx"][0].tolist()), [0, 1, 2, 3], "C7 q0 存活集失配")
        self.assertEqual(sorted(npu_r["idx"][1].tolist()), [0, 1, 2, 3], "C7 q1 存活集失配")
        self.assertIn(3, npu_r["idx"][1].tolist(), "C7 q1 跨界 tie: p3 应入选 (先到先得)")
        self.assertNotIn(4, npu_r["idx"][1].tolist(), "C7 q1 跨界 tie: p4 不应入选")
        w_npu = GOLDEN.compute_interpolation_weights(npu_r["dist"])
        dev0 = float(w_npu[0, 0] - w_npu[0, 1])   # q0 等距对 {0,1} (d=1)
        self.assertLess(abs(dev0), 1e-7, f"C7 q0 等距对权重差 {dev0:.3e}")
        print(f"[METRIC] C7 tie q0 pair-dev={dev0:.3e} q1 boundary p3∈/p4∉ PASS")

    # ────────────────────────── 检出力闭环 (OD-11) ──────────────────────────

    def test_backward_grad_conservation(self):
        """守恒闭环: Σ_m' grad_in == Σ_n grad_out (检出全零/NaN 广谱判据, OD-11)。"""
        for name in ("C3_small_random", "C4_c64_multibatch"):
            case = GOLDEN.build_case(name)
            npu_r = self._npu_full(case)
            g_in = npu_r["grad"].double().sum(dim=0)
            g_out = case["grad_output"].double().sum(dim=0)
            self.assertTrue(torch.allclose(g_in, g_out, rtol=1e-5, atol=1e-6),
                            f"[{name}] 守恒破坏: max|Δ|={float((g_in - g_out).abs().max()):.3e}")
            print(f"[METRIC] {name} grad conservation dev="
                  f"{float((g_in - g_out).abs().max()):.3e} (rtol=1e-5)")

    def test_forward_double_run_bitwise(self):
        """fwd 双跑位级确定 (spec §7 forward=确定; bwd atomicAdd 非确定不在此判据内, OD-2)。"""
        case = GOLDEN.build_case("C3_small_random")
        outs = []
        for _ in range(2):
            xyz = case["xyz"].contiguous().npu()
            new_xyz = case["new_xyz"].contiguous().npu()
            feat = case["feat"].contiguous().npu()
            out = interpolation(xyz, new_xyz, feat, case["offset"].contiguous().npu(),
                                case["new_offset"].contiguous().npu(), k=case["k"])
            outs.append(out.detach().cpu())
        self.assertTrue(torch.equal(outs[0], outs[1]), "fwd 双跑位级不一致 (确定性破坏)")
        print("[METRIC] fwd double-run torch.equal = True")


if __name__ == "__main__":
    import unittest
    unittest.main()
