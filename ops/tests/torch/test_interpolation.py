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

"""T6 NPU 精度对拍测试 — interpolation vs 冻结 golden (T3_golden)。

═══ 对拍契约 (card G1-G5, 阈值红线禁止放宽 — interpolation1 教训) ═══

  - 期望值唯一来源 = T3 冻结 golden_interp.py（只读外部文件, md5 冻结核验 G4, OD-19 独立路径;
    golden 与被测 NPU 实现/本测试文件完全独立, 禁止镜像其分支逻辑）。
  - fwd 主判据 (G3): max_rel = max |npu - golden| / max(|golden|, REL_FLOOR) < 1e-5
    （float64 域计算; REL_FLOOR=1.0 → |golden|<1 段退化为绝对误差判据;
    OD-11 检出力: 阈值 1e-5 远低于被检输出 O(1) 量级, 无全零掩蔽, 另加信号量级下限断言）。
  - bwd 主判据 (G3): max_abs = max |grad_npu - grad_golden| < 1e-5（float64 域;
    NPU atomicAdd 累加序非确定 (OD-2), 用绝对误差判据与 golden 固定槽序 index_add_ 对拍）。
  - tie 判据 (golden_design §5, 不依赖 idx 排列): 逐行 idx 集合一致 + tie 组等权 +
    输出容差（spec §5: 等距→等权→数学对排列不敏感; 槽序排列差异 = ±ULP 级, 容差吸收）。
  - 检出力闭环 (OD-11/OD-19): C2 手工已知解 [2,4,6,8]（期望值独立于 golden 代码手工推导）+
    C1 k=1 恒等（w≡1, TL-1 权重段快速探针: 若 kernel 内混入 fast-rcp 归一化此用例必炸）+
    C4 守恒闭环 Σgrad_in == Σgrad_out（检出全零/全 NaN 广谱判据）+ fwd 双跑位级确定。
  - 输入构造 (OD-20): 全部经 golden build_case 按 CASE_MATRIX 参数化生成, 无降级路径,
    NPU 实跑强制（无 NPU 直接 fail loud, 禁 CPU 回退冒充通过）。

═══ 覆盖面 (G2, 与 T3 CASE_MATRIX 7 组一致, ≥5 组维度齐备) ═══
  k∈{1(C1),3(C3/C4/C5/C6),4(C7 超集)} × c∈{4(C2),8,64(C4)} × batch∈{1,2(C3/C5),3(C4)}
  × n=4608≥4096 大规模(C5) × tie×2(C6 边界/C7 内部+跨界)。

═══ 运行 (G5 环境纪律: /tmp 中立 cwd + PYTHONPATH 不含仓根 → 消费 T5 site-packages 部署态,
    OD-35③ 防仓内源码树遮蔽; OD-25 部署面契约由 import ad_driving _set_env 触发) ═══
  cd /tmp/opencode/t6_acc && env -u PYTHONPATH /usr/local/python3.12.13/bin/python3 -m pytest \\
    /workspace/OP/OmniDriveOps/opp/drive-ops/tests/torch/test_interpolation.py -v -s -p no:cacheprovider
"""
import hashlib
import importlib.util
import os

import torch

# ── OD-31 垫片前置判断: expecttest 可导入 (log.md Step 1 实证), 无需最小 unittest 垫片 ──
from torch_npu.testing.testcase import TestCase  # noqa: E402  (unittest.TestCase 子类, pytest 兼容)

GOLDEN_PATH = "/workspace/workflow/Pointcept/interpolation/tasks/T3_golden/output/artifacts/golden_interp.py"
GOLDEN_MD5 = "25e409f8b8595f937111357fe051624f"  # T3 冻结核验指纹 (G4, 禁改)
T3_DESIGN_MD = ("/workspace/workflow/Pointcept/interpolation/tasks/T3_golden"
                "/output/artifacts/golden_design.md")
T3_RESULT_MD = "/workspace/workflow/Pointcept/interpolation/tasks/T3_golden/output/result.md"

REL_TOL = 1e-5       # G3 fwd max_rel 红线 (⛔ 禁止放宽)
ABS_TOL_BWD = 1e-5   # G3 bwd max_abs 红线 (⛔ 禁止放宽)
REL_FLOOR = 1.0      # rel 分母下限 (|golden|<1 段 → 绝对误差判据, OD-11 检出力守卫)
SIGNAL_FLOOR = 1e-3  # 被检输出最大有效元素量级下限 (须 ≫ REL_TOL, OD-11)


def _load_golden_module():
    """加载 T3 冻结 golden (只读) 并先行 md5 核验 (G4; 失配 → 采集期即 fail loud, 基准无辜前提)。"""
    with open(GOLDEN_PATH, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest != GOLDEN_MD5:
        raise RuntimeError(
            f"golden md5 失配: {digest} != 冻结值 {GOLDEN_MD5} — 基准无辜前提破坏, 禁止对拍")
    spec = importlib.util.spec_from_file_location("golden_interp_frozen", GOLDEN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOLDEN = _load_golden_module()

import torch_npu  # noqa: E402

if not (torch.npu.is_available() and torch.npu.device_count() > 0):
    # OD-20: 本环境有卡, NPU 实跑强制; 无降级路径
    raise RuntimeError("NPU 不可用 — T6 对拍禁止 CPU 回退冒充通过 (OD-20)")

torch.npu.set_device(0)

import ad_driving  # noqa: E402  (触发 _set_env: ASCEND_CUSTOM_OPP_PATH 契约, OD-25)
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
    """interpolation 全链 (fwd+bwd) 对拍冻结 golden — 7 用例组 × fwd/bwd = 14 对拍子用例。"""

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
        """golden 全链 (冻结模块): fwd + bwd + (idx, weight) 中间量。"""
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

        # idx 集合一致 (golden_design §5 判据①, 不依赖槽序排列; 随机用例下等价于逐元素一致)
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

    # ────────────────────────── G4 基准无辜 ──────────────────────────

    def test_golden_md5_frozen(self):
        """G4: golden md5 双向核验 — 文件实测 == 冻结值, 且冻结值在 T3 交付物留痕。"""
        with open(GOLDEN_PATH, "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()
        self.assertEqual(digest, GOLDEN_MD5, "golden 文件 md5 != T3 冻结值 (正向)")
        for doc in (T3_DESIGN_MD, T3_RESULT_MD):  # 反向: 冻结值在 T3 交付物中留痕
            with open(doc, "r", encoding="utf-8") as f:
                self.assertIn(GOLDEN_MD5, f.read(), f"T3 交付物 {os.path.basename(doc)} 未留痕冻结 md5")
        print(f"[METRIC] golden md5 = {digest} == 冻结值 (双向核验通过)")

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
        expected = torch.tensor([[2.0, 4.0, 6.0, 8.0]])  # 手工独立推导, 不来自 golden 代码 (OD-19)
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
