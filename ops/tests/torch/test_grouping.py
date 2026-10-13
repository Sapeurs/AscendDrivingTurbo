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

"""grouping NPU kernel 精度测试（T6 交付: 内嵌 T5 冻结 golden 对拍, ≥7 用例 NPU 实跑）。

对拍契约（card T6 + T1 operator_spec.yaml + T2 design_plan §e/§g + T5 冻结锚点）:
  - 参考实现 = T5 冻结 golden grouping_golden, 已内嵌于本文件
    （原 tests/torch/golden_grouping.py 合并交付, 单文件自包含, 零外部 golden 副本）;
    其函数源码 md5 由 test_golden_fingerprint_frozen 每轮机械哨兵校验
    （指纹漂移 = 本轮对比无效）;
    golden 强制 CPU 张量确定性执行（OD-2/OD-5）, 禁被测路径反推期望值（OD-19）,
    手工推导已知解字面量锚点保留于 test_golden_known_answers。
  - golden 公式（语义真源 T1 operator_spec.yaml; 上游 master @1342eda3
    Pointcept libs/pointops functions/grouping.py:36-60）:
      j = idx[mi, si]
      grouped_feat[mi, si, :] = feat[j, :]                  (j 有效: 0 <= j < n)
                              = 0                           (j 无效: j < 0 或 j >= n;
                                                             R2 裁决静默置零, 对齐 NPU kernel)
      with_xyz=True:
        grouped_xyz[mi, si, :] = (xyz[j, :] - new_xyz[mi, :]) * mask    (方向 = 邻居 − 中心)
        mask = 1.0 if j 有效 else 0.0
        输出 = cat((grouped_xyz, grouped_feat), dim=-1)  → (m, nsample, 3+c)，坐标前特征后
      with_xyz=False:
        输出 = grouped_feat                               → (m, nsample, c)
    载体 = torch gather + 显式 valid mask（(idx>=0)&(idx<n)）, 等价复现上游复合层
    "补零行 + torch 负索引 + sign(idx+1) einsum" 技巧而非逐行复刻（T5 golden_design.md
    等价性论证; T5 交付时已与上游复合载体在合法定义域 {idx>=0}∪{idx=-1} 逐位相等交叉核对）。
  - 本算子 idx 为输入、无 tie-break 歧义 → 全部逐元素确定型比对
    （禁以任何"顺序差异"理由放宽判据, card OD-5）。
  - 无效 idx（j<0 ∨ j>=n）双侧防御置零（R2 裁决口径）; 相对坐标方向 = 邻居 − 中心;
    通道序 = 坐标前(3) 特征后(c)。
  - 容差（OD-11: gather 为精确搬运, 取紧容差; 非零即查非精确搬运路径, 禁放宽）:
    rtol=1e-6 / atol=1e-7; 逐用例打印 max_abs_err/max_rel_err/bitwise_equal 供精度报告。
  - 检出力（OD-11）: feat 用非平凡随机值; 无效 idx 用例零块位置精确断言
    （invalid 槽位全零 + valid 槽位非零）+ 全零巧合防护（输出绝对和 > 0）。

基类说明: 本环境离线缺 expecttest（torch_npu.testing.testcase 基类硬依赖, OD-31 垫片
前置条件不成立——testcase.py:23/54 真实符号引用），故用 stdlib unittest.TestCase;
pytest 8.3.2 原生收集, 标准断言外零 expecttest 专有 API（grep assertExpected = 0）。

运行（OD-3/OD-35③: /tmp 中立 cwd + PYTHONPATH 仅含仓根, NPU 实跑收尾 OD-20）:
  cd /tmp/opencode
  export ASCEND_CUSTOM_OPP_PATH=<仓根>/ad_driving/packages/vendors/customize
  PYTHONPATH=<仓根> /usr/local/python3.12.13/bin/python3 -m pytest \
      <仓根>/tests/torch/test_grouping.py -v -s
"""
import hashlib
import inspect
import os
import sys
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ad_driving  # noqa: E402,F401  # PYTHONPATH=<仓根>（OD-3 中立 cwd）, 包初始化 _set_env
from ad_driving.ops import grouping as grouping_op  # noqa: E402  # kernel 入口（T4 冒烟姿势）

RTOL = 1e-6
ATOL = 1e-7
GOLDEN_MD5_FROZEN = "94b541a0f9f30d80f8bdcd33ca0b5283"  # T5 交付指纹（内嵌 grouping_golden 函数源码冻结锚点）


# ─────────────────────────────────────────────────────────────────────────
# T5 冻结 golden 参考实现（原 tests/torch/golden_grouping.py 合并内嵌）。
# ⛔ OD-2/OD-5: 计算本体强制 CPU 张量确定性执行（bwd scatter-add 在 NPU 上原子
# 非确定, 参考路径禁 NPU）; 输入任意设备自动迁移 CPU, 返回 CPU 张量。
# 无随机性（纯 gather/减法/mask/cat）, 置信度高——语义逐条锚定 T1 operator_spec.yaml
# 并与上游源码逐行核验一致, 4 组手工推导已知解自测全过（test_golden_known_answers）。
# ─────────────────────────────────────────────────────────────────────────

def grouping_golden(idx, feat, xyz=None, new_xyz=None, with_xyz=False):
    """grouping 冻结 golden 参考实现（CPU 确定性, OD-2/OD-5）。

    Args:
        idx: (m, nsample) 整型张量（int32/int64）, 邻居索引; 哨兵 -1 = 无效邻居;
             取值须属 {-1} ∪ [0, n)（j >= n / j <= -2 由 valid mask 防御性置零）。
        feat: (n, c) 源点特征（float32; dtype 跟随输入, 不作参数）。
        xyz: (n, 3) 源点坐标; 仅 with_xyz=True 时必需。
        new_xyz: (m, 3) 中心点坐标; None → new_xyz = xyz（自分组）。
        with_xyz: bool, 是否拼接相对坐标段（坐标前 3 通道, 特征后 c 通道）。

    Returns:
        CPU 张量: (m, nsample, c) 或 with_xyz=True 时 (m, nsample, 3+c), 连续, dtype=feat.dtype。
    """
    # ⛔ OD-2/OD-5: 参考实现强制 CPU 张量——任意设备输入统一迁移 CPU, 计算确定性
    idx_c = idx.detach().to(device="cpu")
    feat_c = feat.detach().to(device="cpu")
    if idx_c.dtype.is_floating_point or idx_c.dtype == torch.bool:
        raise TypeError(f"idx 须为整型张量, 实际 dtype={idx.dtype}")
    if idx_c.dim() != 2:
        raise ValueError(f"idx 须为 (m, nsample) 二维张量, 实际 shape={tuple(idx.shape)}")
    if feat_c.dim() != 2:
        raise ValueError(f"feat 须为 (n, c) 二维张量, 实际 shape={tuple(feat.shape)}")

    m, nsample = idx_c.shape
    n, c = feat_c.shape
    idx_long = idx_c.to(torch.long)

    # 无效 idx 判定: j<0 ∨ j>=n 双侧覆盖（-1 哨兵主路径 + idx<=-2/idx>=n 防御域）
    valid = (idx_long >= 0) & (idx_long < n)
    # 越界/负值钳到 0 行再 gather（防 torch 索引越界硬错误）, 随后用 valid mask 置零
    safe_idx = torch.where(valid, idx_long, torch.zeros_like(idx_long))
    grouped_feat = feat_c[safe_idx.reshape(-1), :].reshape(m, nsample, c)
    grouped_feat = grouped_feat * valid.unsqueeze(-1).to(grouped_feat.dtype)

    if not with_xyz:
        return grouped_feat

    if xyz is None:
        raise ValueError("with_xyz=True 时 xyz 为必需参数")
    xyz_c = xyz.detach().to(device="cpu")
    if tuple(xyz_c.shape) != (n, 3):
        raise ValueError(f"xyz 须为 ({n}, 3), 实际 shape={tuple(xyz_c.shape)}")
    if new_xyz is None:
        new_xyz_c = xyz_c  # 自分组（上游 functions/grouping.py:37-38）
    else:
        new_xyz_c = new_xyz.detach().to(device="cpu")
        if tuple(new_xyz_c.shape) != (m, 3):
            raise ValueError(f"new_xyz 须为 ({m}, 3), 实际 shape={tuple(new_xyz_c.shape)}")

    # 相对坐标方向 = 邻居 − 中心（上游 :50-54; 方向符号陷阱, 禁中心 − 邻居）
    grouped_xyz = xyz_c[safe_idx.reshape(-1), :].reshape(m, nsample, 3) - new_xyz_c.unsqueeze(1)
    # mask: 合法定义域内 ≡ sign(idx+1)（上游 :49）; 此处以 valid 分支实现,
    # 同时纠正 sign 对 idx<=-2 的反号缺陷并覆盖 idx>=n 防御（T1 migration_notes）
    grouped_xyz = grouped_xyz * valid.unsqueeze(-1).to(grouped_xyz.dtype)
    # 通道序 = 坐标前(3) 特征后(c)（上游 :58; 下游 v2m1:149 切片实证）
    return torch.cat((grouped_xyz, grouped_feat), dim=-1)


def _make_idx(seed, m, nsample, n, mode="mixed"):
    """固定种子 idx 构造（CPU, OD-20 参数化, 跨运行确定）。

    mode: clean=全合法 | sentinel=含 -1 哨兵 | mixed=含 -1/越界/防御域/重复混合
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (m, nsample), generator=g, dtype=torch.int64)
    if mode == "clean":
        return idx
    flat = idx.view(-1)
    num = flat.numel()
    flat[0:num:5] = -1           # -1 哨兵（knn/ball_query 空槽主路径）
    if mode == "mixed":
        flat[1:num:7] = n        # idx == n（越界下界, 防御置零域）
        flat[2:num:11] = n + 3   # idx > n（越界域, 防御置零）
        flat[3:num:13] = -7      # idx <= -2（防御域, 静默置零）
        flat[4:num:4] = flat[0].item()  # 重复 gather
    return idx.view(m, nsample)


class TestGroupingAccuracy(unittest.TestCase):
    """card 用例 ①-⑦（G2: def test_ >= 7）+ G4 golden 冻结指纹哨兵。"""

    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)
        torch.npu.set_device(0)

    # ---------- 内部工具 ----------

    def _run_kernel(self, idx, feat, xyz=None, new_xyz=None, with_xyz=False):
        return grouping_op(
            idx.npu(), feat.npu(),
            xyz.npu() if xyz is not None else None,
            new_xyz.npu() if new_xyz is not None else None,
            with_xyz)

    def _check(self, name, idx, feat, xyz=None, new_xyz=None, with_xyz=False):
        """NPU kernel vs 冻结 golden 逐元素确定型比对（报告 [METRIC] 数据源）。"""
        out = self._run_kernel(idx, feat, xyz, new_xyz, with_xyz).cpu()
        expect = grouping_golden(idx, feat, xyz, new_xyz, with_xyz)
        self.assertEqual(tuple(out.shape), tuple(expect.shape), f"{name}: shape")
        self.assertEqual(out.dtype, expect.dtype, f"{name}: dtype")
        self.assertTrue(out.is_contiguous(), f"{name}: contiguous")
        diff = (out.double() - expect.double()).abs()
        denom = expect.double().abs()
        rel = torch.where(denom > 0, diff / denom, diff)
        max_abs = float(diff.max())
        max_rel = float(rel.max())
        bitwise = bool(torch.equal(out, expect))
        n = feat.shape[0]
        valid = (idx >= 0) & (idx < n)
        n_invalid = int((~valid).sum())
        print(f"[METRIC] case={name} shape={tuple(out.shape)} "
              f"invalid_slots={n_invalid}/{idx.numel()} "
              f"max_abs_err={max_abs:.3e} max_rel_err={max_rel:.3e} "
              f"bitwise_equal={bitwise}")
        self.assertTrue(bool(torch.allclose(out, expect, rtol=RTOL, atol=ATOL)),
                        f"{name}: value mismatch beyond rtol={RTOL}/atol={ATOL}")
        # OD-11 全零巧合防护（非平凡随机 feat 下输出绝对和必非零）
        self.assertGreater(float(out.abs().sum()), 0.0, f"{name}: all-zero output")
        if n_invalid:
            rows = out.view(idx.shape[0], idx.shape[1], -1)
            # 零块位置精确: invalid 槽位整行全零（with_xyz 时坐标段与特征段均零）
            self.assertTrue(bool((rows[~valid] == 0).all()),
                            f"{name}: invalid rows not all-zero")
            # 零块位置精确: valid 槽位行和必非零（零块不得越界污染 valid 槽）
            self.assertTrue(bool((rows[valid].abs().sum(-1) > 0).all()),
                            f"{name}: valid row unexpectedly zero (misplaced zero-block)")
        return out

    # ---------- 用例 ----------

    def test_golden_fingerprint_frozen(self):
        # G4 冻结锚点哨兵（每轮回归前校验内嵌 golden 函数源码指纹, 指纹漂移=本轮对比无效）
        source = inspect.getsource(grouping_golden)
        digest = hashlib.md5(source.encode("utf-8")).hexdigest()
        self.assertEqual(digest, GOLDEN_MD5_FROZEN,
                         f"golden fingerprint drifted: {digest}")
        print(f"[METRIC] case=golden_fingerprint md5={digest} (frozen anchor OK)")

    def test_golden_known_answers(self):
        # OD-19: golden 本体已知解自测（期望值全部手工独立推导, 字面量嵌入, 禁被测实现反推）
        # H1: idx=-1 哨兵 + with_xyz=True（方向/掩码/通道序/置零四合一手工数值推导）:
        #     行0中心(10,20,30): j=1→xyz[1]-c=(-9,-19,-29),feat=(3,4); j=-1→全零;
        #     j=0→(0-10,0-20,0-30)=(-10,-20,-30),feat=(1,2)。
        #     行1中心(40,50,60): j=2→(-38,-48,-58),(5,6); j=1→(-39,-49,-59),(3,4); j=-1→全零。
        #     方向=邻居−中心(值为负); 坐标在前特征在后; idx=-1 行坐标×mask 与特征同置零。
        feat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        new_xyz = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
        idx = torch.tensor([[1, -1, 0], [2, 1, -1]], dtype=torch.int32)
        expected = torch.tensor([
            [[-9.0, -19.0, -29.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0], [-10.0, -20.0, -30.0, 1.0, 2.0]],
            [[-38.0, -48.0, -58.0, 5.0, 6.0], [-39.0, -49.0, -59.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
        ])
        out = grouping_golden(idx, feat, xyz, new_xyz, with_xyz=True)
        self.assertEqual(tuple(out.shape), (2, 3, 5), "H1: shape")
        self.assertTrue(torch.equal(out, expected),
                        "H1: idx=-1+with_xyz 手工数值(方向/掩码/通道序)")

        # H2: with_xyz=False 重复 idx + -1 哨兵
        feat = torch.tensor([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
        idx = torch.tensor([[0, 1, 1, -1]], dtype=torch.int32)
        expected = torch.tensor([[[10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [20.0, 21.0, 22.0], [0.0, 0.0, 0.0]]])
        out = grouping_golden(idx, feat, with_xyz=False)
        self.assertTrue(torch.equal(out, expected), "H2: 重复idx+哨兵置零(with_xyz=False)")

        # H3: 自分组 new_xyz=None（相对坐标 = 邻居 − 自身中心）
        feat = torch.tensor([[5.0], [7.0]])
        xyz = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        idx = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32)
        expected = torch.tensor([
            [[0.0, 0.0, 0.0, 5.0], [3.0, 3.0, 3.0, 7.0]],
            [[0.0, 0.0, 0.0, 7.0], [0.0, 0.0, 0.0, 0.0]],
        ])
        out = grouping_golden(idx, feat, xyz, None, with_xyz=True)
        self.assertTrue(torch.equal(out, expected), "H3: 自分组 new_xyz=None")

        # H4: 防御域 j>=n / j<=-2 → 全零行（golden 契约行为, R2 裁决静默置零）
        feat = torch.tensor([[1.0], [2.0]])
        idx = torch.tensor([[5, -2], [1, 0]], dtype=torch.int32)
        expected = torch.tensor([[[0.0], [0.0]], [[2.0], [1.0]]])
        out = grouping_golden(idx, feat, with_xyz=False)
        self.assertTrue(torch.equal(out, expected), "H4: idx>=n与idx<=-2防御置零")
        print("[METRIC] case=golden_known_answers H1-H4 all passed")

    def test_basic_gather_no_invalid(self):
        # ① 基本 gather（无无效 idx, with_xyz=False）: n=12, m=4, nsample=3, c=5
        g = torch.Generator().manual_seed(11)
        feat = torch.randn(12, 5, generator=g).contiguous()
        idx = _make_idx(1, 4, 3, 12, "clean")
        self.assertFalse(bool(((idx < 0) | (idx >= 12)).any()), "case must be all-valid idx")
        self._check("basic_gather_clean", idx, feat)

    def test_invalid_idx_minus1_zero_fill(self):
        # ② 无效 idx=-1 零填充（with_xyz=False; 零块恰落 -1 槽位, OD-11 检出力锚定）
        g = torch.Generator().manual_seed(13)
        feat = torch.randn(10, 7, generator=g).contiguous()
        idx = _make_idx(3, 3, 6, 10, "sentinel")
        self.assertTrue(bool((idx == -1).any()), "case must contain -1 sentinel")
        out = self._check("minus1_zero_fill", idx, feat)
        slots = idx == -1
        self.assertTrue(bool((out[slots] == 0).all()), "-1 slots must be zero-filled")
        self.assertTrue(bool((out[~slots].abs().sum(-1) > 0).all()),
                        "valid slots must stay non-zero (zero-block placement precise)")

    def test_out_of_range_idx_ge_n_silent_zero(self):
        # ③ idx>=n 越界防御置零 + idx<=-2 防御域（T2 §g R2 裁决: 静默置零安全超集,
        #    不报错、不越界读; with_xyz 双载体核对坐标段/特征段同时置零）
        feat = torch.randn(8, 3, generator=torch.Generator().manual_seed(14)).contiguous()
        xyz = torch.randn(8, 3, generator=torch.Generator().manual_seed(15)).contiguous()
        new_xyz = torch.randn(2, 3, generator=torch.Generator().manual_seed(16)).contiguous()
        idx = torch.tensor([[0, 8, 3, 11, -2, 5, 8, 7],
                            [7, 6, 9, 2, 1, 10, 4, 3]], dtype=torch.int64)
        self.assertTrue(bool(((idx >= 8) | (idx <= -2)).any()), "case must contain out-of-range idx")
        self._check("oob_ge_n_silent_zero_with_xyz", idx, feat, xyz, new_xyz, with_xyz=True)
        self._check("oob_ge_n_silent_zero_gather_only", idx, feat)

    def test_with_xyz_direction_and_mask(self):
        # ④ with_xyz=True 相对坐标方向（邻居−中心, 字面量符号钉死）+ mask
        #    （混入 idx=-1: 坐标分量与特征分量均须为零）; 通道序坐标前特征后
        feat = torch.arange(24, dtype=torch.float32).view(4, 6).contiguous()
        xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                            [0.0, 2.0, 0.0], [5.0, 5.0, 5.0]])
        new_xyz = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        idx = torch.tensor([[0, 1, 2, 3], [3, -1, 1, 0]], dtype=torch.int64)
        out = self._check("direction_mask_with_xyz", idx, feat, xyz, new_xyz, with_xyz=True)
        # 方向字面量（OD-19 手工独立推导）: xyz[0]-center(1,1,1) = (-1,-1,-1); 写反则符号翻转必炸
        self.assertTrue(torch.equal(out[0, 0, :3], torch.tensor([-1.0, -1.0, -1.0])),
                        f"direction must be neighbor-center, got {out[0, 0, :3]}")
        # 通道序: 特征段 == feat[idx]（坐标前 3 通道、特征后 c 通道）
        self.assertTrue(torch.equal(out[0, 0, 3:], feat[0]),
                        "channel order must be [coords(3) | feat(c)]")
        # mask: idx=-1 槽位坐标分量与特征分量均须为零
        self.assertTrue(bool((out[1, 1] == 0).all()),
                        "invalid slot: coord channels AND feat channels must be zero")
        # 相邻 valid 槽非零（检出力: 零块不外溢）
        self.assertGreater(float(out[1, 0].abs().sum()), 0.0, "valid neighbor slot must be non-zero")

    def test_repeated_idx_per_copy_identical(self):
        # ⑤ idx 重复（同一邻居被多次 gather, 输出逐副本一致; m=33 素数兼核 tile 尾核切分）
        g = torch.Generator().manual_seed(17)
        feat = torch.randn(50, 9, generator=g).contiguous()
        xyz = torch.randn(50, 3, generator=g).contiguous()
        new_xyz = torch.randn(33, 3, generator=g).contiguous()
        idx = _make_idx(6, 33, 17, 50, "clean")
        idx[:, ::3] = 7  # 重复 gather 同一邻居
        out = self._check("repeated_idx_gather_only", idx, feat)
        rep = out[:, ::3, :]  # 全部为 feat[7] 的副本
        self.assertTrue(bool((rep == rep[0:1]).all()),
                        "repeated gather copies must be identical (with_xyz=False)")
        out_w = self._check("repeated_idx_with_xyz", idx, feat, xyz, new_xyz, with_xyz=True)
        rep_w = out_w[:, ::3, :]  # 同中心下同邻居的副本（跨中心相对坐标不同属正常语义）
        for i in range(idx.shape[0]):
            self.assertTrue(bool((rep_w[i] == rep_w[i][0]).all()),
                            f"copies within center {i} must be identical (with_xyz=True)")

    def test_large_random_n10000_m2000_nsample32(self):
        # ⑥ 大规模随机: n=10000, m=2000, nsample=32, c=64, 随机混入无效 idx
        #    （-1 哨兵 + idx>=n 越界防御域）; with_xyz=True 与 gather-only 双路径
        g = torch.Generator().manual_seed(21)
        n, c, m, nsample = 10000, 64, 2000, 32
        feat = torch.randn(n, c, generator=g).contiguous()
        xyz = torch.randn(n, 3, generator=g).contiguous()
        new_xyz = torch.randn(m, 3, generator=g).contiguous()
        idx = torch.randint(0, n, (m, nsample), generator=g, dtype=torch.int64)
        r = torch.rand(m, nsample, generator=g)
        idx[r < 0.05] = -1                     # 随机 -1 哨兵（约 5%）
        idx[(r >= 0.05) & (r < 0.06)] = n + 5  # 随机 idx>=n 越界（约 1%, 防御置零域）
        self._check("large_n10000_m2000_ns32_c64_with_xyz", idx, feat, xyz, new_xyz, with_xyz=True)
        self._check("large_n10000_m2000_ns32_c64_gather_only", idx, feat)

    def test_large_random_n10000_m2000_nsample16(self):
        # ⑥ nsample=16 变体（短 nsample tile 行切分路径）+ c=96 + int32 idx 直入
        g = torch.Generator().manual_seed(22)
        n, c, m, nsample = 12288, 96, 2048, 16
        feat = torch.randn(n, c, generator=g).contiguous()
        xyz = torch.randn(n, 3, generator=g).contiguous()
        new_xyz = torch.randn(m, 3, generator=g).contiguous()
        idx = torch.randint(0, n, (m, nsample), generator=g, dtype=torch.int64)
        r = torch.rand(m, nsample, generator=g)
        idx[r < 0.04] = -1
        idx[(r >= 0.04) & (r < 0.05)] = n + 1
        self._check("large_n12288_m2048_ns16_c96_int32", idx.to(torch.int32),
                    feat, xyz, new_xyz, with_xyz=True)

    def test_with_xyz_channel_count_and_idx_dtype(self):
        # ⑦ with_xyz False/True 双态通道数断言（c vs 3+c）+ idx dtype int32/int64 兼容
        #    （封装层 cast int32, 双 dtype 输出须逐位一致; 自分组 m==n 合法域）
        g = torch.Generator().manual_seed(23)
        n, c, m, nsample = 16, 5, 16, 4
        feat = torch.randn(n, c, generator=g).contiguous()
        xyz = torch.randn(n, 3, generator=g).contiguous()
        idx = _make_idx(7, m, nsample, n, "clean")
        out0 = self._check("dual_state_gather_only", idx, feat)
        out1 = self._check("dual_state_with_xyz", idx, feat, xyz, None, with_xyz=True)
        self.assertEqual(out0.shape[-1], c, "with_xyz=False must yield c channels")
        self.assertEqual(out1.shape[-1], 3 + c, "with_xyz=True must yield 3+c channels")
        o32 = self._check("dtype_int32", idx.to(torch.int32), feat, xyz, None, with_xyz=True)
        o64 = self._check("dtype_int64", idx.to(torch.int64), feat, xyz, None, with_xyz=True)
        self.assertTrue(torch.equal(o32, o64),
                        "int32/int64 idx outputs must be identical after wrapper cast")


if __name__ == "__main__":
    unittest.main()
