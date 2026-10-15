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
"""FurthestSampling (v2 入口) NPU 测试：对拍 golden + v1/v2 双入口等价验证。

v2 语义锚（与 v1 为同一 NPU 算子, 仅命名/调用形态差异, 见
workflow/FPS算子对比与迁移建议.md §4.1 "一份实现 + 双命名绑定"）:
  - pointops2 FurthestSampling 类:  libs/pointops2/functions/pointops.py L16-L34
  - pointops2 模块级别名:           同文件 L34 (furthestsampling = FurthestSampling.apply)
  - 调用方 Divide2Patch:            同文件 L1004-L1021 (m_i = n_i // downsample_scale)

golden 复用声明: 本文件不复制不改 golden, 直接 import 同目录
test_farthest_point_sampling.farthest_point_sampling_golden（CPU 确定性,
10 项语义 + 显式 tie-break: 值级取最大 + 位级相等掩码取最小索引）。

用例集 TC-v2-1 ~ TC-v2-7; 每用例主判据 = torch.equal(idx, golden)（int64 口径, 零容差）。
"""
import os
import sys

import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops import FurthestSampling, furthestsampling

# 同目录 golden 复用（⛔ 不复制不改; pytest prepend 模式下 tests/torch 已入 sys.path, 此处双保险）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_farthest_point_sampling import farthest_point_sampling_golden  # noqa: E402


# 用例集 = card TC-v2-1~TC-v2-7 全集; 主判据 = idx 与 golden 逐元素精确一致（int64 口径, 零容差）。


def divide2patch_new_offset(offset: torch.Tensor, downsample_scale: int) -> torch.Tensor:
    """复刻 pointops2 Divide2Patch (pointops.py L1006-L1013) 的 CPU 侧 new_offset 构造:
    m_i = n_i // downsample_scale, 累积输出。"""
    off_list = [int(x) for x in offset.cpu().tolist()]
    new_list = [off_list[0] // downsample_scale]
    count = new_list[0]
    for i in range(1, len(off_list)):
        count += (off_list[i] - off_list[i - 1]) // downsample_scale
        new_list.append(count)
    return torch.tensor(new_list, dtype=torch.int32)


class TestFurthestSampling(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def offsets_from_sizes(sizes):
        return torch.cumsum(torch.tensor(sizes, dtype=torch.int32), dim=0).contiguous()

    def assert_matches_golden(self, idx, xyz, offset, new_offset, tag):
        """通用断言: dtype/shape/golden 逐元素相等（int64 口径）/种子=云首点/唯一性。"""
        m = int(new_offset[-1].item())
        self.assertEqual(idx.dtype, torch.int32, f"{tag}: dtype must be int32")
        self.assertEqual(idx.shape, (m,), f"{tag}: shape must be ({m},)")
        idx_cpu = idx.detach().cpu()
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        self.assertTrue(torch.equal(idx_cpu.to(torch.int64), golden.to(torch.int64)),
                        f"{tag}: idx mismatch vs golden")
        prev_off = 0
        prev_new = 0
        for c in range(offset.shape[0]):
            end_off = int(offset[c].item())
            end_new = int(new_offset[c].item())
            if end_new > prev_new:
                self.assertEqual(int(idx_cpu[prev_new].item()), prev_off,
                                 f"{tag}: cloud {c} seed must be first point")
            prev_off = end_off
            prev_new = end_new
        uniq = torch.unique(idx_cpu.to(torch.int64))
        self.assertEqual(uniq.numel(), idx_cpu.numel(), f"{tag}: sampled indices must be unique")

    def test_v2_1_multi_cloud_uneven(self):
        # TC-v2-1: 多云不均 b=3, 尺寸 97/233/512, 采样率不等 40/55/120
        g = torch.Generator().manual_seed(0)
        c1 = torch.rand(97, 3, generator=g) * 5
        c2 = torch.randn(233, 3, generator=g)
        c3 = torch.randn(512, 3, generator=g) * 2 + torch.tensor([8.0, 0.0, 0.0])
        xyz = torch.cat([c1, c2, c3], dim=0).contiguous()
        offset = torch.tensor([97, 330, 842], dtype=torch.int32)
        new_offset = torch.tensor([40, 95, 215], dtype=torch.int32)
        idx = furthestsampling(xyz.npu(), offset, new_offset)
        self.assert_matches_golden(idx, xyz, offset, new_offset, "TC-v2-1")

    def test_v2_2_duplicate_tie(self):
        # TC-v2-2: tie 重复坐标——位级重复点与选中点等距时必须取更小索引（确定性 tie-break）
        pts = [
            torch.tensor([0.0, 0.0, 0.0]),  # 0: 种子
            torch.tensor([1.0, 0.0, 0.0]),  # 1: 距种子 1（最大值并列成员, 与 2 位级重复）
            torch.tensor([1.0, 0.0, 0.0]),  # 2: 位级重复
            torch.tensor([-1.0, 0.0, 0.0]), # 3: 第二轮唯一最大 (d²=4)
            torch.tensor([0.0, 1.0, 0.0]),  # 4: 距种子 1
            torch.tensor([0.0, 0.0, 1.0]),  # 5: 距种子 1
        ]
        xyz = torch.stack(pts, dim=0).contiguous()
        offset = torch.tensor([6], dtype=torch.int32)
        new_offset = torch.tensor([3], dtype=torch.int32)
        idx = furthestsampling(xyz.npu(), offset, new_offset).cpu()
        self.assert_matches_golden(idx, xyz, offset, new_offset, "TC-v2-2")
        # 显式 tie-break 断言: 第一并列轮必须在位级重复点对 (1,2) 中取更小索引 1
        self.assertEqual(int(idx[1].item()), 1,
                         f"tie round must pick smaller index of duplicate pair, got {idx.tolist()}")

    def test_v2_3_m1_seed_only(self):
        # TC-v2-3: m=1 种子用例 (new_offset=[1], 循环零执行)——idx 精确等于 [0]
        g = torch.Generator().manual_seed(2)
        xyz = torch.randn(128, 3, generator=g).contiguous()
        offset = torch.tensor([128], dtype=torch.int32)
        new_offset = torch.tensor([1], dtype=torch.int32)
        idx = furthestsampling(xyz.npu(), offset, new_offset).cpu()
        self.assertEqual(idx.dtype, torch.int32)
        self.assertTrue(torch.equal(idx.to(torch.int64), torch.tensor([0], dtype=torch.int64)),
                        "m=1 case must return exactly [0]")
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        self.assertTrue(torch.equal(idx.to(torch.int64), golden.to(torch.int64)),
                        "TC-v2-3: idx mismatch vs golden")

    def test_v2_4_scannet_scale(self):
        # TC-v2-4: ScanNet 尺度 b=2/n=100000; m 取 1600 控制 golden 串行复杂度（timeout 内）
        g = torch.Generator().manual_seed(3)
        c1 = torch.randn(40000, 3, generator=g) * 2
        c2 = torch.randn(60000, 3, generator=g) * 2 + torch.tensor([10.0, 0.0, 0.0])
        xyz = torch.cat([c1, c2], dim=0).contiguous()
        offset = torch.tensor([40000, 100000], dtype=torch.int32)
        new_offset = torch.tensor([800, 1600], dtype=torch.int32)
        idx = furthestsampling(xyz.npu(), offset, new_offset)
        self.assert_matches_golden(idx, xyz, offset, new_offset, "TC-v2-4")

    def test_v2_5_v1_equals_v2(self):
        # TC-v2-5: v1≡v2 等价——同一输入两入口输出 torch.equal, 且均与 golden 一致
        g = torch.Generator().manual_seed(5)
        xyz = torch.cat([torch.randn(500, 3, generator=g),
                         torch.randn(700, 3, generator=g) * 3,
                         torch.randn(800, 3, generator=g) + 5.0], dim=0).contiguous()
        offset = torch.tensor([500, 1200, 2000], dtype=torch.int32)
        new_offset = torch.tensor([150, 320, 500], dtype=torch.int32)
        xyz_npu = xyz.npu()
        idx_v1 = ad_driving.farthest_point_sampling(xyz_npu, offset, new_offset)
        idx_v2 = furthestsampling(xyz_npu, offset, new_offset)
        self.assertTrue(torch.equal(idx_v1.to(torch.int64), idx_v2.to(torch.int64)),
                        "v1 and v2 entries must produce torch.equal output")
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        self.assertTrue(torch.equal(idx_v1.detach().cpu().to(torch.int64), golden.to(torch.int64)),
                        "TC-v2-5: v1 mismatch vs golden")
        self.assertTrue(torch.equal(idx_v2.detach().cpu().to(torch.int64), golden.to(torch.int64)),
                        "TC-v2-5: v2 mismatch vs golden")
        # 确定性: v2 重复调用逐元素相同
        for _ in range(2):
            idx_v2_again = furthestsampling(xyz.npu(), offset, new_offset)
            self.assertTrue(torch.equal(idx_v2_again.to(torch.int64), idx_v2.to(torch.int64)),
                            "v2 repeated calls must be deterministic")

    def test_v2_6_class_form(self):
        # TC-v2-6: 类形态可用——FurthestSampling.apply(xyz, offset, new_offset) 与函数式/golden 一致
        g = torch.Generator().manual_seed(6)
        xyz = torch.cat([torch.rand(300, 3, generator=g) * 4,
                         torch.randn(456, 3, generator=g)], dim=0).contiguous()
        offset = torch.tensor([300, 756], dtype=torch.int32)
        new_offset = torch.tensor([100, 240], dtype=torch.int32)
        xyz_npu = xyz.npu()
        idx_cls = FurthestSampling.apply(xyz_npu, offset, new_offset)
        idx_fn = furthestsampling(xyz_npu, offset, new_offset)
        self.assertTrue(torch.equal(idx_cls.to(torch.int64), idx_fn.to(torch.int64)),
                        "class-form FurthestSampling.apply must equal functional form")
        self.assert_matches_golden(idx_cls, xyz, offset, new_offset, "TC-v2-6")

    def test_v2_7a_divide2patch_scale4(self):
        # TC-v2-7a: Divide2Patch 场景 shape——m_i = n_i // scale（scale=4, 3 云: 5/7/2, m_total=14）
        g = torch.Generator().manual_seed(7)
        xyz = torch.cat([torch.rand(20, 3, generator=g),
                         torch.randn(31, 3, generator=g),
                         torch.randn(9, 3, generator=g) * 0.5], dim=0).contiguous()
        offset = torch.tensor([20, 51, 60], dtype=torch.int32)
        scale = 4
        new_offset = divide2patch_new_offset(offset, scale)
        self.assertTrue(torch.equal(new_offset, torch.tensor([5, 12, 14], dtype=torch.int32)),
                        f"TC-v2-7a: new_offset must be [5,12,14], got {new_offset.tolist()}")
        idx = furthestsampling(xyz.npu(), offset, new_offset)
        self.assert_matches_golden(idx, xyz, offset, new_offset, "TC-v2-7a")
        # Divide2Patch 下游用法: idx.long() 收集新点云, shape (m, 3)
        new_xyz = xyz.npu()[idx.long()]
        self.assertEqual(tuple(new_xyz.shape), (14, 3), "Divide2Patch gather must yield (m, 3)")

    def test_v2_7b_divide2patch_scale8(self):
        # TC-v2-7b: Divide2Patch 场景 shape——m_i = n_i // scale（scale=8, 2 云: 8/12, m_total=20）
        g = torch.Generator().manual_seed(8)
        xyz = torch.cat([torch.randn(64, 3, generator=g),
                         torch.randn(100, 3, generator=g) * 2 + 3.0], dim=0).contiguous()
        offset = torch.tensor([64, 164], dtype=torch.int32)
        scale = 8
        new_offset = divide2patch_new_offset(offset, scale)
        self.assertTrue(torch.equal(new_offset, torch.tensor([8, 20], dtype=torch.int32)),
                        f"TC-v2-7b: new_offset must be [8,20], got {new_offset.tolist()}")
        idx = furthestsampling(xyz.npu(), offset, new_offset)
        self.assert_matches_golden(idx, xyz, offset, new_offset, "TC-v2-7b")
        new_xyz = xyz.npu()[idx.long()]
        self.assertEqual(tuple(new_xyz.shape), (20, 3), "Divide2Patch gather must yield (m, 3)")


if __name__ == "__main__":
    run_tests()
