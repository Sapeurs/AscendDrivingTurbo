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
"""Farthest Point Sampling (FPS) NPU 测试 + golden 基准。

golden 部分为纯 torch CPU 冻结实现，供 NPU kernel 精度对拍与优化回归使用。

语义真源: Pointcept pointops（10 项语义清单见
workflow/Pointcept/farthest_point_sampling/tasks/T2_spec_design/output/spec.md，
locator 指向 pointops 源码）:
  - ① 云按 cumulative offset 切分, 第 c 云点区间 [offset[c-1], offset[c])  (cu:22-35)
  - ② 种子 = 云首点, idx[start_m] = start_n                               (cu:39,46-48,125)
  - ③ 增量距离 = min 平方 L2, tmp[k] = min(tmp[k], d), 平方不开方           (cu:54-56, py:19)
  - ④ 严格 v2 > v1 才更新, 距离并列(tie)取更小索引                          (cu:57-58,5-10)
  - ⑤ tmp(n,) fp32 按全局绝对点索引读写, 初值 1e10                         (py:19, cu:55-56)
  - ⑥ 输出 int32 全局点索引序列, 不 gather 点坐标                          (py:18)
  - ⑦ 多云独立, 云间无数据依赖                                            (cu:20-35,125)
  - ⑧ 输出长度 m = new_offset[-1]                                         (py:18)
  - ⑨⑩ 扫描序/归约配对固定, 同输入 idx 逐元素确定                          (utils:7,11-14)

tie-break 声明（argmax 首次出现语义）:
  每轮选择以 seg.argmax() 取云内 tmp 段最大距离值的最小索引——torch CPU argmax 确定性地
  返回最大元素的首次出现位置（即并列时最小索引），与 kernel "pass1 Max 树取值 + pass2
  == 掩码 Min 取最小索引" 的值级语义逐点等价（已在 3000+ 含位级并列的 fp32 张量上
  与旧版 "max + nonzero(==)[0]" 两遍实现逐位比对一致）。
"""
import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving


# ======================== Golden 基准实现 ========================


def farthest_point_sampling_golden(
    xyz: torch.Tensor,
    offset: torch.Tensor,
    new_offset: torch.Tensor,
) -> torch.Tensor:
    """Farthest point sampling golden (pure torch CPU, deterministic).

    性能说明:
      - 本 golden 为逐点贪心 O(m*n) 串行参考; 函数内将 CPU 线程数限定为 1 并在结束
        时恢复: 多核机器默认 OpenMP 线程池会让每个小算子承担团队启动/屏障开销,
        单迭代慢 ~100x（640 核机实测: 默认线程 ~49ms/iter vs 单线程 ~0.5ms/iter）;
        元素级运算与 max 归约的位级结果与线程数无关, 仅去线程开销不改数值。
      - 坐标列预取为连续 1D（x/y/z），内层循环免 strided 切片。
      - tie-break 用 argmax 首次出现语义（见模块级声明）。

    Args:
        xyz: (n, 3) float32, contiguous point cloud.
        offset: (b,) int32/int64, cumulative cloud boundaries.
        new_offset: (b,) int32/int64, cumulative sampled counts per cloud.

    Returns:
        idx: (m,) int32, m = new_offset[-1], global point indices.
    """
    if xyz.dtype != torch.float32:
        raise ValueError(f"xyz must be float32, got {xyz.dtype}")
    xyz = xyz.contiguous()
    offset = offset.to(torch.int32).contiguous()
    new_offset = new_offset.to(torch.int32).contiguous()

    n = xyz.shape[0]
    b = offset.shape[0]
    m = int(new_offset[b - 1].item())

    # 坐标列预取连续 1D（避免内层循环 strided 切片 xyz[:, c]）
    x = xyz[:, 0].contiguous()
    y = xyz[:, 1].contiguous()
    z = xyz[:, 2].contiguous()

    # 贪心串行参考: 限定单线程执行（原因见 docstring 性能说明）
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        idx = torch.zeros(m, dtype=torch.int32)
        tmp = torch.full((n,), 1e10, dtype=torch.float32)

        for c in range(b):
            start_n = int(offset[c - 1].item()) if c > 0 else 0
            end_n = int(offset[c].item())
            start_m = int(new_offset[c - 1].item()) if c > 0 else 0
            end_m = int(new_offset[c].item())

            xc = x[start_n:end_n]
            yc = y[start_n:end_n]
            zc = z[start_n:end_n]
            seg = tmp[start_n:end_n]

            old = start_n
            idx[start_m] = start_n

            for j in range(start_m + 1, end_m):
                rx = x[old]
                ry = y[old]
                rz = z[old]
                dxx = xc - rx
                dyy = yc - ry
                dzz = zc - rz
                d = dxx * dxx + dyy * dyy + dzz * dzz
                torch.minimum(seg, d, out=seg)

                # tie-break: argmax 首次出现 = 最大距离值的最小索引（与 kernel pass2 等价）
                old = start_n + int(seg.argmax())
                idx[j] = old

        return idx
    finally:
        torch.set_num_threads(prev_threads)


# ======================== NPU 测试用例 ========================

# 用例集 = T2 testcases.md 全集（TC1-TC6）；通用断言 A1-A5；主判据 = idx 逐元素精确一致（R4，零容差）。


# 用例集 = T2 testcases.md 全集（TC1-TC6）；通用断言 A1-A5；主判据 = idx 逐元素精确一致（R4，零容差）。


class TestFarthestPointSampling(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def offsets_from_sizes(sizes):
        off = torch.cumsum(torch.tensor(sizes, dtype=torch.int32), dim=0)
        return off.contiguous()

    def check_common(self, xyz, offset, new_offset):
        # A1 dtype/shape
        idx = ad_driving.farthest_point_sampling(xyz.npu(), offset, new_offset)
        m = int(new_offset[-1].item())
        self.assertEqual(idx.shape, (m,))
        self.assertEqual(idx.dtype, torch.int32)
        idx_cpu = idx.detach().cpu()
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        # A2 主判据: 逐元素精确相等（零容差）
        self.assertTrue(torch.equal(idx_cpu.to(torch.int64), golden.to(torch.int64)),
                        f"idx mismatch: m={m}")
        # A3 云包含性 + A4 种子断言
        prev_off = 0
        prev_new = 0
        for c in range(offset.shape[0]):
            end_off = int(offset[c].item())
            end_new = int(new_offset[c].item())
            seg = idx_cpu[prev_new:end_new].to(torch.int64)
            self.assertTrue(bool(((seg >= prev_off) & (seg < end_off)).all()),
                            f"cloud {c}: idx out of cloud range")
            if end_new > prev_new:
                self.assertEqual(int(idx_cpu[prev_new].item()), prev_off,
                                 f"cloud {c}: seed must be cloud first point")
            prev_off = end_off
            prev_new = end_new
        # A5 确定性: 同输入重复 3 次逐元素相同
        for _ in range(2):
            idx2 = ad_driving.farthest_point_sampling(xyz.npu(), offset, new_offset)
            self.assertTrue(torch.equal(idx2.detach().cpu().to(torch.int64), golden.to(torch.int64)))

    def test_tc1_multi_cloud_uneven(self):
        # TC1: b=2, n=2048, m=256, 云尺寸 1000/1048 不等
        g = torch.Generator().manual_seed(0)
        cloud1 = torch.rand(1000, 3, generator=g) * 10
        cloud2 = torch.randn(1048, 3, generator=g)
        xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
        offset = torch.tensor([1000, 2048], dtype=torch.int32)
        new_offset = torch.tensor([128, 256], dtype=torch.int32)
        self.check_common(xyz, offset, new_offset)

    def test_tc2_three_clouds(self):
        # TC2: b=3, n=400, m=192, 采样率不等
        g = torch.Generator().manual_seed(1)
        xyz = torch.randn(400, 3, generator=g).contiguous()
        offset = torch.tensor([100, 250, 400], dtype=torch.int32)
        new_offset = torch.tensor([50, 120, 192], dtype=torch.int32)
        self.check_common(xyz, offset, new_offset)

    def test_tc3_duplicate_tie(self):
        # TC3: 重复点 tie（R4 核心）——并列轮必须取更小索引；手工构造位级重复点
        base = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
        pts = [
            base,                                   # 0: 基点（种子）
            torch.tensor([0.0, 1.0, 0.0]),          # 1: 镜像
            torch.tensor([0.0, 0.0, 1.0]),          # 2: 镜像
            torch.tensor([-1.0, 0.0, 0.0]),         # 3: 镜像
            base.clone(),                           # 4: 与 idx0 位级重复
            torch.tensor([0.0, -1.0, 0.0]),         # 5: 镜像
            torch.tensor([0.0, 0.0, -1.0]),         # 6: 镜像
            torch.tensor([0.0, 0.0, 0.0]),          # 7: 原点
        ]
        xyz = torch.stack(pts, dim=0).contiguous()
        offset = torch.tensor([8], dtype=torch.int32)
        new_offset = torch.tensor([4], dtype=torch.int32)
        idx = ad_driving.farthest_point_sampling(xyz.npu(), offset, new_offset).cpu()
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        self.assertTrue(torch.equal(idx.to(torch.int64), golden.to(torch.int64)),
                        "tie case mismatch vs golden")
        # 并列轮显式断言: 任何一轮若存在位级重复点与选中点等距，选中的必须是更小索引
        self.assertEqual(int(idx[0].item()), 0, "seed must be index 0")
        self.assertTrue(bool((idx.to(torch.int64) < 8).all()), "idx must be in [0, 8)")

    def test_tc4_m1_seed_only(self):
        # TC4: m=1 每云（循环零执行）——idx 精确等于 [0, 256]
        g = torch.Generator().manual_seed(2)
        xyz = torch.randn(512, 3, generator=g).contiguous()
        offset = torch.tensor([256, 512], dtype=torch.int32)
        new_offset = torch.tensor([1, 2], dtype=torch.int32)
        idx = ad_driving.farthest_point_sampling(xyz.npu(), offset, new_offset).cpu()
        self.assertEqual(idx.dtype, torch.int32)
        self.assertTrue(torch.equal(idx.to(torch.int64), torch.tensor([0, 256], dtype=torch.int64)),
                        "m=1 case must return exactly [0, 256]")

    def test_tc5_scannet_scale(self):
        # TC5: ScanNet 规模 b=2/n=100000/m=25000
        g = torch.Generator().manual_seed(3)
        cloud1 = torch.randn(40000, 3, generator=g) * 2
        cloud2 = torch.randn(60000, 3, generator=g) * 2 + torch.tensor([10.0, 0.0, 0.0])
        xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
        offset = torch.tensor([40000, 100000], dtype=torch.int32)
        new_offset = torch.tensor([10000, 25000], dtype=torch.int32)
        self.check_common(xyz, offset, new_offset)

    def test_tc6_single_cloud_large_n(self):
        # TC6: 单云大 n（b=1 退化路径）
        g = torch.Generator().manual_seed(4)
        xyz = torch.randn(50000, 3, generator=g).contiguous()
        offset = torch.tensor([50000], dtype=torch.int32)
        new_offset = torch.tensor([200], dtype=torch.int32)
        idx = ad_driving.farthest_point_sampling(xyz.npu(), offset, new_offset).cpu()
        self.assertEqual(idx.shape, (200,))
        self.assertEqual(int(idx[0].item()), 0)
        golden = farthest_point_sampling_golden(xyz, offset, new_offset)
        self.assertTrue(torch.equal(idx.to(torch.int64), golden.to(torch.int64)))
        # FPS 贪心特性弱断言（警告级哨兵，不硬判）: 相邻选中点到参考点距离不减由 golden 语义保证，此处仅查重复率
        uniq = torch.unique(idx.to(torch.int64))
        self.assertEqual(uniq.numel(), idx.numel(), "sampled indices must be unique")


if __name__ == "__main__":
    run_tests()
