import torch
import torch.nn.functional as F
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving

# 精度说明：max 为纯选择操作（无算术累加），NPU 自定义算子结果与 CPU golden
# 逐位一致（原工程 BITWISE-EQUAL 验证全绿），故使用 torch.equal 精确对拍。
# 白名单（ad_driving.ops.max_pool2d._RELEASED_CONFIGS）只放行 (7,7,1,1)，
# 本文件的 NPU 直测用例均落在白名单内；白名单外配置单独走回退路径测试。

# 直调用例：(N,C,H,W)，kernel 恒为 (7,7)、stride=1（白名单路径）
TEST_CASES = [
    (1, 1, 7, 7),       # 最小窗口：单次 7x7
    (1, 1, 8, 9),       # 小图：滑窗数个
    (1, 1, 16, 16),     # 配合「全负值」输入策略
    (1, 1, 33, 37),     # 宽度非 8 对齐（32B 边界）
    (2, 3, 20, 30),     # 多通道多 batch
    (34, 8, 48, 48),    # 多通道大 batch（原工程 34 通道回归点）
    (4, 1, 1606, 1006), # 目标业务 shape（pad 后送入）
]

# 端到端 lmax/lmin 用例：(N,C,H,W)，kernel=7、pad=3（输出与输入同 H/W）
# 注意 case_idx=100+idx 的输入策略：idx=3 → 全负值（验证 replicate 边界非零填充，
# 即边界 lmax 不被抬到 0），idx=4 → 重复整数值（迁移自原工程 test_local_minmax_pool.py）
LMAX_CASES = [
    (2, 1, 64, 64),      # 小图
    (2, 3, 256, 320),    # 多通道
    (4, 1, 1600, 1000),  # 目标业务 shape
    (1, 1, 1, 1),        # 最小退化图：pad 后恰好单窗口（全负值策略）
    (2, 3, 9, 13),       # 非对齐小图（重复整数值策略）
    (2, 3, 7, 7),        # 原图恰为 kernel 尺寸
]

# 回退路径用例：白名单外的 (kh,kw)（应与 torch F.max_pool2d 完全一致）
FALLBACK_CASES = [
    ((1, 2, 33, 37), (3, 3)),
    ((1, 2, 33, 37), (5, 5)),
    ((1, 2, 33, 37), (3, 5)),
    ((1, 2, 33, 37), (5, 3)),
    ((2, 1, 64, 64), (7, 3)),
]

# lmax 回退路径用例：(shape, kernel_size)：kernel_size≠7 时 npu_lmax 内部回退 torch
# （对齐原工程 st 用例 "lmax k=5 2x1x256x256, pad=2"）
LMAX_FALLBACK_CASES = [
    ((2, 1, 256, 256), 5),
]


class TestMaxPool2d(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def make_input(shape, case_idx):
        """三种输入策略：randn / 全负值 / 重复整数值。

        - 全负值：验证 kernel 未用 0 做初值（max 初值错误会输出 0）
        - 重复整数值：验证滑窗取 max 的稳定性（重复极值不依赖选取顺序）
        """
        gen = torch.Generator(device="cpu").manual_seed(TestMaxPool2d.seed + case_idx)
        if case_idx % 5 == 3:
            return -torch.rand(shape, generator=gen, dtype=torch.float32) - 1e-3
        if case_idx % 5 == 4:
            return torch.randint(-3, 4, shape, generator=gen).to(torch.float32)
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    @staticmethod
    def golden_max_pool2d(x_cpu, kh, kw):
        return F.max_pool2d(x_cpu, kernel_size=(kh, kw), stride=(1, 1), padding=0)

    def check_bitwise_equal(self, actual, expected, msg):
        passed = torch.equal(actual, expected)
        if not passed:
            diff = (actual - expected).abs()
            max_diff = diff.max().item()
            n_diff = (diff > 0).sum().item()
            self.assertTrue(
                passed,
                f"{msg}: result mismatch. max_abs_diff={max_diff:.6e}, "
                f"num_diff={n_diff}/{actual.numel()}, "
                f"nan_in_actual={bool(torch.isnan(actual).any())}, "
                f"inf_in_actual={bool(torch.isinf(actual).any())}"
            )

    @staticmethod
    def print_case_result(test_name, shape, kernel, max_diff):
        print(f"[{test_name}] shape={shape}, kernel={kernel}: PASS (max_abs_diff={max_diff:.6e})")

    def test_npu_max_pool2d_fp32(self):
        """白名单路径：NPU 自定义算子 vs CPU golden，逐位一致。"""
        for idx, shape in enumerate(TEST_CASES):
            x_cpu = self.make_input(shape, idx)
            golden = self.golden_max_pool2d(x_cpu, 7, 7)
            y = ad_driving.npu_max_pool2d(x_cpu.npu(), 7, 7, 1, 1)
            torch.npu.synchronize()
            self.assertEqual(tuple(y.shape), (shape[0], shape[1], shape[2] - 6, shape[3] - 6))
            self.assertEqual(y.dtype, torch.float32)
            y_cpu = y.detach().cpu()
            self.check_bitwise_equal(y_cpu, golden, f"shape={shape}, kernel=(7,7)")
            self.print_case_result(
                "test_npu_max_pool2d_fp32", shape, (7, 7),
                (y_cpu - golden).abs().max().item())

    def test_npu_lmax_lmin(self):
        """端到端 lmax/lmin：replicate-pad(3) + 7x7 max，输出与输入同 H/W。

        golden 取 CPU 侧 F.pad(replicate) + F.max_pool2d；
        lmin 语义为 -lmax(-x)，同时与 F.max_pool2d(-x) 取负交叉验证。
        """
        for idx, shape in enumerate(LMAX_CASES):
            x_cpu = self.make_input(shape, 100 + idx)
            padded_cpu = F.pad(x_cpu, (3, 3, 3, 3), mode="replicate")
            golden_lmax = F.max_pool2d(padded_cpu, kernel_size=(7, 7), stride=(1, 1), padding=0)
            golden_lmin = -F.max_pool2d(-padded_cpu, kernel_size=(7, 7), stride=(1, 1), padding=0)

            lmax = ad_driving.npu_lmax(x_cpu.npu(), kernel_size=7)
            lmin = ad_driving.npu_lmin(x_cpu.npu(), kernel_size=7)
            torch.npu.synchronize()
            self.assertEqual(tuple(lmax.shape), shape)
            self.assertEqual(tuple(lmin.shape), shape)
            lmax_cpu = lmax.detach().cpu()
            lmin_cpu = lmin.detach().cpu()
            self.check_bitwise_equal(lmax_cpu, golden_lmax, f"lmax shape={shape}")
            self.check_bitwise_equal(lmin_cpu, golden_lmin, f"lmin shape={shape}")
            self.print_case_result(
                "test_npu_lmax_lmin", shape, (7, 7), (lmax_cpu - golden_lmax).abs().max().item())

    def test_npu_lmax_fallback(self):
        """lmax 回退路径：kernel_size 非 7 时内部回退 torch，结果与 golden 一致。"""
        for idx, (shape, k) in enumerate(LMAX_FALLBACK_CASES):
            x_cpu = self.make_input(shape, 300 + idx)
            golden = F.max_pool2d(
                F.pad(x_cpu, (k // 2,) * 4, mode="replicate"),
                kernel_size=(k, k), stride=(1, 1), padding=0)
            lmax = ad_driving.npu_lmax(x_cpu.npu(), kernel_size=k)
            torch.npu.synchronize()
            self.assertEqual(tuple(lmax.shape), shape)
            lmax_cpu = lmax.detach().cpu()
            self.check_bitwise_equal(lmax_cpu, golden, f"lmax fallback shape={shape}, k={k}")
            self.print_case_result(
                "test_npu_lmax_fallback", shape, (k, k),
                (lmax_cpu - golden).abs().max().item())

    def test_npu_lmax_lmin_properties(self):
        """性质测试（迁移自原工程 test_local_minmax_pool.py）：
        1. lmin <= lab <= lmax：replicate padding 下中心像素必在窗口内；
        2. 整幅图加常数 c，lmax/lmin 精确平移 c（max 为纯选择操作）；
        3. npu_local_max_min 组合接口与 npu_lmax/npu_lmin 分别调用结果一致。
        """
        shape = (2, 2, 40, 37)
        x_cpu = self.make_input(shape, 400)
        x = x_cpu.npu()

        lmax, lmin = ad_driving.npu_local_max_min(x)
        torch.npu.synchronize()
        lmax_cpu = lmax.detach().cpu()
        lmin_cpu = lmin.detach().cpu()
        self.assertTrue(torch.all(lmin_cpu <= x_cpu), "lmin <= lab violated")
        self.assertTrue(torch.all(x_cpu <= lmax_cpu), "lab <= lmax violated")

        c = 3.5
        lmax2, lmin2 = ad_driving.npu_local_max_min((x_cpu + c).npu())
        torch.npu.synchronize()
        self.check_bitwise_equal(lmax2.detach().cpu(), lmax_cpu + c, "lmax monotone shift")
        self.check_bitwise_equal(lmin2.detach().cpu(), lmin_cpu + c, "lmin monotone shift")

        lmax3 = ad_driving.npu_lmax(x)
        lmin3 = ad_driving.npu_lmin(x)
        torch.npu.synchronize()
        self.assertTrue(torch.equal(lmax3.detach().cpu(), lmax_cpu),
                        "npu_local_max_min vs npu_lmax mismatch")
        self.assertTrue(torch.equal(lmin3.detach().cpu(), lmin_cpu),
                        "npu_local_max_min vs npu_lmin mismatch")

    def test_npu_max_pool2d_fallback(self):
        """回退路径：白名单外配置应路由到 torch F.max_pool2d，结果一致。"""
        for idx, (shape, kernel) in enumerate(FALLBACK_CASES):
            x_cpu = self.make_input(shape, 200 + idx)
            golden = F.max_pool2d(x_cpu, kernel_size=kernel, stride=(1, 1), padding=0)
            y = ad_driving.npu_max_pool2d(x_cpu.npu(), kernel[0], kernel[1], 1, 1)
            torch.npu.synchronize()
            y_cpu = y.detach().cpu()
            self.check_bitwise_equal(y_cpu, golden, f"fallback shape={shape}, kernel={kernel}")
            self.print_case_result(
                "test_npu_max_pool2d_fallback", shape, kernel, (y_cpu - golden).abs().max().item())

    def test_npu_max_pool2d_input_validation(self):
        """入参校验：非 fp32 / 非 4D 应在 python 层拒绝。"""
        x = torch.randn(2, 3, 16, 16)
        with self.assertRaises(TypeError):
            ad_driving.npu_max_pool2d(x.half().npu(), 7, 7, 1, 1)
        with self.assertRaises(ValueError):
            ad_driving.npu_max_pool2d(torch.randn(16, 16).npu(), 7, 7, 1, 1)


if __name__ == "__main__":
    run_tests()
