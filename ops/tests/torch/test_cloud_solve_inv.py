import torch
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops.cloud_solve_inv import CloudSolveInv


# 精度常量（来源：cann-cloud-turbo test_cloud_solve_inv，fp16 中间计算提升至 fp32）
FP32_RTOL = 1e-3
FP32_ATOL = 1e-4
FP16_RTOL = 0.02
FP16_ATOL = 0.01

TEST_SHAPES = [
    # --- 单矩阵：覆盖 2x2/3x3 快速路径 → Gauss-Jordan 路径 ---
    (2, 2),              # 2x2 硬编码快速路径
    (3, 3),              # 3x3 硬编码快速路径
    (4, 4),              # 大矩阵路径起点（N=4 边界）
    (8, 8),              # 中等 N Gauss-Jordan
    (32, 32),            # 大 N Gauss-Jordan

    # --- 小 batch：batch 调度 + kernel 路径覆盖 ---
    (1, 4, 4),           # batch=1 边界
    (4, 3, 3),           # 小 batch + 小矩阵路径
    (8, 4, 4),           # 小 batch + 大矩阵路径

    # --- 大 batch 小 N：UB 多轮循环 ---
    (10240, 2, 2),       # 大 batch + 小矩阵
    (10240, 4, 4),       # UB 修复回归点

    # --- 大 batch 大 N：性能极限 ---
    (10, 32, 32),        # 中 batch + 大 N
    (1024, 64, 64),      # 大 batch + 大 N

    # --- 高维：维度展平 ---
    (2, 3, 4, 4),           # 4D
    (1024, 4, 4, 5, 5),    # 5D 大 batch
    (1280, 3, 3, 4, 6, 6), # 6D 大 batch
]


class TestCloudSolveInv(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

        class MockCtx:
            def __init__(self, saved_tensors):
                self.saved_tensors = saved_tensors

        self.MockCtx = MockCtx
        self.shapes = TEST_SHAPES

    @staticmethod
    def generate_invertible_matrix(shape, dtype):
        # 对角占优保证可逆
        n = shape[-1]
        if len(shape) < 2 or shape[-2] != n:
            raise ValueError(
                f"矩阵求逆要求最后两维相等（方阵），got shape={shape} "
                f"(last two dims: {shape[-2]}x{shape[-1]})"
            )
        x = torch.rand(shape, dtype=torch.float32) * 0.5
        x = x + torch.eye(n) * (n + 8)
        return x.to(dtype)

    @staticmethod
    def golden_cloud_solve_inv(x):
        return torch.linalg.inv(x.to(torch.float64)).to(x.dtype)

    @golden_data_cache(__file__)
    def golden_cloud_solve_inv_grad(self, x, grad_out):
        # grad_x = -(y^T @ grad_out @ y^T), where y = inv(x)
        y = self.golden_cloud_solve_inv(x).to(torch.float64)
        grad_out = grad_out.to(torch.float64)
        grad_x = -torch.matmul(y.transpose(-1, -2) @ grad_out, y.transpose(-1, -2))
        return grad_x.to(x.dtype)

    def check_rtol_equal(self, actual, expected, dtype):
        if dtype == torch.float16:
            passed = torch.allclose(
                actual.to(torch.float32), expected.to(torch.float32), rtol=FP16_RTOL, atol=FP16_ATOL
            )
        else:
            passed = torch.allclose(actual.to(torch.float32), expected.to(torch.float32), rtol=FP32_RTOL,
                                    atol=FP32_ATOL)
        if not passed:
            diff = (actual.to(torch.float32) - expected.to(torch.float32)).abs()
            max_diff = diff.max().item()
            n_exceed = (
                (diff > (FP16_ATOL if dtype == torch.float16 else FP32_ATOL)
                 + (FP16_RTOL if dtype == torch.float16 else FP32_RTOL) * expected.to(torch.float32).abs())
            ).sum().item()
            self.assertTrue(
                passed,
                f"shape={tuple(actual.shape)}, dtype={dtype}: result mismatch. "
                f"max_abs_diff={max_diff:.6e}, num_exceed_tol={n_exceed}, "
                f"nan_in_actual={bool(torch.isnan(actual).any())}, inf_in_actual={bool(torch.isinf(actual).any())}"
            )

    @staticmethod
    def print_shape_result(test_name, shape, dtype, actual, expected):
        max_diff = (actual.to(torch.float32) - expected.to(torch.float32)).abs().max().item()
        print(f"[{test_name}] shape={shape}, dtype={dtype}: PASS (max_abs_diff={max_diff:.6e})")

    def test_cloud_solve_inv_fp32(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float32)
            golden = self.golden_cloud_solve_inv(x)
            y = ad_driving.cloud_solve_inv(x.npu())
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, torch.float32)
            y_cpu = y.detach().cpu()
            self.check_rtol_equal(y_cpu, golden, torch.float32)
            self.print_shape_result("test_cloud_solve_inv_fp32", shape, torch.float32, y_cpu, golden)
            # x @ y ≈ I
            eye = torch.eye(shape[-1], dtype=torch.float32)
            product = torch.matmul(x, y_cpu.to(torch.float32))
            self.check_rtol_equal(product, eye, torch.float32)

    def test_cloud_solve_inv_fp16(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float16)
            golden = self.golden_cloud_solve_inv(x)
            y = ad_driving.cloud_solve_inv(x.npu())
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, torch.float16)
            y_cpu = y.detach().cpu()
            self.check_rtol_equal(y_cpu, golden, torch.float16)
            self.print_shape_result("test_cloud_solve_inv_fp16", shape, torch.float16, y_cpu, golden)

    def test_cloud_solve_inv_grad(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float32)
            grad_out = torch.rand(shape, dtype=torch.float32) * 10 - 5
            golden_grad = self.golden_cloud_solve_inv_grad(x, grad_out)

            y = self.golden_cloud_solve_inv(x)
            grad_x = CloudSolveInv.backward(self.MockCtx((y.npu(),)), grad_out.npu())

            self.assertEqual(grad_x.shape, x.shape)
            grad_x_cpu = grad_x.detach().cpu()
            self.check_rtol_equal(grad_x_cpu, golden_grad, torch.float32)
            self.print_shape_result("test_cloud_solve_inv_grad", shape, torch.float32, grad_x_cpu, golden_grad)


if __name__ == "__main__":
    run_tests()
