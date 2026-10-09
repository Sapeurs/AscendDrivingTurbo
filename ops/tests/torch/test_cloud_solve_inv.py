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
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (8, 8),
    (16, 16),
    (32, 32),
    (4, 3, 3),
    (8, 4, 4),
    (2, 3, 4, 4),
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
        self.assertTrue(passed, f"shape={tuple(actual.shape)}, dtype={dtype}: result mismatch.")

    def test_cloud_solve_inv_fp32(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float32)
            golden = self.golden_cloud_solve_inv(x)
            y = ad_driving.cloud_solve_inv(x.npu())
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, torch.float32)
            self.check_rtol_equal(y.detach().cpu(), golden, torch.float32)
            # x @ y ≈ I
            eye = torch.eye(shape[-1], dtype=torch.float32)
            product = torch.matmul(x, y.detach().cpu().to(torch.float32))
            self.check_rtol_equal(product, eye, torch.float32)

    def test_cloud_solve_inv_fp16(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float16)
            golden = self.golden_cloud_solve_inv(x)
            y = ad_driving.cloud_solve_inv(x.npu())
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, torch.float16)
            self.check_rtol_equal(y.detach().cpu(), golden, torch.float16)

    def test_cloud_solve_inv_grad(self):
        for shape in self.shapes:
            x = self.generate_invertible_matrix(shape, torch.float32)
            grad_out = torch.rand(shape, dtype=torch.float32) * 10 - 5
            golden_grad = self.golden_cloud_solve_inv_grad(x, grad_out)

            y = self.golden_cloud_solve_inv(x)
            grad_x = CloudSolveInv.backward(self.MockCtx((y.npu(),)), grad_out.npu())

            self.assertEqual(grad_x.shape, x.shape)
            self.check_rtol_equal(grad_x.detach().cpu(), golden_grad, torch.float32)


if __name__ == "__main__":
    run_tests()
