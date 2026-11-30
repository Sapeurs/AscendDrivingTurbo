import os

import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops.relugrad_batchnormgrad import relugrad_batchnormgrad


# 精度口径（来源：ReluBnGrad/golden 的 fp32 大归约噪声分析）
# dx 逐元素稳定，可用 1e-4；dweight/dbias 是 m 可达 1e6 的 fp32 归约，需放宽。
DX_RTOL = 1e-4
DX_ATOL = 1e-4
CH_RTOL = 1e-3
CH_ATOL = 1e-2

# 覆盖：图像分支（C ∈ 64~512）、点云分支（C=32，[N, 32, L]）、边界（C=1、m=1、m=2、非对齐 HW、奇数 batch）
TEST_SHAPES = [
    (2, 64, 8, 8),      # bDim=64：尾块无 padding（回归基线）
    (2, 48, 5, 3),      # bDim=15：rightPadding/尾部补零路径
    (2, 256, 4, 4),     # bDim=16：曾因 rightPadding=192B 触发 device error
    (2, 64, 1, 1),      # bDim=1, m=2
    (3, 32, 4, 4),      # C < 核数
    (2, 128, 8, 8),
    (4, 512, 2, 2),
    (14, 64, 4, 4),
    (1, 256, 1, 1),     # m == 1
    (2, 1, 4, 4),       # C == 1
    (1000, 32, 48),     # 点云 3D（x 与 grad 同形）
    (777, 32, 48, 1),   # 点云 4D
    (2, 2048, 2, 2),    # C 大于/接近核数
    (2, 64, 16, 30),    # bDim=480：C=核数 → route3 UCache(cache2)
    (2, 64, 32, 60),    # bDim=1920：route3 UCache(cache2)，2 行/tile 量级
    (2, 32, 38, 25),    # bDim=950：bDim%8!=0，逐行 1D + rightPadding 补零
    (16, 32, 30, 32),   # bDim=960：route1 单 part 多 tile（覆盖 mask 落盘逐 tile 回读）
    (3, 32, 30, 32),    # bDim=960, split=2：part 边界落在行中间（mask 的首/尾单行 tile）
]

# 单用例隔离（设备异常会污染整个进程）：BNGR_SHAPE="2,256,4,4" python3 xxx.py
_ONLY_SHAPE = os.getenv("BNGR_SHAPE")
if _ONLY_SHAPE:
    TEST_SHAPES = [tuple(int(v) for v in _ONLY_SHAPE.split(",") if v.strip() != "")]


class TestRelugradBatchnormgrad(TestCase):
    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def make_inputs(shape, mask_zero=False, weight_zero=False, eps=1e-5):
        c = shape[1]
        m = 1
        for d in shape:
            m *= d
        m //= c if c else 1
        x = torch.randn(shape, dtype=torch.float32)
        weight = torch.rand(c, dtype=torch.float32) + 0.5
        running_mean = torch.zeros(c, dtype=torch.float32)
        running_var = torch.ones(c, dtype=torch.float32)
        if m == 0:
            # native_batch_norm 不接受空张量，按 golden 约定给统计量
            relu_out = torch.empty(shape, dtype=torch.float32)
            grad = torch.empty(shape, dtype=torch.float32)
            save_mean = torch.zeros(c, dtype=torch.float32)
            save_rstd = torch.full((c,), 1.0 / (eps ** 0.5), dtype=torch.float32)
            return grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd
        bias = torch.zeros(c, dtype=torch.float32)
        bn_out, save_mean, save_rstd = torch.ops.aten.native_batch_norm(
            x, weight, bias, torch.zeros(c), torch.ones(c), True, 0.1, eps
        )
        relu_out = torch.relu(bn_out)
        grad = torch.randn(shape, dtype=torch.float32)
        if mask_zero:
            relu_out = torch.zeros_like(relu_out)
        if weight_zero:
            weight = torch.zeros_like(weight)
        return grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd

    @staticmethod
    def golden_relugrad_batchnormgrad(grad, relu_out, x, weight, save_mean, save_rstd):
        """L0 公式 golden，强制在 CPU / float64 上计算（NPU 不支持 double）。"""
        grad = grad.detach().cpu()
        relu_out = relu_out.detach().cpu()
        x = x.detach().cpu()
        weight = weight.detach().cpu()
        save_mean = save_mean.detach().cpu()
        save_rstd = save_rstd.detach().cpu()

        nd = x.dim()
        c = x.shape[1]

        def view_c(v):
            return v.reshape(1, -1, *([1] * (nd - 2)))

        dy = grad.to(torch.float64)
        xx = x.to(torch.float64)
        rs = view_c(save_rstd.to(torch.float64))
        mu = view_c(save_mean.to(torch.float64))
        masked = torch.where(relu_out > 0, dy, torch.zeros_like(dy))
        xhat = (xx - mu) * rs
        m = xx.numel() // c if c else 0
        reduce_dims = tuple(d for d in range(nd) if d != 1)
        if m == 0:
            return (
                torch.zeros_like(xx, dtype=torch.float32),
                torch.zeros(c, dtype=torch.float32),
                torch.zeros(c, dtype=torch.float32),
            )
        sum_dy = masked.sum(dim=reduce_dims)
        sum_dy_xhat = (masked * xhat).sum(dim=reduce_dims)
        w = view_c(weight.to(torch.float64))
        dx = w * rs * (masked - view_c(sum_dy) / m - xhat * view_c(sum_dy_xhat) / m)
        return dx.to(torch.float32), sum_dy_xhat.to(torch.float32), sum_dy.to(torch.float32)

    def _check(self, name, actual, expected, rtol, atol):
        self.assertEqual(tuple(actual.shape), tuple(expected.shape), f"{name}: shape mismatch")
        actual_f = actual.detach().to(torch.float32)
        expected_f = expected.to(torch.float32)
        if actual_f.numel() == 0:
            return 0.0
        diff = (actual_f - expected_f).abs()
        tol = atol + rtol * expected_f.abs()
        n_bad = int((diff > tol).sum().item())
        max_abs = float(diff.max().item())
        self.assertTrue(
            n_bad == 0,
            f"{name}: {n_bad}/{actual_f.numel()} elements exceed tol(rtol={rtol}, atol={atol}), "
            f"max_abs_diff={max_abs:.6e}",
        )
        return max_abs

    def _run_case(self, shape, mask_zero=False, weight_zero=False):
        tag = f"shape={shape} mask_zero={mask_zero} weight_zero={weight_zero}"
        print(f"[run ] {tag}", flush=True)
        inputs = self.make_inputs(shape, mask_zero=mask_zero, weight_zero=weight_zero)
        grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd = inputs
        g_dx, g_dw, g_db = self.golden_relugrad_batchnormgrad(grad, relu_out, x, weight, save_mean, save_rstd)

        device_inputs = [t.npu() for t in (grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd)]
        dx, dweight, dbias = relugrad_batchnormgrad(*device_inputs)
        torch.npu.synchronize()  # 让 kernel 异常在用例内暴露，便于用 BNGR_SHAPE 精确定位

        self.assertEqual(dx.dtype, torch.float32)
        max_dx = self._check(f"{shape}.dx", dx.cpu(), g_dx, DX_RTOL, DX_ATOL)
        max_dw = self._check(f"{shape}.dweight", dweight.cpu(), g_dw, CH_RTOL, CH_ATOL)
        max_db = self._check(f"{shape}.dbias", dbias.cpu(), g_db, CH_RTOL, CH_ATOL)
        print(
            f"[pass] {tag}: max_abs dx={max_dx:.3e}, dweight={max_dw:.3e}, dbias={max_db:.3e}",
            flush=True,
        )

    def test_relugrad_batchnormgrad_shapes(self):
        for shape in TEST_SHAPES:
            self._run_case(shape)

    def test_relugrad_batchnormgrad_mask_all_zero(self):
        # mask 全 0：masked_dy = 0 → dx/dweight/dbias 全 0
        for shape in TEST_SHAPES[:4]:
            self._run_case(shape, mask_zero=True)

    def test_relugrad_batchnormgrad_weight_zero(self):
        # weight=0：dx = 0，但 dweight/dbias 仍非零
        for shape in TEST_SHAPES[:2]:
            self._run_case(shape, weight_zero=True)

    def test_relugrad_batchnormgrad_point_cloud_unsqueeze(self):
        # grad/relu 为 3D、x 为 4D（末尾补 1）时应自动对齐
        shape_3d = (500, 32, 48)
        shape_4d = shape_3d + (1,)
        print(f"[run ] point_cloud_unsqueeze {shape_4d}", flush=True)
        grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd = self.make_inputs(shape_4d)
        g_dx, g_dw, g_db = self.golden_relugrad_batchnormgrad(grad, relu_out, x, weight, save_mean, save_rstd)
        dx, dweight, dbias = ad_driving.relugrad_batchnormgrad(
            grad.squeeze(-1).npu(),
            relu_out.squeeze(-1).npu(),
            x.npu(),
            weight.npu(),
            running_mean.npu(),
            running_var.npu(),
            save_mean.npu(),
            save_rstd.npu(),
        )
        torch.npu.synchronize()
        self.assertEqual(tuple(dx.shape), shape_3d)
        self._check("pc.dx", dx.cpu(), g_dx.squeeze(-1), DX_RTOL, DX_ATOL)
        self._check("pc.dweight", dweight.cpu(), g_dw, CH_RTOL, CH_ATOL)
        self._check("pc.dbias", dbias.cpu(), g_db, CH_RTOL, CH_ATOL)
        print("[pass] point_cloud_unsqueeze", flush=True)

    def test_relugrad_batchnormgrad_empty(self):
        # N = 0：dx 为空，dweight/dbias 为长度 C 的零向量
        shape = (0, 64, 4, 4)
        print(f"[run ] empty {shape}", flush=True)
        grad, relu_out, x, weight, running_mean, running_var, save_mean, save_rstd = self.make_inputs(shape)
        dx, dweight, dbias = relugrad_batchnormgrad(
            grad.npu(),
            relu_out.npu(),
            x.npu(),
            weight.npu(),
            running_mean.npu(),
            running_var.npu(),
            save_mean.npu(),
            save_rstd.npu(),
        )
        torch.npu.synchronize()
        self.assertEqual(tuple(dx.shape), shape)
        self.assertEqual(tuple(dweight.shape), (64,))
        self.assertTrue(bool((dweight.cpu() == 0).all()))
        self.assertTrue(bool((dbias.cpu() == 0).all()))
        print("[pass] empty", flush=True)


if __name__ == "__main__":
    run_tests()
