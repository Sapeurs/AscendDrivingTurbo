import os

import torch
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops.batchnorm_addrelu import batchnorm_addrelu


# 精度口径（与 golden/compare.py 对齐）：
#   out     : mixed tolerance（rtol=2^-10, atol=2^-16）
#   统计量  : 报告口径（atol=1e-6 + rtol=2^-10*|golden|）
OUT_RTOL = 2 ** (-10)
OUT_ATOL = 2 ** (-16)
STAT_RTOL = 2 ** (-10)
STAT_ATOL = 1e-6

# L0/L2 边界 + 报告里 3 个代表性 shape（覆盖 C=256/512/1024/2048、HW 对齐/非对齐、m=1）
TEST_SHAPES = [
    (2, 3, 4, 5),        # 最小公式验证
    (2, 1, 3, 3),        # C=1
    (1, 2, 1, 1),        # m=1（零方差，running_var 无偏修正退化）
    (2, 3, 5, 7),        # HW=35 非 8 对齐（逐行拷贝 + rightPadding 路径）
    (2, 8, 4, 4),        # 小 shape
    (2, 64, 1, 1),       # HW=1
    (2, 48, 5, 3),       # HW=15 非对齐 + C < 核数
    (2, 1024, 32, 60),   # 报告 shape #1（3.93M）
    (2, 512, 64, 120),   # 报告 shape #2（7.86M）
    (2, 256, 128, 240),  # 报告 shape #3（15.7M）
]

# 全量 16 族（含 220M 元素）默认不跑，BNAR_FULL=1 打开
FULL_SHAPES = [
    (28, 1024, 32, 60), (28, 512, 64, 120), (28, 256, 128, 240),
    (28, 2048, 16, 30), (14, 1024, 32, 60), (14, 512, 64, 120),
    (14, 256, 128, 240), (14, 2048, 16, 30),
    (2, 1024, 32, 48), (2, 512, 64, 96), (2, 256, 128, 192),
    (2, 2048, 16, 30), (2, 2048, 16, 24),
]
if os.getenv("BNAR_FULL") == "1":
    TEST_SHAPES = TEST_SHAPES + FULL_SHAPES

# 单用例隔离（设备异常会污染整个进程）：BNAR_SHAPE="2,256,128,240" python3 xxx.py
_ONLY_SHAPE = os.getenv("BNAR_SHAPE")
if _ONLY_SHAPE:
    TEST_SHAPES = [tuple(int(v) for v in _ONLY_SHAPE.split(",") if v.strip() != "")]


class TestBatchnormAddrelu(TestCase):
    seed = 20261125

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def make_inputs(shape, const_value=None, eps=1e-5, momentum=0.1, noncontiguous=False):
        c = shape[1]
        if const_value is None:
            x = torch.randn(shape, dtype=torch.float32)
        else:
            x = torch.full(shape, const_value, dtype=torch.float32)
        gamma = torch.randn(c, dtype=torch.float32) * 0.5 + 1.0
        beta = torch.randn(c, dtype=torch.float32) * 0.1
        running_mean = torch.randn(c, dtype=torch.float32) * 0.1
        running_var = torch.rand(c, dtype=torch.float32) + 0.5
        identity = torch.randn(shape, dtype=torch.float32) * 0.7
        if noncontiguous:
            n, cc, h, w = shape
            x = torch.randn((n, cc, w, h), dtype=torch.float32).transpose(2, 3)
            identity = torch.randn((n, cc, w, h), dtype=torch.float32).transpose(2, 3)
        return x, gamma, beta, running_mean, running_var, identity, eps, momentum

    @staticmethod
    def golden_batchnorm_addrelu(x, gamma, beta, running_mean, running_var, identity, eps, momentum):
        """CPU / float64 独立实现（与 golden/bn_add_relu_golden.py 同公式）。"""
        x64 = x.detach().cpu().to(torch.float64)
        gamma64 = gamma.detach().cpu().to(torch.float64)
        beta64 = beta.detach().cpu().to(torch.float64)
        rm64 = running_mean.detach().cpu().to(torch.float64)
        rv64 = running_var.detach().cpu().to(torch.float64)
        id64 = identity.detach().cpu().to(torch.float64)

        nd = x64.dim()
        c = x64.shape[1]
        reduce_dims = tuple(d for d in range(nd) if d != 1)
        shape_view = [1, c] + [1] * (nd - 2)
        m = x64.numel() // c

        mu = x64.mean(dim=reduce_dims)
        centered = x64 - mu.view(shape_view)
        var = (centered * centered).mean(dim=reduce_dims)
        rstd = torch.rsqrt(var + eps)

        y = centered * rstd.view(shape_view) * gamma64.view(shape_view) + beta64.view(shape_view)
        out = torch.relu(y + id64)

        unbiased = (m / (m - 1.0)) if m > 1 else 1.0
        rm_out = (1.0 - momentum) * rm64 + momentum * mu
        rv_out = (1.0 - momentum) * rv64 + momentum * var * unbiased
        return (
            out.to(torch.float32),
            rm_out.to(torch.float32),
            rv_out.to(torch.float32),
            mu.to(torch.float32),
            rstd.to(torch.float32),
        )

    def _check(self, name, actual, expected, rtol, atol):
        self.assertEqual(tuple(actual.shape), tuple(expected.shape), f"{name}: shape mismatch")
        a = actual.detach().to(torch.float32)
        e = expected.to(torch.float32)
        if a.numel() == 0:
            return 0.0
        diff = (a - e).abs()
        tol = atol + rtol * e.abs()
        n_bad = int((diff > tol).sum().item())
        max_abs = float(diff.max().item())
        self.assertTrue(
            n_bad == 0,
            f"{name}: {n_bad}/{a.numel()} elements exceed tol(rtol={rtol}, atol={atol}), "
            f"max_abs_diff={max_abs:.6e}",
        )
        return max_abs

    def _run_case(self, shape, const_value=None, eps=1e-5, momentum=0.1, noncontiguous=False):
        tag = f"shape={shape} const={const_value} eps={eps:g} momentum={momentum:g} nc={noncontiguous}"
        print(f"[run ] {tag}", flush=True)
        inputs = self.make_inputs(shape, const_value, eps, momentum, noncontiguous)
        x, gamma, beta, running_mean, running_var, identity, eps_v, mom_v = inputs
        g_out, g_rm, g_rv, g_mean, g_rstd = self.golden_batchnorm_addrelu(
            x, gamma, beta, running_mean, running_var, identity, eps_v, mom_v
        )

        device_inputs = [t.npu() for t in (x, gamma, beta, running_mean, running_var, identity)]
        out, rm_out, rv_out = batchnorm_addrelu(*device_inputs, epsilon=eps_v, momentum=mom_v)
        torch.npu.synchronize()  # 让 kernel 异常在用例内暴露，便于 BNAR_SHAPE 精确定位

        self.assertEqual(out.dtype, torch.float32)
        max_out = self._check(f"{shape}.out", out.cpu(), g_out, OUT_RTOL, OUT_ATOL)
        max_rm = self._check(f"{shape}.running_mean", rm_out.cpu(), g_rm, STAT_RTOL, STAT_ATOL)
        max_rv = self._check(f"{shape}.running_var", rv_out.cpu(), g_rv, STAT_RTOL, STAT_ATOL)

        # save_mean / save_rstd 不直接返回，通过反向所需的 ctx 无法拿到；
        # 这里用等价关系校验：running_var 的更新已覆盖 var 口径，mask 用 out 自查。
        mask_diff = int((((out > 0).cpu()) != (g_out > 0)).sum().item())
        print(
            f"[pass] {tag}: max_abs out={max_out:.3e}, running_mean={max_rm:.3e}, "
            f"running_var={max_rv:.3e}, mask_diff={mask_diff}",
            flush=True,
        )

    def test_batchnorm_addrelu_shapes(self):
        for shape in TEST_SHAPES:
            self._run_case(shape)

    def test_batchnorm_addrelu_zero_variance(self):
        # 常量输入：var=0, rstd=1/sqrt(eps), y=beta
        for shape in [(2, 8, 4, 4), (2, 64, 3, 5), (2, 256, 8, 8)]:
            self._run_case(shape, const_value=0.75)

    def test_batchnorm_addrelu_momentum_edges(self):
        for momentum in (0.0, 1.0):
            self._run_case((2, 4, 8, 8), momentum=momentum)

    def test_batchnorm_addrelu_eps_edges(self):
        for eps in (1e-3, 1e-8):
            self._run_case((2, 4, 8, 8), eps=eps)

    def test_batchnorm_addrelu_noncontiguous(self):
        self._run_case((2, 4, 8, 7), noncontiguous=True)

    def test_batchnorm_addrelu_save_stats(self):
        # 直接调用 _C 拿到 5 路输出，校验 save_mean / save_rstd
        shape = (2, 64, 8, 8)
        x, gamma, beta, running_mean, running_var, identity, eps, momentum = self.make_inputs(shape)
        g_out, g_rm, g_rv, g_mean, g_rstd = self.golden_batchnorm_addrelu(
            x, gamma, beta, running_mean, running_var, identity, eps, momentum
        )
        out, rm_out, rv_out, save_mean, save_rstd = ad_driving._C.npu_batchnorm_addrelu(
            x.npu(), gamma.npu(), beta.npu(), running_mean.npu(), running_var.npu(), identity.npu(),
            eps, momentum,
        )
        torch.npu.synchronize()
        self._check("save_mean", save_mean.cpu(), g_mean, STAT_RTOL, STAT_ATOL)
        self._check("save_rstd", save_rstd.cpu(), g_rstd, STAT_RTOL, STAT_ATOL)
        print("[pass] save_stats", flush=True)

    def test_batchnorm_addrelu_backward_smoke(self):
        # 只验证反向可执行、梯度 shape 正确；数值对拍由端到端/框架侧完成
        shape = (2, 8, 4, 4)
        x, gamma, beta, running_mean, running_var, identity, eps, momentum = self.make_inputs(shape)
        for t in (x, gamma, beta, identity):
            t.requires_grad_(True)
        out, _, _ = batchnorm_addrelu(
            x.npu(), gamma.npu(), beta.npu(), running_mean.npu(), running_var.npu(), identity.npu(),
            epsilon=eps, momentum=momentum,
        )
        torch.npu.synchronize()
        out.sum().backward()
        torch.npu.synchronize()
        self.assertEqual(tuple(x.grad.shape), shape)
        self.assertEqual(tuple(identity.grad.shape), shape)
        self.assertEqual(tuple(gamma.grad.shape), (shape[1],))
        self.assertEqual(tuple(beta.grad.shape), (shape[1],))
        print("[pass] backward_smoke", flush=True)


if __name__ == "__main__":
    run_tests()
