import os

import torch
import torch.nn.functional as F
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving
from ad_driving.ops.batchnorm_relu import batchnorm_relu


# 精度口径（与源 ST 一致）：
#   y       : fp32 1e-4/1e-4，fp16 1e-3/1e-3（bf16 约 1 ULP：1e-2/4e-2，OpDef 扩回 3-dtype 后启用）
#   统计量  : fp32 精度，1e-4/1e-4
Y_TOL = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (1e-3, 1e-3),
    # torch.bfloat16: (1e-2, 4e-2),
}
STAT_TOL = (1e-4, 1e-4)

# kernel_details.csv 中 BatchNormV3 的前 12 种高频 shape（numel <= 40M）+ 非对齐尾例
# （源：11190935/kernel_details.xlsx，Step 33 / device 7）
PROFILE_SHAPES = [
    (28, 192, 58, 100),
    (4, 128, 88, 88),
    (4, 128, 176, 176),
    (4, 128, 44, 44),
    (28, 224, 29, 50),
    (52063, 64, 1, 1),
    (12142, 64, 1, 1),
    (162030, 32, 1, 1),
    (71665, 64, 1, 1),
    (3006, 64, 1, 1),
    (180811, 16, 1, 1),
    (71665, 32, 1, 1),
]

# 边界：小 shape、C=1、m=1、HW 非 32B 对齐
EDGE_SHAPES = [
    (2, 3, 4, 5),
    (2, 1, 3, 3),
    (1, 2, 1, 1),
    (2, 48, 5, 3),
]

# 注：OpDef 当前为 2-dtype 口径（fp32/fp16，工具链 ini 生成约束），bf16 用例待 OpDef 扩回后启用
DTYPES = [torch.float16, torch.float32]

# 默认每个 shape 只跑一种 dtype（轮转），training 每 5 个留 1 个 eval；
# BNR_FULL=1 时全量 shape x dtype x training/eval（含大 shape，运行时间显著变长）
FULL = os.getenv("BNR_FULL") == "1"

# 单用例隔离（设备异常会污染整个进程）：BNR_SHAPE="28,192,58,100" python3 xxx.py
_ONLY_SHAPE = os.getenv("BNR_SHAPE")
if _ONLY_SHAPE:
    PROFILE_SHAPES = [tuple(int(v) for v in _ONLY_SHAPE.split(",") if v.strip() != "")]
    EDGE_SHAPES = []


class TestBatchnormRelu(TestCase):
    seed = 777

    def setUp(self):
        torch.manual_seed(self.seed)

    @staticmethod
    def make_inputs(shape, dtype=torch.float32, eps=1e-5, momentum=0.1):
        c = shape[1]
        x = torch.randn(shape, dtype=torch.float32) * 2.0 + 0.5
        weight = torch.randn([c], dtype=torch.float32)
        bias = torch.randn([c], dtype=torch.float32)
        running_mean = torch.randn([c], dtype=torch.float32) * 0.1
        running_var = torch.rand([c], dtype=torch.float32) + 0.5
        # golden 必须用与算子相同的输入精度（bf16/fp16 会先被舍入，否则 y 有 1~2 ULP 的系统偏差）
        x_t = x.to(dtype)
        return x_t, weight, bias, running_mean, running_var, eps, momentum

    @staticmethod
    def golden_batchnorm_relu(x, weight, bias, running_mean, running_var, eps, momentum, training):
        """CPU / float64 独立实现（手算）。

        不用 F.batch_norm：其在训练态要求每通道样本数 >1（m==1 会直接报错），
        而本算子的边界用例恰好覆盖该场景；手算同时明确无偏修正与 m==1 的口径。
        """
        x64 = x.detach().cpu().double()
        w64 = weight.detach().cpu().double()
        b64 = bias.detach().cpu().double()
        rm = running_mean.detach().cpu().double().clone()
        rv = running_var.detach().cpu().double().clone()

        dims = [0] + list(range(2, x64.dim()))
        bshape = [1] * x64.dim()
        bshape[1] = x64.shape[1]

        def _normalize(mean, rstd):
            return ((x64 - mean.reshape(bshape)) * rstd.reshape(bshape)
                    * w64.reshape(bshape) + b64.reshape(bshape))

        if training:
            mean = x64.mean(dim=dims)
            var = x64.var(dim=dims, unbiased=False)
            rstd = 1.0 / torch.sqrt(var + eps)
            n = 1
            for d in dims:
                n *= x64.shape[d]
            # 无偏修正 n/(n-1) 对齐 torch；m==1 时保持 var（与 kernel 的 reduceCount>1 判断一致）
            var_unbiased = var * (n / (n - 1)) if n > 1 else var
            rm_out = (1.0 - momentum) * rm + momentum * mean
            rv_out = (1.0 - momentum) * rv + momentum * var_unbiased
            save_mean = mean.clone()
            save_rstd = rstd.clone()
            out = _normalize(mean, rstd)
        else:
            rstd = 1.0 / torch.sqrt(rv + eps)
            rm_out = rm.clone()
            rv_out = rv.clone()
            save_mean = rm.clone()
            save_rstd = rstd.clone()
            out = _normalize(rm, rstd)
        y = torch.relu(out)
        return y, rm_out, rv_out, save_mean, save_rstd

    def _run_case(self, shape, dtype, training, tag=""):
        full_tag = f"shape={shape} dtype={dtype} training={training}{tag}"
        print(f"[run ] {full_tag}", flush=True)
        x, weight, bias, running_mean, running_var, eps, momentum = self.make_inputs(shape, dtype)

        y, rm_out, rv_out, save_mean, save_rstd = batchnorm_relu(
            x.npu(), weight.npu(), bias.npu(), running_mean.npu(), running_var.npu(),
            epsilon=eps, momentum=momentum, is_training=training,
        )
        torch.npu.synchronize()

        g_y, g_rm, g_rv, g_sm, g_sr = self.golden_batchnorm_relu(x, weight, bias, running_mean, running_var, eps, momentum, training)
        got = [y.cpu(), rm_out.cpu(), rv_out.cpu(), save_mean.cpu(), save_rstd.cpu()]
        expected = [g_y.float(), g_rm.float(), g_rv.float(), g_sm.float(), g_sr.float()]
        names = ["y", "running_mean", "running_var", "save_mean", "save_rstd"]
        y_tol = Y_TOL[dtype]
        tols = [y_tol, STAT_TOL, STAT_TOL, STAT_TOL, STAT_TOL]

        for name, actual, exp, (rtol, atol) in zip(names, got, expected, tols):
            self.assertEqual(tuple(actual.shape), tuple(exp.shape), f"{full_tag}: {name} shape mismatch")
            actual_f = actual.float()
            diff = (actual_f - exp).abs()
            tol = atol + rtol * exp.abs()
            n_bad = int((diff > tol).sum().item())
            self.assertTrue(
                n_bad == 0,
                f"{full_tag}: {name} {n_bad}/{actual_f.numel()} elements exceed tol(rtol={rtol}, atol={atol}), "
                f"max_abs_diff={float(diff.max()):.3e}",
            )
        print(f"[pass] {full_tag}", flush=True)

    def test_batchnorm_relu_shapes(self):
        for i, shape in enumerate(PROFILE_SHAPES):
            if FULL:
                for dtype in DTYPES:
                    self._run_case(shape, dtype, training=True, tag=" [train]")
                    self._run_case(shape, dtype, training=False, tag=" [eval]")
            else:
                self._run_case(shape, DTYPES[i % len(DTYPES)], training=(i % 5) != 4)

    def test_batchnorm_relu_edges(self):
        for shape in EDGE_SHAPES:
            if FULL:
                for dtype in DTYPES:
                    self._run_case(shape, dtype, training=True, tag=" [train]")
                    self._run_case(shape, dtype, training=False, tag=" [eval]")
            else:
                self._run_case(shape, torch.float32, training=True)

    def test_batchnorm_relu_backward(self):
        # 反向接线验证：dz = dout * (y > 0) → aten.native_batch_norm_backward
        # golden 用 fp64 CPU autograd（F.batch_norm + relu）
        for shape, dtype in [
            ((2, 3, 4, 5), torch.float32),
            ((2, 48, 5, 3), torch.float32),
            ((2, 64, 1, 1), torch.float32),
        ]:
            tag = f"backward shape={shape} dtype={dtype}"
            print(f"[run ] {tag}", flush=True)
            x, weight, bias, running_mean, running_var, eps, momentum = self.make_inputs(shape, dtype)
            x_npu = x.npu().requires_grad_(True)
            w_npu = weight.npu().requires_grad_(True)
            b_npu = bias.npu().requires_grad_(True)

            y, rm_out, rv_out, _save_mean, _save_rstd = batchnorm_relu(
                x_npu, w_npu, b_npu, running_mean.npu(), running_var.npu(),
                epsilon=eps, momentum=momentum, is_training=True,
            )
            grad_out = torch.randn(shape, dtype=dtype) * 0.3
            y.backward(grad_out.npu())
            torch.npu.synchronize()

            # fp64 CPU autograd 真值
            x64 = x.detach().cpu().double().requires_grad_(True)
            w64 = weight.detach().cpu().double().requires_grad_(True)
            b64 = bias.detach().cpu().double().requires_grad_(True)
            rm64 = running_mean.detach().cpu().double().clone()
            rv64 = running_var.detach().cpu().double().clone()
            out64 = F.batch_norm(x64, rm64, rv64, w64, b64, training=True, momentum=momentum, eps=eps)
            torch.relu(out64).backward(grad_out.double())
            self.assertFalse(x64.grad is None)

            tols = Y_TOL[dtype]
            for name, actual, exp in [("dx", x_npu.grad, x64.grad), ("dweight", w_npu.grad, w64.grad),
                                      ("dbias", b_npu.grad, b64.grad)]:
                actual_f = actual.detach().cpu().float()
                exp_f = exp.float()
                diff = (actual_f - exp_f).abs()
                tol = tols[1] + tols[0] * exp_f.abs()
                n_bad = int((diff > tol).sum().item())
                self.assertTrue(
                    n_bad == 0,
                    f"{tag}: {name} {n_bad}/{actual_f.numel()} elements exceed tol, "
                    f"max_abs_diff={float(diff.max()):.3e}",
                )
            print(f"[pass] {tag}", flush=True)


if __name__ == "__main__":
    run_tests()
