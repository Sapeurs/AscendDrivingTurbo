"""BatchNormElemtBackward 算子精度测试。

golden: 纯 torch 复刻 batch_norm_elemt_backward 公式（fp32 中间计算）。
custom: ad_driving 自研 AscendC kernel（UB tiling，无大 workspace）。

公式:
  meanDy    = sum_dy / sum(count)
  meanDyXmu = sum_dy_xmu / sum(count)
  invstdSq  = invstd * invstd
  scale     = invstd * weight  (or invstd if no weight)
  sub1      = grad_out - meanDy
  sub2      = input - mean
  mul3      = sub2 * (meanDyXmu * invstdSq)
  sub3      = sub1 - mul3
  grad_input = sub3 * scale

运行（在已安装 ad_driving 的 NPU 环境）：
    cd tests/torch && python test_batch_norm_elemt_backward.py
"""
import os
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving

DEVICE = f'npu:{os.environ.get("NPU_TEST_DEVICE", "0")}'

# Training-realistic BN shapes: [N, C, H, W]
TRAIN_SHAPES = [
    (28, 256, 29, 50),
    (28, 256, 58, 100),
    (28, 256, 116, 200),
    (28, 256, 232, 400),
]

SMALL_SHAPES = [
    (1, 32, 8, 8),
    (4, 64, 16, 16),
    (2, 16, 4, 4),
    (16, 128, 32, 64),
]


def golden_batch_norm_elemt_backward(
    grad_output, input, mean, invstd, weight,
    sum_dy, sum_dy_xmu, count_tensor,
):
    """Pure-PyTorch fp32 reference for batch_norm_elemt_backward.

    Matches the CANN official DAG computation order exactly.
    """
    shape = [1, -1] + [1] * (input.dim() - 2)
    count_sum = count_tensor.sum()
    mean_dy = sum_dy.reshape(shape).float() / count_sum
    mean_dy_xmu = sum_dy_xmu.reshape(shape).float() / count_sum
    invstd_sq = invstd.reshape(shape).float() * invstd.reshape(shape).float()
    if weight is not None:
        scale = (weight.float() * invstd.float()).reshape(shape)
    else:
        scale = invstd.float().reshape(shape)
    sub1 = grad_output.float() - mean_dy
    sub2 = input.float() - mean.reshape(shape).float()
    mul3 = sub2 * (mean_dy_xmu * invstd_sq)
    sub3 = sub1 - mul3
    grad_input = sub3 * scale
    return grad_input.to(grad_output.dtype)


def gen_inputs(N, C, H, W, dtype=np.float32, has_weight=True):
    """Generate random BN inputs with realistic value ranges."""
    grad_output = np.random.randn(N, C, H, W).astype(dtype) * 0.1
    input_data = np.random.randn(N, C, H, W).astype(dtype)
    mean = np.random.randn(C).astype(np.float32)
    invstd = np.random.rand(C).astype(np.float32) * 1.5 + 0.5
    weight = np.random.randn(C).astype(np.float32) if has_weight else None
    sum_dy = np.random.randn(C).astype(np.float32) * 10
    sum_dy_xmu = np.random.randn(C).astype(np.float32) * 10
    count = np.full(C, float(N * H * W), dtype=np.float32)
    return grad_output, input_data, mean, invstd, weight, sum_dy, sum_dy_xmu, count


class TestBatchNormElemtBackward(TestCase):
    def setUp(self):
        super().setUp()
        torch.npu.set_device(DEVICE)

    def tearDown(self):
        torch.npu.empty_cache()
        super().tearDown()

    def _run_case(self, N, C, H, W, dtype, has_weight=True, rtol=1e-3, atol=1e-3):
        np_dtype = np.float16 if dtype == torch.float16 else np.float32
        go, inp, mean, invstd, weight, sdy, sdx, cnt = gen_inputs(
            N, C, H, W, np_dtype, has_weight)

        # Move to NPU
        go_t = torch.from_numpy(go).to(DEVICE)
        inp_t = torch.from_numpy(inp).to(DEVICE)
        mean_t = torch.from_numpy(mean).to(DEVICE)
        invstd_t = torch.from_numpy(invstd).to(DEVICE)
        weight_t = torch.from_numpy(weight).to(DEVICE) if weight is not None else None
        sdy_t = torch.from_numpy(sdy).to(DEVICE)
        sdx_t = torch.from_numpy(sdx).to(DEVICE)
        cnt_t = torch.from_numpy(cnt).to(torch.int64).to(DEVICE)

        # Golden (CPU fp32)
        grad_ref = golden_batch_norm_elemt_backward(
            torch.from_numpy(go), torch.from_numpy(inp),
            torch.from_numpy(mean), torch.from_numpy(invstd),
            torch.from_numpy(weight) if weight is not None else None,
            torch.from_numpy(sdy), torch.from_numpy(sdx),
            torch.from_numpy(cnt),
        ).to(dtype).to(DEVICE)

        # Custom kernel
        grad_npu = ad_driving.batch_norm_elemt_backward(
            go_t, inp_t, mean_t, invstd_t, weight_t, sdy_t, sdx_t, cnt_t)

        self.assertEqual(grad_npu.shape, grad_ref.shape)
        self.assertEqual(grad_npu.dtype, grad_ref.dtype)

        ref_f = grad_ref.float().cpu()
        npu_f = grad_npu.float().cpu()
        max_diff = (ref_f - npu_f).abs().max().item()
        ok = torch.allclose(npu_f, ref_f, rtol=rtol, atol=atol)
        if not ok:
            diff = (ref_f - npu_f).abs()
            idx = torch.argmax(diff.flatten()).item()
            flat_ref = ref_f.flatten()
            flat_npu = npu_f.flatten()
            print(f"  max_diff={max_diff:.3e} at idx={idx}: "
                  f"ref={flat_ref[idx].item():.8f} npu={flat_npu[idx].item():.8f}")
        self.assertTrue(ok, f"shape=({N},{C},{H},{W}) dtype={dtype} "
                            f"has_weight={has_weight} max_diff={max_diff:.3e}")

    # ---- fp32 tests ----

    def test_fp32_small_shapes(self):
        for N, C, H, W in SMALL_SHAPES:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float32)

    def test_fp32_training_shapes(self):
        for N, C, H, W in TRAIN_SHAPES:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float32)

    def test_fp32_no_weight(self):
        for N, C, H, W in [(4, 64, 16, 16), (28, 256, 29, 50)]:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float32, has_weight=False)

    # ---- fp16 tests ----

    def test_fp16_small_shapes(self):
        for N, C, H, W in SMALL_SHAPES:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float16)

    def test_fp16_training_shapes(self):
        for N, C, H, W in TRAIN_SHAPES:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float16)

    def test_fp16_no_weight(self):
        for N, C, H, W in [(4, 64, 16, 16), (28, 256, 29, 50)]:
            with self.subTest(shape=(N, C, H, W)):
                self._run_case(N, C, H, W, torch.float16, has_weight=False)

    # ---- boundary cases ----

    def test_single_element_hw(self):
        """H=W=1, minimal spatial size."""
        self._run_case(4, 32, 1, 1, torch.float32)

    def test_single_channel(self):
        """C=1, single channel."""
        self._run_case(8, 1, 16, 16, torch.float32)

    def test_single_batch(self):
        """N=1, single sample."""
        self._run_case(1, 64, 32, 32, torch.float32)

    def test_large_hw(self):
        """Large H*W to exercise multi-tile loop."""
        self._run_case(2, 16, 256, 256, torch.float32)

    def test_non_aligned_hw(self):
        """hwNum > tileSize (4096) and not a multiple, exercises tail tile."""
        # hwNum = 64*65 = 4160 > 4096, tail tile = 64
        self._run_case(4, 32, 64, 65, torch.float32)

    def test_fp16_large_hw(self):
        """Large H*W with fp16 to exercise multi-tile + cast."""
        self._run_case(2, 16, 256, 256, torch.float16)

    def test_zero_grad_output(self):
        """All-zero grad_output → grad_input should be -scale * mul3."""
        N, C, H, W = 4, 32, 16, 16
        inp = np.random.randn(N, C, H, W).astype(np.float32)
        mean = np.random.randn(C).astype(np.float32)
        invstd = np.random.rand(C).astype(np.float32) * 1.5 + 0.5
        weight = np.random.randn(C).astype(np.float32)
        sdy = np.random.randn(C).astype(np.float32) * 10
        sdx = np.random.randn(C).astype(np.float32) * 10
        cnt = np.full(C, float(N * H * W), dtype=np.float32)

        for np_dtype, torch_dtype in [(np.float32, torch.float32),
                                       (np.float16, torch.float16)]:
            with self.subTest(dtype=torch_dtype):
                go = np.zeros((N, C, H, W), dtype=np_dtype)

                go_t = torch.from_numpy(go).to(DEVICE)
                inp_t = torch.from_numpy(inp.astype(np_dtype)).to(DEVICE)
                mean_t = torch.from_numpy(mean).to(DEVICE)
                invstd_t = torch.from_numpy(invstd).to(DEVICE)
                weight_t = torch.from_numpy(weight).to(DEVICE)
                sdy_t = torch.from_numpy(sdy).to(DEVICE)
                sdx_t = torch.from_numpy(sdx).to(DEVICE)
                cnt_t = torch.from_numpy(cnt).to(torch.int64).to(DEVICE)

                grad_ref = golden_batch_norm_elemt_backward(
                    torch.from_numpy(go), torch.from_numpy(inp.astype(np_dtype)),
                    torch.from_numpy(mean), torch.from_numpy(invstd),
                    torch.from_numpy(weight), torch.from_numpy(sdy),
                    torch.from_numpy(sdx), torch.from_numpy(cnt),
                ).to(torch_dtype).to(DEVICE)

                grad_npu = ad_driving.batch_norm_elemt_backward(
                    go_t, inp_t, mean_t, invstd_t, weight_t, sdy_t, sdx_t, cnt_t)

                self.assertRtolEqual(grad_npu, grad_ref, 1e-3, 1e-3)

    def test_nan_propagation(self):
        """NaN in grad_output should propagate to grad_input, other positions match golden."""
        N, C, H, W = 4, 16, 8, 8
        go = np.random.randn(N, C, H, W).astype(np.float32)
        go[0, 0, 0, 0] = float('nan')
        inp = np.random.randn(N, C, H, W).astype(np.float32)
        mean = np.random.randn(C).astype(np.float32)
        invstd = np.random.rand(C).astype(np.float32) * 1.5 + 0.5
        weight = np.random.randn(C).astype(np.float32)
        sdy = np.random.randn(C).astype(np.float32) * 10
        sdx = np.random.randn(C).astype(np.float32) * 10
        cnt = np.full(C, float(N * H * W), dtype=np.float32)

        go_t = torch.from_numpy(go).to(DEVICE)
        inp_t = torch.from_numpy(inp).to(DEVICE)
        mean_t = torch.from_numpy(mean).to(DEVICE)
        invstd_t = torch.from_numpy(invstd).to(DEVICE)
        weight_t = torch.from_numpy(weight).to(DEVICE)
        sdy_t = torch.from_numpy(sdy).to(DEVICE)
        sdx_t = torch.from_numpy(sdx).to(DEVICE)
        cnt_t = torch.from_numpy(cnt).to(torch.int64).to(DEVICE)

        grad_ref = golden_batch_norm_elemt_backward(
            torch.from_numpy(go), torch.from_numpy(inp),
            torch.from_numpy(mean), torch.from_numpy(invstd),
            torch.from_numpy(weight), torch.from_numpy(sdy),
            torch.from_numpy(sdx), torch.from_numpy(cnt),
        ).to(DEVICE)

        grad_npu = ad_driving.batch_norm_elemt_backward(
            go_t, inp_t, mean_t, invstd_t, weight_t, sdy_t, sdx_t, cnt_t)

        # NaN position must propagate
        self.assertTrue(torch.isnan(grad_npu[0, 0, 0, 0]).item())
        # Non-NaN positions must match golden
        mask = ~torch.isnan(grad_ref)
        self.assertRtolEqual(grad_npu[mask], grad_ref[mask], 1e-3, 1e-3)

    def test_inf_propagation(self):
        """Inf in grad_output should propagate to grad_input, other positions match golden."""
        N, C, H, W = 4, 16, 8, 8
        go = np.random.randn(N, C, H, W).astype(np.float32)
        go[0, 0, 0, 0] = float('inf')
        inp = np.random.randn(N, C, H, W).astype(np.float32)
        mean = np.random.randn(C).astype(np.float32)
        invstd = np.random.rand(C).astype(np.float32) * 1.5 + 0.5
        weight = np.random.randn(C).astype(np.float32)
        sdy = np.random.randn(C).astype(np.float32) * 10
        sdx = np.random.randn(C).astype(np.float32) * 10
        cnt = np.full(C, float(N * H * W), dtype=np.float32)

        go_t = torch.from_numpy(go).to(DEVICE)
        inp_t = torch.from_numpy(inp).to(DEVICE)
        mean_t = torch.from_numpy(mean).to(DEVICE)
        invstd_t = torch.from_numpy(invstd).to(DEVICE)
        weight_t = torch.from_numpy(weight).to(DEVICE)
        sdy_t = torch.from_numpy(sdy).to(DEVICE)
        sdx_t = torch.from_numpy(sdx).to(DEVICE)
        cnt_t = torch.from_numpy(cnt).to(torch.int64).to(DEVICE)

        grad_ref = golden_batch_norm_elemt_backward(
            torch.from_numpy(go), torch.from_numpy(inp),
            torch.from_numpy(mean), torch.from_numpy(invstd),
            torch.from_numpy(weight), torch.from_numpy(sdy),
            torch.from_numpy(sdx), torch.from_numpy(cnt),
        ).to(DEVICE)

        grad_npu = ad_driving.batch_norm_elemt_backward(
            go_t, inp_t, mean_t, invstd_t, weight_t, sdy_t, sdx_t, cnt_t)

        # Inf position must propagate
        self.assertTrue(torch.isinf(grad_npu[0, 0, 0, 0]).item())
        # Non-Inf positions must match golden
        mask = ~torch.isinf(grad_ref)
        self.assertRtolEqual(grad_npu[mask], grad_ref[mask], 1e-3, 1e-3)


if __name__ == '__main__':
    run_tests()
