# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from torch_npu.testing.testcase import TestCase, run_tests
import ad_driving


class TestPadReplicate(TestCase):
    seed = 42

    @classmethod
    def setUpClass(cls):
        np.random.seed(cls.seed)
        torch.manual_seed(cls.seed)

    def _cpu_golden_forward(self, x, pad_h_l, pad_h_r, pad_w_l, pad_w_r):
        N, C1, H, W, C0 = x.shape
        x_flat = x.reshape(N * C1, H, W, C0)
        y_flat = F.pad(x_flat, (0, 0, pad_w_l, pad_w_r, pad_h_l, pad_h_r), mode='replicate')
        HOut = H + pad_h_l + pad_h_r
        WOut = W + pad_w_l + pad_w_r
        return y_flat.reshape(N, C1, HOut, WOut, C0)

    def _cpu_golden_backward(self, x, grad_out, pad_h_l, pad_h_r, pad_w_l, pad_w_r):
        N, C1, H, W, C0 = x.shape
        HOut = H + pad_h_l + pad_h_r
        WOut = W + pad_w_l + pad_w_r
        x_flat = x.clone().requires_grad_(True)
        y_flat = x_flat.reshape(N * C1, H, W, C0)
        y_flat = F.pad(y_flat, (0, 0, pad_w_l, pad_w_r, pad_h_l, pad_h_r), mode='replicate')
        grad_out_flat = grad_out.clone().reshape(N * C1, HOut, WOut, C0)
        y_flat.backward(grad_out_flat)
        grad_x = x_flat.grad.reshape(N, C1, H, W, C0)
        return grad_x

    def _test_forward_backward(self, shape, pad):
        N, C1, H, W, C0 = shape
        pad_h_l, pad_h_r, pad_w_l, pad_w_r = pad
        HOut = H + pad_h_l + pad_h_r
        WOut = W + pad_w_l + pad_w_r

        torch.manual_seed(self.seed)
        x = torch.randn(shape, dtype=torch.float32)
        x_npu = x.npu()

        y_npu = ad_driving.pad_replicate(x_npu, pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        y_cpu = self._cpu_golden_forward(x.clone(), pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        self.assertRtolEqual(y_cpu.numpy(), y_npu.cpu().numpy())

        torch.manual_seed(self.seed + 100)
        x2 = torch.randn(shape, dtype=torch.float32)
        x_npu_grad = x2.clone().npu().requires_grad_(True)
        grad_out = torch.randn(N, C1, HOut, WOut, C0, dtype=torch.float32)
        y_npu = ad_driving.pad_replicate(x_npu_grad, pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        y_npu.backward(grad_out.npu())
        grad_x_cpu = self._cpu_golden_backward(x2.clone(), grad_out, pad_h_l, pad_h_r, pad_w_l, pad_w_r)
        self.assertRtolEqual(grad_x_cpu.numpy(), x_npu_grad.grad.cpu().numpy())

    def test_pad_1_1_1_1(self):
        for shape in [[6, 4, 600, 400, 8], [6, 4, 600, 10000, 8], [6, 8, 300, 200, 8]]:
            self._test_forward_backward(shape, (1, 1, 1, 1))

    def test_pad_1_1_2_2(self):
        for shape in [[6, 4, 600, 400, 8], [6, 4, 600, 10000, 8], [6, 8, 300, 200, 8]]:
            self._test_forward_backward(shape, (1, 1, 2, 2))


if __name__ == "__main__":
    run_tests()