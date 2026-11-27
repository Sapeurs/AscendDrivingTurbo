"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

pos2posemb2d 算子测试（MV2DFusionTransformer MixedCrossAttention.pos2posemb2d 同构实现）。
运行（在已安装 ad_driving 的 NPU 环境）：cd tests/torch && python test_pos2posemb2d.py
"""
import math

import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import npu_pos2posemb2d


@golden_data_cache(__file__)
def cpu_gen_inputs(shape, mode="uniform01", seed=42):
    np.random.seed(seed)
    if mode == "uniform01":
        data = np.random.uniform(0.0, 1.0, shape).astype(np.float32)
    elif mode == "uniform11":
        data = np.random.uniform(-1.0, 1.0, shape).astype(np.float32)
    elif mode == "randn":
        data = (np.random.randn(*shape) * 2.0).astype(np.float32)
    elif mode == "zeros":
        data = np.zeros(shape, dtype=np.float32)
    elif mode == "half":
        data = np.full(shape, 0.5, dtype=np.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return torch.from_numpy(data).to(torch.float32)


def cpu_pos2posemb2d(pos, num_pos_feats, temperature=20.0):
    """参考实现：与 mv2dfusion_transformer.py MixedCrossAttention.pos2posemb2d 逐行等价。"""
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb


def cpu_gen_outputs(pos, num_pos_feats, temperature=20.0):
    return cpu_pos2posemb2d(pos, num_pos_feats, temperature).numpy()


def cpu_gen_grads(pos, num_pos_feats, temperature=20.0):
    """CPU autograd golden：dL/dpos（输出逐元素求和的梯度）。"""
    ref = pos.detach().clone().requires_grad_(True)
    out = cpu_pos2posemb2d(ref, num_pos_feats, temperature)
    grad_out = torch.randn(out.shape, dtype=torch.float32)
    out.backward(grad_out)
    return ref.grad.numpy(), grad_out.numpy()


class TestPos2posemb2d(TestCase):
    seed = 42
    torch.manual_seed(seed)

    # ---- 基础 shape ----

    def test_2d_basic(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 32, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 32, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_2d_n128(self, device="npu"):
        pos = cpu_gen_inputs((1, 8, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 128, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 128, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_4d_ptsq(self, device="npu"):
        # pts_q 真实形态 key_points: [B, n_q, 13, 2], num_pos_feats=16
        pos = cpu_gen_inputs((2, 5, 13, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- 真实业务规模（多核）----

    def test_ptsq_real_shape(self, device="npu"):
        pos = cpu_gen_inputs((1, 1131, 13, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_ptsk_real_shape(self, device="npu"):
        pos = cpu_gen_inputs((1, 2048, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 128, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 128, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- num_pos_feats 扫描（含非 8 倍数走慢路径）----

    def _run_num_feats(self, n):
        pos = cpu_gen_inputs((2, 8, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, n, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), n, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_num_feats_2(self, device="npu"):
        self._run_num_feats(2)

    def test_num_feats_6(self, device="npu"):
        self._run_num_feats(6)

    def test_num_feats_10(self, device="npu"):
        self._run_num_feats(10)

    def test_num_feats_16(self, device="npu"):
        self._run_num_feats(16)

    def test_num_feats_128(self, device="npu"):
        self._run_num_feats(128)

    def test_num_feats_256(self, device="npu"):
        self._run_num_feats(256)

    # ---- temperature 扫描 ----

    def _run_temperature(self, temperature):
        pos = cpu_gen_inputs((2, 8, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 64, temperature)
        npu_out = npu_pos2posemb2d(pos.npu(), 64, temperature).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_temperature_20(self, device="npu"):
        self._run_temperature(20.0)

    def test_temperature_10000(self, device="npu"):
        self._run_temperature(10000.0)

    # ---- 数据分布 ----

    def test_zeros_input(self, device="npu"):
        pos = cpu_gen_inputs((2, 6, 2), "zeros")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_half_input(self, device="npu"):
        pos = cpu_gen_inputs((2, 6, 2), "half")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_negative_input(self, device="npu"):
        pos = cpu_gen_inputs((2, 6, 2), "uniform11")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_wide_range_input(self, device="npu"):
        # 大坐标（如原始米制点云位置）：sin 参数可达数百 rad，放宽至 1e-3
        pos = cpu_gen_inputs((2, 6, 2), "randn")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out, prec=1e-3)

    # ---- 布局 / 分核边界 ----

    def test_non_contiguous_input(self, device="npu"):
        pos = cpu_gen_inputs((2, 8, 2), "uniform01").transpose(0, 1)  # (8, 2, 2) 非连续
        cpu_out = cpu_gen_outputs(pos.contiguous(), 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_multi_core_odd_tail(self, device="npu"):
        pos = cpu_gen_inputs((4097, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_single_row(self, device="npu"):
        pos = cpu_gen_inputs((1, 2), "uniform01")
        cpu_out = cpu_gen_outputs(pos, 16, 20.0)
        npu_out = npu_pos2posemb2d(pos.npu(), 16, 20.0).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- 反传 ----

    def test_backward_small(self, device="npu"):
        pos = cpu_gen_inputs((3, 7, 2), "uniform01")
        cpu_grad, grad_out = cpu_gen_grads(pos, 16, 20.0)
        npu_pos = pos.npu().requires_grad_(True)
        npu_out = npu_pos2posemb2d(npu_pos, 16, 20.0)
        npu_out.backward(torch.from_numpy(grad_out).npu())
        npu_grad = npu_pos.grad.cpu().numpy()
        self.assertRtolEqual(npu_grad, cpu_grad)

    def test_backward_batch(self, device="npu"):
        pos = cpu_gen_inputs((2, 64, 13, 2), "uniform01")
        cpu_grad, grad_out = cpu_gen_grads(pos, 16, 20.0)
        npu_pos = pos.npu().requires_grad_(True)
        npu_out = npu_pos2posemb2d(npu_pos, 16, 20.0)
        npu_out.backward(torch.from_numpy(grad_out).npu())
        npu_grad = npu_pos.grad.cpu().numpy()
        self.assertRtolEqual(npu_grad, cpu_grad)

    # ---- 异常路径 ----

    def test_odd_num_pos_feats_raises(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 2), "uniform01")
        with self.assertRaises(ValueError):
            npu_pos2posemb2d(pos.npu(), 15, 20.0)

    def test_num_pos_feats_too_large_raises(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 2), "uniform01")
        with self.assertRaises(ValueError):
            npu_pos2posemb2d(pos.npu(), 1025, 20.0)

    def test_last_dim_mismatch_raises(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 3), "uniform01")
        with self.assertRaises(ValueError):
            npu_pos2posemb2d(pos.npu(), 16, 20.0)

    def test_fp16_dtype_raises(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 2), "uniform01").to(torch.float16)
        with self.assertRaises(TypeError):
            npu_pos2posemb2d(pos.npu(), 16, 20.0)

    def test_non_positive_temperature_raises(self, device="npu"):
        pos = cpu_gen_inputs((2, 4, 2), "uniform01")
        with self.assertRaises(ValueError):
            npu_pos2posemb2d(pos.npu(), 16, 0.0)


if __name__ == "__main__":
    run_tests()
