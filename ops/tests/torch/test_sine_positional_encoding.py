"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
import os
import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import npu_sine_positional_encoding


@golden_data_cache(__file__)
def cpu_gen_inputs(b, h, w, mask_type="zeros"):
    if mask_type == "zeros":
        mask = np.zeros((b, h, w), dtype=np.float32)
    elif mask_type == "ones":
        mask = np.ones((b, h, w), dtype=np.float32)
    elif mask_type == "random":
        # 显式指定 dtype=np.float32，避免先生成 int 再转换
        mask = np.random.randint(0, 2, (b, h, w)).astype(np.float32)
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")
    # 确保转换为 torch 张量后 dtype 仍然是 float32
    tensor = torch.from_numpy(mask).to(torch.float32)
    return tensor


@golden_data_cache(__file__)
def cpu_gen_outputs(mask, num_feats, temperature=10000.0, scale=6.283185307179586,
                    offset=0.0, eps=1e-6, normalize=True):
    """Reference implementation matching mmdet SinePositionalEncoding."""
    b, h, w = mask.shape
    mask = mask.to(torch.float32)
    not_mask = 1 - mask
    y_embed = not_mask.cumsum(1, dtype=torch.float32)
    x_embed = not_mask.cumsum(2, dtype=torch.float32)
    if normalize:
        y_embed = (y_embed + offset) / (y_embed[:, -1:, :] + eps) * scale
        x_embed = (x_embed + offset) / (x_embed[:, :, -1:] + eps) * scale
    dim_t = torch.arange(num_feats, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / num_feats)
    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = torch.stack([pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()], dim=4)
    pos_x = pos_x.view(b, h, w, -1)
    pos_y = torch.stack([pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()], dim=4)
    pos_y = pos_y.view(b, h, w, -1)
    pos = torch.cat([pos_y, pos_x], dim=3).permute(0, 3, 1, 2).contiguous()
    return pos.numpy()


class TestSinePositionalEncoding(TestCase):
    seed = 42
    torch.manual_seed(seed)

    # ---- Basic shape tests ----

    def test_small_2x4x4(self, device="npu"):
        mask = cpu_gen_inputs(2, 4, 4, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_small_1x8x8(self, device="npu"):
        mask = cpu_gen_inputs(1, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 64)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 64, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_medium_4x16x16(self, device="npu"):
        mask = cpu_gen_inputs(4, 16, 16, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_large_8x32x64(self, device="npu"):
        mask = cpu_gen_inputs(8, 32, 64, "zeros")
        cpu_out = cpu_gen_outputs(mask, 128)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 128, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_large_2x128x128(self, device="npu"):
        mask = cpu_gen_inputs(2, 128, 128, "zeros")
        cpu_out = cpu_gen_outputs(mask, 256)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 256, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- num_feats variation ----

    def test_num_feats_16(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 16)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 16, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_num_feats_64(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 64)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 64, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_num_feats_128(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 128)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 128, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- Mask patterns ----

    def test_mask_all_ones(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "ones")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_mask_random(self, device="npu"):
        mask = cpu_gen_inputs(4, 16, 16, "random")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_mask_random_large(self, device="npu"):
        mask = cpu_gen_inputs(2, 64, 64, "random")
        cpu_out = cpu_gen_outputs(mask, 64)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 64, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- normalize=False ----

    def test_no_normalize_zeros(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32, normalize=False)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, False
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_no_normalize_random(self, device="npu"):
        mask = cpu_gen_inputs(4, 16, 16, "random")
        cpu_out = cpu_gen_outputs(mask, 32, normalize=False)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, False
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- Attribute variations ----

    def test_custom_temperature(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32, temperature=500.0)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 500.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_custom_scale(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32, scale=3.141592653589793)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 3.141592653589793, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_custom_offset(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32, offset=1.0)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 1.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_custom_eps(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32, eps=1e-3)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-3, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    # ---- Edge cases ----

    def test_single_batch(self, device="npu"):
        mask = cpu_gen_inputs(1, 4, 4, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_non_square_hw(self, device="npu"):
        mask = cpu_gen_inputs(2, 16, 8, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_non_square_hw_tall(self, device="npu"):
        mask = cpu_gen_inputs(2, 8, 16, "zeros")
        cpu_out = cpu_gen_outputs(mask, 32)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 32, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_batch_1_large_hw(self, device="npu"):
        mask = cpu_gen_inputs(1, 64, 64, "random")
        cpu_out = cpu_gen_outputs(mask, 64)
        npu_out = npu_sine_positional_encoding(
            mask.npu(), 64, 10000.0, 6.283185307179586, 0.0, 1e-6, True
        ).cpu().numpy()
        self.assertRtolEqual(npu_out, cpu_out)


if __name__ == "__main__":
    run_tests()