"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

Tests for GetValidRatio (bool mask -> (B, 2) [valid_ratio_w, valid_ratio_h]).
"""
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import get_valid_ratio


def ref_get_valid_ratio(mask):
    """CPU 参考实现（mask 为 bool，~ 合法）。"""
    _, H, W = mask.shape
    valid_H = torch.sum(~mask[:, :, 0], 1)
    valid_W = torch.sum(~mask[:, 0, :], 1)
    valid_ratio_h = valid_H.float() / H
    valid_ratio_w = valid_W.float() / W
    return torch.stack([valid_ratio_w, valid_ratio_h], -1)


class TestGetValidRatio(TestCase):
    def test_bool_basic(self, device="npu"):
        mask = torch.zeros((2, 4, 6), dtype=torch.bool)
        cpu_out = ref_get_valid_ratio(mask).numpy()
        npu_out = get_valid_ratio(mask.npu()).cpu().numpy()
        torch.npu.synchronize()
        self.assertRtolEqual(npu_out, cpu_out)

    def test_bool_random(self, device="npu"):
        torch.manual_seed(82)
        mask = torch.rand(10, 400, 200) > 0.5  # bool mask
        cpu_out = ref_get_valid_ratio(mask).numpy()
        npu_out = get_valid_ratio(mask.npu()).cpu().numpy()
        print(cpu_out)
        print(npu_out)
        torch.npu.synchronize()
        try:
            self.assertRtolEqual(npu_out, cpu_out)
        except AssertionError:
            print("npu_out:\n", npu_out)
            print("cpu_out:\n", cpu_out)
            raise


if __name__ == "__main__":
    run_tests()
