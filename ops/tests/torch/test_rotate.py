import unittest
 
import numpy as np
import math
import torch
import torch.nn.functional as F
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
 
import ad_driving
 
 
DEVICE_NAME = torch_npu.npu.get_device_name(0)[:10]
 
def gen_inputs(shape, dtype):
    x = np.random.rand(*shape).astype(dtype)
    x = torch.from_numpy(x)
    return x
 
def rotate(x, y, angle):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    res_x = x * cos_a - y * sin_a
    res_y = x * sin_a + y * cos_a
    return res_x, res_y
 
class TestRotate(TestCase):  
    def test_rotate(self, device="npu"):
        n = 1000
        x = gen_inputs([n], np.float32)
        y = gen_inputs([n], np.float32)
        angle = 10
        res_x, res_y = rotate(x, y, angle)
        res_x_npu, res_y_npu = ad_driving.npu_rotate(x.npu(), y.npu(), angle)
        self.assertRtolEqual(res_x_npu, res_x, 1e-5, 1e-5)
        self.assertRtolEqual(res_y_npu, res_y, 1e-5, 1e-5)
 
 
if __name__ == "__main__":
    run_tests()