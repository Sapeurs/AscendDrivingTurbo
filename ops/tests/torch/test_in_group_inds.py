import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
import unittest
from torch_npu.testing.testcase import TestCase, run_tests
from ad_driving import in_group_inds

DEVICE_NAME = torch_npu.npu.get_device_name(0)[:10]

def generate_test_data(size: int, max_group_id: int, seed: int = 42):
    torch.manual_seed(seed)
    group_size = size // max_group_id
    remainder  = size % max_group_id
    group_inds = []
    for g in range(max_group_id):
        cnt = group_size + (1 if g < remainder else 0)
        group_inds.extend([g] * cnt)
    group_inds = torch.tensor(group_inds, dtype=torch.long)
    group_counter = {}
    expected = []
    for g in group_inds.tolist():
        idx = group_counter.get(g, 0)
        expected.append(idx)
        group_counter[g] = idx + 1
    expected = torch.tensor(expected, dtype=torch.long)

    return group_inds, expected

def gen_cpu_outputs(group_inds):   
    group_inds = group_inds.cpu()
    group_counter = {}
    expected = []
    for g in group_inds.tolist():
        idx = group_counter.get(g, 0)
        expected.append(idx)
        group_counter[g] = idx + 1
    expected = torch.tensor(expected, dtype=torch.long)  
    return expected

def gen_pure_pytorch_outputs(group_inds):
    N = group_inds.shape[0]
    counts = torch.bincount(group_inds)
    offsets = torch.cat([torch.tensor([0], device=group_inds.device), torch.cumsum(counts[:-1], dim=0)])
    global_idx = torch.arange(N, device=group_inds.device)
    _, inverse = torch.unique(group_inds, return_inverse=True)
    out_ids = (global_idx-offsets[inverse]).long()
    return out_ids

def gen_npu_output(group_inds):
    size = group_inds.shape[0]
    max_group_id = group_inds.max()
    return in_group_inds(group_inds, size, max_group_id)

class TestInGroupInds(TestCase):
    def test_npu_in_group_inds_basic(self, device="npu"):
        size = 98304
        max_group_id = 256
        group_inds, expected_cpu = generate_test_data(size, max_group_id)
        cpu_result = gen_cpu_outputs(group_inds)
        pure_pytorch_result = gen_pure_pytorch_outputs(group_inds.npu()).cpu()
        result = gen_npu_output(group_inds.npu()).cpu()      
        torch.npu.synchronize()
        self.assertRtolEqual(result.numpy(), cpu_result.numpy())
        self.assertRtolEqual(result.numpy(), pure_pytorch_result.numpy())

if __name__ == "__main__":
    run_tests()
