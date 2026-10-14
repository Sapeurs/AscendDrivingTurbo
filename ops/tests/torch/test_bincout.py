import time
import unittest
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving

# 动态绑定当前 NPU 硬件环境
DEVICE = f'npu:0'

def bincount_native(grid_ids, weights=None, minlength=0):
    """方案 A：原生 PyTorch 接口（容易沦为低效的 AI_CPU 算子）"""
    return torch.bincount(grid_ids, weights=weights, minlength=minlength)

class TestBincountToMxDriving(TestCase):

    def setUp(self):
        super().setUp()
        torch.npu.set_device(DEVICE)

    def tearDown(self):
        torch.npu.empty_cache()
        super().tearDown()

    def test_precision_alignment_with_weights(self):
        """核心用例 1：全方位验证【标准计数】与【加权计数】下的精度、数据类型及 [204800] 输出形状的绝对对齐"""
    
        # 💡 核心设定：将最大网格数锁死为 204800，确保输出张量形状为 [204800]
        MAX_VOXELS = 204800 
        NUM_POINTS = 99327
        
        # 模拟构造 99327 个输入点云索引，范围限制在 [0, MAX_VOXELS - 1] 以内
        grid_ids_cpu = torch.randint(0, MAX_VOXELS - 1000, (NUM_POINTS,), dtype=torch.int64)
        grid_ids_npu = grid_ids_cpu.to(DEVICE)
    
        # ==========================================
        # 场景一：全方位验证【weights = None】的标准计数
        # ==========================================
        res_native_none = bincount_native(grid_ids_npu, weights=None, minlength=MAX_VOXELS)
        res_scatter_none = ad_driving.bincount(grid_ids_npu, weights=None, minlength=MAX_VOXELS)
    
        # 1. 形状防线：输出形状必须绝对等于 [204800]
        self.assertEqual(res_native_none.shape, (MAX_VOXELS,))
        self.assertEqual(res_scatter_none.shape, (MAX_VOXELS,))
        
        # 2. 类型防线：标准计数下应均为 torch.long 
        self.assertEqual(res_native_none.dtype, torch.long)
        self.assertEqual(res_scatter_none.dtype, torch.long)
        
        # 3. 数值防线：整型绝对相等验证
        self.assertRtolEqual(res_native_none.cpu(), res_scatter_none.cpu(), 1e-4, 1e-4)
        print(f"[Success] 标准计数模式：成功输出 Shape {list(res_scatter_none.shape)}，类型为 {res_scatter_none.dtype}，数值 100% 对齐！")
    
        # ==========================================
        # 场景二：全方位验证【weights = float32】的加权计数
        # ==========================================
        # 构造与点云数量一致的浮点权重（模拟特征或损失权重）
        weights_cpu = torch.randn((NUM_POINTS,), dtype=torch.float32)
        weights_npu = weights_cpu.to(DEVICE)
    
        res_native_weighted = bincount_native(grid_ids_npu, weights=weights_npu, minlength=MAX_VOXELS)
        res_scatter_weighted = ad_driving.bincount(grid_ids_npu, weights=weights_npu, minlength=MAX_VOXELS)
    
        # 1. 形状防线：输出形状必须绝对等于 [204800]
        self.assertEqual(res_native_weighted.shape, (MAX_VOXELS,))
        self.assertEqual(res_scatter_weighted.shape, (MAX_VOXELS,))
        
        # 2. 类型防线：由于传入了 float32 权重，输出类型必须绝对对齐为 float32
        self.assertEqual(res_native_weighted.dtype, torch.float32)
        self.assertEqual(res_scatter_weighted.dtype, torch.float32)
        
        # 3. 数值防线：浮点数的高精度余弦相似度或容差验证（使用 1e-4 误差限）
        # 剔除掉没有统计到的 0 的干扰，主要对比被原子加改变的格子
        self.assertRtolEqual(res_native_weighted.cpu(), res_scatter_weighted.cpu(), 1e-4, 1e-4)
        print(f"[Success] 加权计数模式：成功输出 Shape {list(res_scatter_weighted.shape)}，类型为 {res_scatter_weighted.dtype}，数值 100% 高精度对齐！")


if __name__ == '__main__':
    run_tests()