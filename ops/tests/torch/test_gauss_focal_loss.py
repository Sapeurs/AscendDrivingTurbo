'''Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'''
import os
import time
import torch
import numpy as np

# 设置默认使用的 NPU 设备
os.environ.setdefault('ASCEND_VISIBLE_DEVICES', '0')

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

# ==================== 1. 导入测试对象 ====================
from ad_driving import gauss_focal_loss as gauss_focal_loss_npu
import ad_driving._C


# ==================== 2. CPU 参考实现基准 ====================
def gauss_focal_loss_cpu(pred, gaussian_target, alpha=2.0, gamma=4.0, 
                         reduction='mean', avg_factor=None, 
                         pos_weight=1.0, neg_weight=1.0, eps=1e-7, # 💡 对齐默认精度为 1e-7
                         weight=None):                             # 💡 补上 weight 参数
    """
    CPU 侧的 Gauss Focal Loss 参考实现，对齐 mmdet 的 reduction、avg_factor 以及 weight 逻辑
    """
    # 强制将输入转换为 float32，避免 double 导致的隐式提升
    pred = pred.to(torch.float32)
    gaussian_target = gaussian_target.to(torch.float32)
    
    # 将标量常数转为 float32 Tensor 参与计算
    one = torch.tensor(1.0, dtype=torch.float32, device=pred.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=pred.device)
    
    pos_weights = gaussian_target.eq(1).to(torch.float32)
    neg_weights = (one - gaussian_target).pow(gamma)
    
    pos_loss = -(pred + eps_t).log() * (one - pred).pow(alpha) * pos_weights
    neg_loss = -(one - pred + eps_t).log() * pred.pow(alpha) * neg_weights
    
    loss = pos_weight * pos_loss + neg_weight * neg_loss
    
    # 💡 增加：如果提供了 weight，进行逐元素/广播加权
    if weight is not None:
        loss = loss * weight.to(torch.float32)
    
    # Python 侧根据 mmdet 的标准规范处理 reduction 和 avg_factor
    if avg_factor is not None:
        loss = loss.sum() / avg_factor
    elif reduction == 'mean':
        loss = loss.mean()
    elif reduction == 'sum':
        loss = loss.sum()
        
    return loss


# ==================== 3. 辅助函数 ====================
def print_debug_info(case_name, shape, cpu_output, npu_output):
    """通用的失败/调试信息打印函数"""
    cpu_res = cpu_output.cpu().flatten()
    npu_res = npu_output.cpu().flatten()
    diff = (cpu_res - npu_res).abs()
    
    print("\n" + "=" * 20 + f" DEBUG: {case_name} " + "=" * 20)
    print(f"Shape        : {shape}")
    print(f"Max Diff     : {diff.max().item():.6e}")
    print(f"Mean Diff    : {diff.mean().item():.6e}")
    print("-" * 50)
    print("Element-wise comparison (first 10 elements):")
    for i in range(min(10, len(cpu_res))):
        print(f"  [{i}] CPU: {cpu_res[i]:.8f} | NPU: {npu_res[i]:.8f} | Diff: {diff[i]:.8e}")
    print("=" * 54 + "\n")


def benchmark_gauss_focal_loss(shape=(32, 256), iter_nums=100):
    """基准测试函数：对比 CPU 和 NPU 耗时"""
    print(f"\n{'='*15} Benchmarking Shape: {shape} {'='*15}")
    
    # 准备数据
    pred = torch.rand(shape, dtype=torch.float32)
    gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
    
    # 1. CPU 耗时测试
    start = time.time()
    for _ in range(iter_nums):
        _ = gauss_focal_loss_cpu(pred, gaussian_target)
    cpu_time = (time.time() - start) / iter_nums
    print(f"CPU Average Time: {cpu_time * 1000:.4f} ms")
    
    # 2. NPU 耗时测试
    pred_npu = pred.npu()
    target_npu = gaussian_target.npu()
    
    # 预热
    for _ in range(10):
        _ = gauss_focal_loss_npu(pred_npu, target_npu)
    torch.npu.synchronize()
    
    # 正式测试
    start = time.time()
    for _ in range(iter_nums):
        _ = gauss_focal_loss_npu(pred_npu, target_npu)
    torch.npu.synchronize()
    npu_time = (time.time() - start) / iter_nums
    print(f"NPU Average Time: {npu_time * 1000:.4f} ms")
    print(f"Speedup: {cpu_time / (npu_time + 1e-9):.2f}x")
    print("=" * 50)


# ==================== 4. 测试用例类 ====================
class TestGaussFocalLoss(TestCase):

    def test_gauss_focal_loss_base1(self):
        """基础用例 1"""
        shapes = [(10, 100000)]
        for shape in shapes:
            pred = torch.rand(shape, dtype=torch.float32)
            gaussian_target = torch.where(
                torch.rand(shape) > 0.5,
                torch.ones_like(pred),
                torch.zeros_like(pred)
            ).to(torch.float32)
            
            pred_npu = pred.npu()
            target_npu = gaussian_target.npu()
            
            cpu_output = gauss_focal_loss_cpu(pred, gaussian_target)
            npu_output = gauss_focal_loss_npu(pred_npu, target_npu)
            
            print_debug_info("test_gauss_focal_loss_base1", shape, cpu_output, npu_output)
            torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    def test_gauss_focal_loss_base2(self):
        """基础用例 2"""
        shapes = [(32, 256)]
        for shape in shapes:
            pred = torch.rand(shape, dtype=torch.float32)
            gaussian_target = torch.where(
                torch.rand(shape) > 0.5,
                torch.ones_like(pred),
                torch.zeros_like(pred)
            ).to(torch.float32)
            
            pred_npu = pred.npu()
            target_npu = gaussian_target.npu()
            
            cpu_output = gauss_focal_loss_cpu(pred, gaussian_target)
            npu_output = gauss_focal_loss_npu(pred_npu, target_npu)
            
            print_debug_info(f"test_gauss_focal_loss_base2 (Shape={shape})", shape, cpu_output, npu_output)
            torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    def test_gauss_focal_loss_weights(self):
        """权重系数测试用例"""
        weight_pairs = [
            (0.5, 0.5),
            (2.0, 1.0),
        ]
        shape = (8, 128)
        for pos_w, neg_w in weight_pairs:
            pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
            gaussian_target = torch.where(
                torch.rand(shape) > 0.5,
                torch.ones_like(pred),
                torch.zeros_like(pred)
            ).to(torch.float32)
            
            pred_npu = pred.npu()
            target_npu = gaussian_target.npu()
            
            cpu_output = gauss_focal_loss_cpu(
                pred, gaussian_target, pos_weight=pos_w, neg_weight=neg_w
            )
            npu_output = gauss_focal_loss_npu(
                pred_npu, target_npu, pos_weight=pos_w, neg_weight=neg_w
            )
            
            print_debug_info(f"test_gauss_focal_loss_weights (pos_w={pos_w}, neg_w={neg_w})", shape, cpu_output, npu_output)
            torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    def test_gauss_focal_loss_large_shape(self):
        """超大体积 Shape 稳定性与精度溢出边界测试"""
        shape = (10000, 100000)
        pred = torch.rand(shape, dtype=torch.float32)
        gaussian_target = torch.where(
            torch.rand(shape) > 0.5,
            torch.ones_like(pred),
            torch.zeros_like(pred)
        ).to(torch.float32)
        
        pred_npu = pred.npu()
        target_npu = gaussian_target.npu()
        
        cpu_output = gauss_focal_loss_cpu(pred, gaussian_target)
        npu_output = gauss_focal_loss_npu(pred_npu, target_npu)
        
        print_debug_info("test_gauss_focal_loss_large_shape", shape, cpu_output, npu_output)
        torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    # ==================== 针对 Python 层包装逻辑的测试用例 ====================
    
    def test_gauss_focal_loss_keyword_arguments(self):
        """测试关键字参数传参（确保支持 avg_factor、weight 关键字调用）"""
        shape = (4, 64)
        pred = torch.rand(shape, dtype=torch.float32)
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        weight = torch.rand(shape, dtype=torch.float32)
        
        # 💡 同时传入 avg_factor 和 weight 关键字，模拟 BEV 等算法头最严苛的真实调用场景
        try:
            npu_output = gauss_focal_loss_npu(
                pred=pred.npu(), 
                gaussian_target=gaussian_target.npu(), 
                avg_factor=2.0,
                weight=weight.npu()
            )
        except TypeError as e:
            self.fail(f"关键字传参测试失败，包装函数无法支持外部传参: {e}")
            
        cpu_output = gauss_focal_loss_cpu(pred, gaussian_target, avg_factor=2.0, weight=weight)
        torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    def test_gauss_focal_loss_avg_factor(self):
        """测试各种不同的 avg_factor 值能否正确缩放均分结果"""
        shape = (16, 128)
        pred = torch.rand(shape, dtype=torch.float32)
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        
        for avg_f in [1.0, 15.5, 512.0]:
            cpu_output = gauss_focal_loss_cpu(pred, gaussian_target, avg_factor=avg_f)
            npu_output = gauss_focal_loss_npu(pred.npu(), gaussian_target.npu(), avg_factor=avg_f)
            
            print_debug_info(f"test_avg_factor_{avg_f}", shape, cpu_output, npu_output)
            torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    def test_gauss_focal_loss_reductions(self):
        """测试三种标准 reduction 模式 ('mean', 'sum', 'none')"""
        shape = (8, 32)
        pred = torch.rand(shape, dtype=torch.float32)
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        
        for mode in ['mean', 'sum', 'none']:
            cpu_output = gauss_focal_loss_cpu(pred, gaussian_target, reduction=mode)
            npu_output = gauss_focal_loss_npu(pred.npu(), gaussian_target.npu(), reduction=mode)
            
            print_debug_info(f"test_reduction_{mode}", shape, cpu_output, npu_output)
            torch.testing.assert_close(cpu_output, npu_output.cpu(), atol=1e-3, rtol=1e-4)

    # ==================== 💡 新增：针对 weight 的全面测试用例 ====================

    def test_gauss_focal_loss_with_weight(self):
        """新增用例 4：测试多维度、多种类型的 weight 矩阵加权是否正确"""
        shape = (16, 256)
        pred = torch.rand(shape, dtype=torch.float32)
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        
        # 测试场景 A: Element-wise Weight (与输入 Shape 完全相同的随机权重图)
        weight_element = torch.rand(shape, dtype=torch.float32)
        cpu_out_elem = gauss_focal_loss_cpu(pred, gaussian_target, weight=weight_element)
        npu_out_elem = gauss_focal_loss_npu(pred.npu(), gaussian_target.npu(), weight=weight_element.npu())
        
        print_debug_info("test_weight_element_wise", shape, cpu_out_elem, npu_out_elem)
        torch.testing.assert_close(cpu_out_elem, npu_out_elem.cpu(), atol=1e-3, rtol=1e-4)
        
        # 测试场景 B: Row-wise Broadcasting Weight (广播机制，在某一个轴上进行按行/按通道加权)
        weight_broadcast = torch.rand((shape[0], 1), dtype=torch.float32) # shape: (16, 1)
        cpu_out_broad = gauss_focal_loss_cpu(pred, gaussian_target, weight=weight_broadcast)
        npu_out_broad = gauss_focal_loss_npu(pred.npu(), gaussian_target.npu(), weight=weight_broadcast.npu())
        
        print_debug_info("test_weight_broadcasting", shape, cpu_out_broad, npu_out_broad)
        torch.testing.assert_close(cpu_out_broad, npu_out_broad.cpu(), atol=1e-3, rtol=1e-4)

        # 测试场景 C: weight 与 reduction='none' 联用（输出格式为矩阵形式）
        cpu_out_none = gauss_focal_loss_cpu(pred, gaussian_target, reduction='none', weight=weight_element)
        npu_out_none = gauss_focal_loss_npu(pred.npu(), gaussian_target.npu(), reduction='none', weight=weight_element.npu())
        
        print_debug_info("test_weight_with_reduction_none", shape, cpu_out_none, npu_out_none)
        torch.testing.assert_close(cpu_out_none, npu_out_none.cpu(), atol=1e-3, rtol=1e-4)

    def test_benchmark(self):
        """执行性能对比基准测试"""
        benchmark_gauss_focal_loss(shape=(32, 256), iter_nums=200)
        benchmark_gauss_focal_loss(shape=(64, 512), iter_nums=200)


if __name__ == "__main__":
    run_tests()
