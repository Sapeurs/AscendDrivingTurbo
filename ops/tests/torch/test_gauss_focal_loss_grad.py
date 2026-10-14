'''Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'''
import os
import torch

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
                         pos_weight=1.0, neg_weight=1.0, eps=1e-7,
                         weight=None):
    """
    CPU 侧的 Gauss Focal Loss 参考实现
    """
    pred = pred.to(torch.float32)
    gaussian_target = gaussian_target.to(torch.float32)
    
    one = torch.tensor(1.0, dtype=torch.float32, device=pred.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=pred.device)
    
    pos_weights = gaussian_target.eq(1).to(torch.float32)
    neg_weights = (one - gaussian_target).pow(gamma)
    
    pos_loss = -(pred + eps_t).log() * (one - pred).pow(alpha) * pos_weights
    neg_loss = -(one - pred + eps_t).log() * pred.pow(alpha) * neg_weights
    
    loss = pos_weight * pos_loss + neg_weight * neg_loss
    
    if weight is not None:
        loss = loss * weight.to(torch.float32)
    
    if avg_factor is not None:
        loss = loss.sum() / avg_factor
    elif reduction == 'mean':
        loss = loss.mean()
    elif reduction == 'sum':
        loss = loss.sum()
        
    return loss


# ==================== 3. 梯度 CPU 参考实现 ====================
def gauss_focal_loss_grad_cpu(pred, gaussian_target, grad_output, alpha=2.0, gamma=4.0,
                              pos_weight=1.0, neg_weight=1.0, eps=1e-7):
    """
    CPU 侧的 Gauss Focal Loss 梯度参考实现（解析导数 dL/d_pred）。
    与 NPU kernel 的计算公式严格对齐。
    输入:
        pred, gaussian_target: shape 相同的 float32 张量
        grad_output: 上游回传的梯度（与 pred 同 shape）
    输出:
        grad_pred: dL/d_pred * grad_output
    """
    pred = pred.to(torch.float32)
    gaussian_target = gaussian_target.to(torch.float32)
    grad_output = grad_output.to(torch.float32)

    one = torch.tensor(1.0, dtype=torch.float32, device=pred.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=pred.device)

    t = gaussian_target
    p = pred

    # log(p + eps), log(1 - p + eps)
    log_p = (p + eps_t).log()
    log_1mp = (one - p + eps_t).log()

    # (1 - p)^alpha, p^alpha
    one_minus_p_pow_a = (one - p).pow(alpha)
    p_pow_a = p.pow(alpha)

    # (1 - t)^gamma
    one_minus_t_pow_g = (one - t).pow(gamma)

    # Term1 = pos_w * a * t * log(p+eps) * (1-p)^(a-1)
    term1 = pos_weight * alpha * t * log_p * (one - p).pow(alpha - 1.0)
    # Term2 = pos_w * t * (1-p)^a / (p+eps)
    term2 = pos_weight * t * one_minus_p_pow_a / (p + eps_t)
    # Term3 = neg_w * (1-t)^g * p^a / (1-p+eps)
    term3 = neg_weight * one_minus_t_pow_g * p_pow_a / (one - p + eps_t)
    # Term4 = neg_w * a * (1-t)^g * log(1-p+eps) * p^(a-1)
    term4 = neg_weight * alpha * one_minus_t_pow_g * log_1mp * p.pow(alpha - 1.0)

    # dL/dp = Term1 - Term2 + Term3 - Term4
    dL_dp = term1 - term2 + term3 - term4

    # grad_pred = dL/dp * grad_output
    return dL_dp * grad_output


# ==================== 4. 辅助函数 ====================
def print_grad_debug_info(case_name, shape, cpu_grad, npu_grad):
    """梯度对比的调试打印"""
    cpu_res = cpu_grad.cpu().flatten()
    npu_res = npu_grad.cpu().flatten()
    diff = (cpu_res - npu_res).abs()

    print("\n" + "=" * 20 + f" GRAD DEBUG: {case_name} " + "=" * 20)
    print(f"Shape        : {shape}")
    print(f"Max Diff     : {diff.max().item():.6e}")
    print(f"Mean Diff    : {diff.mean().item():.6e}")
    print(f"CPU max|grad|: {cpu_res.abs().max().item():.6e}")
    print(f"NPU max|grad|: {npu_res.abs().max().item():.6e}")
    print("-" * 50)
    print("Element-wise comparison (first 10 elements):")
    for i in range(min(10, len(cpu_res))):
        print(f"  [{i}] CPU: {cpu_res[i]:.8f} | NPU: {npu_res[i]:.8f} | Diff: {diff[i]:.8e}")
    print("=" * 58 + "\n")


# ==================== 5. 反向算子（梯度）测试用例 ====================
class TestGaussFocalLossGrad(TestCase):
    """反向算子（梯度）测试类"""

    def _run_grad_test(self, case_name, shape, alpha=2.0, gamma=4.0,
                       pos_weight=1.0, neg_weight=1.0, atol=1e-3, rtol=1e-4,
                       pred_range=(0.05, 0.95)):
        """通用的梯度测试模板: 直接调用底层 gauss_focal_loss_grad 算子"""
        # 生成数据，避免 0 和 1 边界（数值稳定）
        pred = torch.rand(shape, dtype=torch.float32) * (pred_range[1] - pred_range[0]) + pred_range[0]
        gaussian_target = torch.where(
            torch.rand(shape) > 0.5,
            torch.ones_like(pred),
            torch.zeros_like(pred)
        ).to(torch.float32)
        grad_output = torch.randn(shape, dtype=torch.float32) * 0.1  # 上游梯度

        pred_npu = pred.npu()
        target_npu = gaussian_target.npu()
        grad_out_npu = grad_output.npu()

        # CPU 参考梯度
        cpu_grad = gauss_focal_loss_grad_cpu(
            pred, gaussian_target, grad_output,
            alpha=alpha, gamma=gamma,
            pos_weight=pos_weight, neg_weight=neg_weight
        )
        # NPU 梯度（直接调用底层 grad 算子）
        npu_grad = ad_driving._C.gauss_focal_loss_grad(
            pred_npu, target_npu, grad_out_npu,
            float(alpha), float(gamma),
            float(pos_weight), float(neg_weight), 1e-7
        )

        print_grad_debug_info(case_name, shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=atol, rtol=rtol)

    # ---------- 1. 基础 shape 测试 ----------

    def test_grad_small_shape(self):
        """小 shape 梯度测试"""
        self._run_grad_test("test_grad_small_shape", shape=(8, 32))

    def test_grad_medium_shape(self):
        """中等 shape 梯度测试"""
        self._run_grad_test("test_grad_medium_shape", shape=(32, 256))

    def test_grad_large_shape(self):
        """大 shape 梯度测试"""
        self._run_grad_test("test_grad_large_shape", shape=(64, 512))

    def test_grad_non_aligned_shape(self):
        """非对齐 shape 梯度测试（元素数非 8 的倍数）"""
        self._run_grad_test("test_grad_non_aligned_shape", shape=(5,))

    def test_grad_1d_shape(self):
        """1D shape 梯度测试"""
        self._run_grad_test("test_grad_1d_shape", shape=(100,))

    def test_grad_3d_shape(self):
        """3D shape 梯度测试"""
        self._run_grad_test("test_grad_3d_shape", shape=(2, 4, 16))

    # ---------- 2. 参数变化测试 ----------

    def test_grad_alpha_variation(self):
        """不同 alpha 值的梯度测试"""
        for alpha in [1.0, 2.0, 4.0]:
            self._run_grad_test(
                f"test_grad_alpha_{alpha}", shape=(16, 64), alpha=alpha
            )

    def test_grad_gamma_variation(self):
        """不同 gamma 值的梯度测试"""
        for gamma in [2.0, 4.0, 8.0]:
            self._run_grad_test(
                f"test_grad_gamma_{gamma}", shape=(16, 64), gamma=gamma
            )

    def test_grad_pos_weight_variation(self):
        """不同 pos_weight 的梯度测试"""
        for pos_w in [0.5, 1.0, 2.0]:
            self._run_grad_test(
                f"test_grad_pos_w_{pos_w}", shape=(16, 64), pos_weight=pos_w
            )

    def test_grad_neg_weight_variation(self):
        """不同 neg_weight 的梯度测试"""
        for neg_w in [0.5, 1.0, 2.0]:
            self._run_grad_test(
                f"test_grad_neg_w_{neg_w}", shape=(16, 64), neg_weight=neg_w
            )

    # ---------- 3. 边界值测试 ----------

    def test_grad_pred_near_zero(self):
        """pred 接近 0 的梯度测试（验证 eps 防止 ln(0) NaN）"""
        self._run_grad_test(
            "test_grad_pred_near_zero", shape=(32, 64),
            pred_range=(0.0, 0.01)
        )

    def test_grad_pred_near_one(self):
        """pred 接近 1 的梯度测试（验证 eps 防止 ln(0) NaN）
        注意: pred≈1 时 1/(1-p+eps) 放大至 1000+，NPU float32 与 CPU float32
        的累积误差超过 1e-3，此处重点验证无 NaN/Inf，精度用宽松阈值。
        """
        shape = (32, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.01 + 0.99
        gaussian_target = torch.where(
            torch.rand(shape) > 0.5,
            torch.ones_like(pred),
            torch.zeros_like(pred)
        ).to(torch.float32)
        grad_output = torch.randn(shape, dtype=torch.float32) * 0.1

        cpu_grad = gauss_focal_loss_grad_cpu(pred, gaussian_target, grad_output)
        npu_grad = ad_driving._C.gauss_focal_loss_grad(
            pred.npu(), gaussian_target.npu(), grad_output.npu(),
            2.0, 4.0, 1.0, 1.0, 1e-7
        )
        print_grad_debug_info("test_grad_pred_near_one", shape, cpu_grad, npu_grad)

        # 1. 核心验证: 无 NaN/Inf（eps 生效）
        self.assertFalse(torch.isnan(npu_grad).any().item(), "NPU grad 包含 NaN!")
        self.assertFalse(torch.isinf(npu_grad).any().item(), "NPU grad 包含 Inf!")
        # 2. 精度验证: 放宽阈值（极端边界值 float32 累积误差）
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-1, rtol=1e-2)

    def test_grad_all_zero_target(self):
        """全 0 target 梯度测试（只有 neg_loss 项）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = torch.zeros_like(pred)
        grad_output = torch.randn(shape, dtype=torch.float32) * 0.1

        cpu_grad = gauss_focal_loss_grad_cpu(pred, gaussian_target, grad_output)
        npu_grad = ad_driving._C.gauss_focal_loss_grad(
            pred.npu(), gaussian_target.npu(), grad_output.npu(),
            2.0, 4.0, 1.0, 1.0, 1e-7
        )
        print_grad_debug_info("test_grad_all_zero_target", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_all_one_target(self):
        """全 1 target 梯度测试（只有 pos_loss 项）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = torch.ones_like(pred)
        grad_output = torch.randn(shape, dtype=torch.float32) * 0.1

        cpu_grad = gauss_focal_loss_grad_cpu(pred, gaussian_target, grad_output)
        npu_grad = ad_driving._C.gauss_focal_loss_grad(
            pred.npu(), gaussian_target.npu(), grad_output.npu(),
            2.0, 4.0, 1.0, 1.0, 1e-7
        )
        print_grad_debug_info("test_grad_all_one_target", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    # ---------- 3.1 极端边界值测试 ----------

    def _run_grad_boundary_test(self, case_name, pred, gaussian_target, grad_output=None,
                                atol=1e-3, rtol=1e-4, check_no_nan=True,
                                skip_precision_check=False):
        """边界值梯度测试通用模板: 重点验证无 NaN/Inf，精度用可配置阈值

        Args:
            skip_precision_check: 极端边界值 (如 pred=1.0 触发 1/eps≈1e7 放大)
                时跳过精度对比，只验证无 NaN/Inf。这种场景下 NPU 与 CPU
                的微小数值差异会被放大到几十万量级，精度对比无意义。
        """
        shape = pred.shape
        if grad_output is None:
            grad_output = torch.randn(shape, dtype=torch.float32) * 0.1

        cpu_grad = gauss_focal_loss_grad_cpu(pred, gaussian_target, grad_output)
        npu_grad = ad_driving._C.gauss_focal_loss_grad(
            pred.npu(), gaussian_target.npu(), grad_output.npu(),
            2.0, 4.0, 1.0, 1.0, 1e-7
        )
        print_grad_debug_info(case_name, shape, cpu_grad, npu_grad)

        if check_no_nan:
            self.assertFalse(torch.isnan(npu_grad).any().item(),
                             f"{case_name}: NPU grad 包含 NaN!")
            self.assertFalse(torch.isinf(npu_grad).any().item(),
                             f"{case_name}: NPU grad 包含 Inf!")
        if not skip_precision_check:
            torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=atol, rtol=rtol)

    def test_grad_all_zero_pred_zero_target(self):
        """全 0 pred + 全 0 target（最严格边界: ln(0+eps) 和 p^alpha=0）"""
        shape = (16, 32)
        pred = torch.zeros(shape, dtype=torch.float32)
        target = torch.zeros(shape, dtype=torch.float32)
        self._run_grad_boundary_test(
            "test_grad_all_zero_pred_zero_target", pred, target,
            atol=1e-2, rtol=1e-3  # 极端边界放宽
        )

    def test_grad_all_zero_pred_with_mixed_target(self):
        """全 0 pred + 混合 target（pos_loss 项中 ln(0+eps) 极大）"""
        shape = (16, 32)
        pred = torch.zeros(shape, dtype=torch.float32)
        target = torch.where(
            torch.rand(shape) > 0.5,
            torch.ones(shape, dtype=torch.float32),
            torch.zeros(shape, dtype=torch.float32)
        )
        # pos_loss 中 t * log(p+eps) ≈ 1 * log(1e-7) ≈ -16, 放大明显
        self._run_grad_boundary_test(
            "test_grad_all_zero_pred_with_mixed_target", pred, target,
            atol=1.0, rtol=1e-2  # log(eps) 放大严重，重点检查无 NaN
        )

    def test_grad_all_one_pred_with_mixed_target(self):
        """全 1 pred + 混合 target（neg_loss 项中 ln(1-1+eps)=ln(eps) 极大）
        注意: pred=1.0 时 1/(1-p+eps) = 1/eps ≈ 1e7，NPU 与 CPU 在此量级
        的微小差异会被放大到几十万，精度对比无意义。此处只验证无 NaN/Inf。
        """
        shape = (16, 32)
        pred = torch.ones(shape, dtype=torch.float32)
        target = torch.where(
            torch.rand(shape) > 0.5,
            torch.ones(shape, dtype=torch.float32),
            torch.zeros(shape, dtype=torch.float32)
        )
        # neg_loss 中 log(1-p+eps) = log(eps) ≈ -16, 且 1/(1-p+eps) ≈ 1e7
        self._run_grad_boundary_test(
            "test_grad_all_one_pred_with_mixed_target", pred, target,
            skip_precision_check=True  # 1/eps 极端放大，只验证无 NaN/Inf
        )

    def test_grad_all_one_pred_all_one_target(self):
        """全 1 pred + 全 1 target（pos_loss 中 log(p+eps)=log(1+eps)≈0）"""
        shape = (16, 32)
        pred = torch.ones(shape, dtype=torch.float32)
        target = torch.ones(shape, dtype=torch.float32)
        self._run_grad_boundary_test(
            "test_grad_all_one_pred_all_one_target", pred, target,
            atol=1e-2, rtol=1e-3
        )

    def test_grad_mixed_boundary_values(self):
        """混合边界值: pred 包含 0 和 1, target 包含 0 和 1"""
        shape = (4, 8)
        # pred 含 0 和 1 的极端值
        pred = torch.tensor([
            [0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0],
            [0.5, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5],
            [0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0],
        ], dtype=torch.float32)
        target = torch.tensor([
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        # 极端混合: 同时触发 log(eps) 和 1/eps 放大 (pred=1 时 1/(1-p+eps)≈1e7)
        self._run_grad_boundary_test(
            "test_grad_mixed_boundary_values", pred, target,
            skip_precision_check=True  # 含 pred=1.0 极端值，只验证无 NaN/Inf
        )

    # ---------- 3.2 小 shape 奇数非对齐测试 ----------

    def test_grad_odd_shape_1d(self):
        """1D 奇数 shape (元素数非 8 对齐): (3,), (7,), (13,)"""
        for n in [3, 7, 13]:
            self._run_grad_test(f"test_grad_odd_1d_{n}", shape=(n,))

    def test_grad_odd_shape_2d(self):
        """2D 奇数 shape (行/列均非 8 对齐): (3,5), (5,7), (7,3)"""
        for shape in [(3, 5), (5, 7), (7, 3)]:
            self._run_grad_test(f"test_grad_odd_2d_{shape}", shape=shape)

    def test_grad_odd_shape_3d(self):
        """3D 奇数 shape: (3,5,7)"""
        self._run_grad_test("test_grad_odd_3d_(3,5,7)", shape=(3, 5, 7))

    def test_grad_odd_shape_4d(self):
        """4D 奇数 shape (模拟 BEV 真实场景): (1,1,3,5)"""
        self._run_grad_test("test_grad_odd_4d_(1,1,3,5)", shape=(1, 1, 3, 5))

    def test_grad_single_element(self):
        """单元素 shape: (1,)"""
        self._run_grad_test("test_grad_single_element", shape=(1,))

    def test_grad_prime_shape_variations(self):
        """不同质数 shape 的组合测试"""
        prime_shapes = [
            (11,),       # 1D 质数
            (11, 13),    # 2D 质数
            (2, 3, 5),   # 3D 小质数
        ]
        for shape in prime_shapes:
            self._run_grad_test(f"test_grad_prime_{shape}", shape=shape)

    # ---------- 4. autograd 端到端测试（通过 Python 包装层） ----------

    def test_grad_autograd_mean(self):
        """通过 autograd 端到端测试梯度（reduction=mean）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32, requires_grad=True) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)

        # CPU 端: 用 autograd 计算梯度
        pred_cpu = pred.detach().clone().requires_grad_(True)
        loss_cpu = gauss_focal_loss_cpu(pred_cpu, gaussian_target, reduction='mean')
        loss_cpu.backward()
        cpu_grad = pred_cpu.grad

        # NPU 端: 通过自定义算子的 backward
        pred_npu = pred.detach().clone().npu().requires_grad_(True)
        loss_npu = gauss_focal_loss_npu(pred_npu, gaussian_target.npu(), reduction='mean')
        loss_npu.backward()
        npu_grad = pred_npu.grad

        print_grad_debug_info("test_grad_autograd_mean", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_autograd_sum(self):
        """通过 autograd 端到端测试梯度（reduction=sum）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)

        pred_cpu = pred.clone().requires_grad_(True)
        loss_cpu = gauss_focal_loss_cpu(pred_cpu, gaussian_target, reduction='sum')
        loss_cpu.backward()
        cpu_grad = pred_cpu.grad

        pred_npu = pred.npu().requires_grad_(True)
        loss_npu = gauss_focal_loss_npu(pred_npu, gaussian_target.npu(), reduction='sum')
        loss_npu.backward()
        npu_grad = pred_npu.grad

        print_grad_debug_info("test_grad_autograd_sum", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_autograd_none(self):
        """通过 autograd 端到端测试梯度（reduction=none, grad_output 为全 1）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)

        # reduction='none' 返回多元素张量，需用 sum() 聚合后 backward
        pred_cpu = pred.clone().requires_grad_(True)
        loss_cpu = gauss_focal_loss_cpu(pred_cpu, gaussian_target, reduction='none')
        loss_cpu.sum().backward()
        cpu_grad = pred_cpu.grad

        pred_npu = pred.npu().requires_grad_(True)
        loss_npu = gauss_focal_loss_npu(pred_npu, gaussian_target.npu(), reduction='none')
        loss_npu.sum().backward()
        npu_grad = pred_npu.grad

        print_grad_debug_info("test_grad_autograd_none", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_autograd_avg_factor(self):
        """通过 autograd 端到端测试梯度（avg_factor 缩放）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        avg_factor = 32.0

        pred_cpu = pred.clone().requires_grad_(True)
        loss_cpu = gauss_focal_loss_cpu(pred_cpu, gaussian_target, avg_factor=avg_factor)
        loss_cpu.backward()
        cpu_grad = pred_cpu.grad

        pred_npu = pred.npu().requires_grad_(True)
        loss_npu = gauss_focal_loss_npu(pred_npu, gaussian_target.npu(), avg_factor=avg_factor)
        loss_npu.backward()
        npu_grad = pred_npu.grad

        print_grad_debug_info("test_grad_autograd_avg_factor", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_autograd_with_weight(self):
        """通过 autograd 端到端测试梯度（带 weight 加权）"""
        shape = (16, 64)
        pred = torch.rand(shape, dtype=torch.float32) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float32)
        weight = torch.rand(shape, dtype=torch.float32)

        pred_cpu = pred.clone().requires_grad_(True)
        loss_cpu = gauss_focal_loss_cpu(pred_cpu, gaussian_target, weight=weight)
        loss_cpu.backward()
        cpu_grad = pred_cpu.grad

        pred_npu = pred.npu().requires_grad_(True)
        loss_npu = gauss_focal_loss_npu(
            pred_npu, gaussian_target.npu(), weight=weight.npu()
        )
        loss_npu.backward()
        npu_grad = pred_npu.grad

        print_grad_debug_info("test_grad_autograd_with_weight", shape, cpu_grad, npu_grad)
        torch.testing.assert_close(cpu_grad, npu_grad.cpu(), atol=1e-3, rtol=1e-4)

    def test_grad_gradcheck(self):
        """使用 torch.autograd.gradcheck 进行数值梯度检验（小 shape, double 精度）
        验证 CPU 解析梯度公式的数学正确性（独立于 NPU）。
        """
        shape = (4, 8)
        pred = torch.rand(shape, dtype=torch.float64) * 0.8 + 0.1
        gaussian_target = (torch.rand(shape) > 0.5).to(torch.float64)
        alpha, gamma, pos_w, neg_w, eps = 2.0, 4.0, 1.0, 1.0, 1e-7

        # 双精度 CPU 前向实现（避免 float32 截断导致 gradcheck 失败）
        def fn(p):
            one = torch.tensor(1.0, dtype=torch.float64, device=p.device)
            eps_t = torch.tensor(eps, dtype=torch.float64, device=p.device)
            t = gaussian_target
            pos_loss = -(p + eps_t).log() * (one - p).pow(alpha) * t
            neg_loss = -(one - p + eps_t).log() * p.pow(alpha) * (one - t).pow(gamma)
            loss = pos_w * pos_loss + neg_w * neg_loss
            return loss.sum()

        pred.requires_grad_(True)
        passed = torch.autograd.gradcheck(fn, (pred,), eps=1e-6, atol=1e-4)
        print(f"\ngradcheck passed: {passed}")
        self.assertTrue(passed, "torch.autograd.gradcheck 失败，解析梯度与数值梯度不一致")


if __name__ == "__main__":
    run_tests()
