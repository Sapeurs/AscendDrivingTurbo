import unittest

import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import solve_triangular


@golden_data_cache(__file__)
def gen_triangular_matrix(n, upper, unitriangular, batch_size=1):
    """生成三角矩阵A"""
    np.random.seed(42)
    A = np.zeros((batch_size, n, n), dtype=np.float32)
    for b in range(batch_size):
        for i in range(n):
            for j in range(n):
                if upper:
                    if i <= j:
                        A[b, i, j] = np.random.uniform(0.5, 1.0)
                else:
                    if i >= j:
                        A[b, i, j] = np.random.uniform(0.5, 1.0)
            if unitriangular:
                A[b, i, i] = 1.0
            else:
                A[b, i, i] = np.random.uniform(0.5, 1.0)
    return A


@golden_data_cache(__file__)
def gen_random_matrix_b(n, k, left, batch_size=1):
    """生成随机矩阵B"""
    np.random.seed(43)
    if left:
        shape = (batch_size, n, k)
    else:
        shape = (batch_size, k, n)
    return np.random.uniform(0.5, 1.0, shape).astype(np.float32)


@golden_data_cache(__file__)
def cpu_solve_triangular(A, B, upper, left, unitriangular):
    """CPU参考实现: 使用numpy.linalg.solve"""
    A_np = A.cpu().numpy()
    B_np = B.cpu().numpy()
    batch_size = A_np.shape[0]
    
    X_np = np.zeros_like(B_np)
    
    for b in range(batch_size):
        A_mat = A_np[b]
        B_mat = B_np[b]
        
        if left:
            if upper:
                A_work = np.copy(A_mat)
                for i in range(A_mat.shape[0]):
                    for j in range(i):
                        A_work[i, j] = 0
            else:
                A_work = np.copy(A_mat)
                for i in range(A_mat.shape[0]):
                    for j in range(i + 1, A_mat.shape[1]):
                        A_work[i, j] = 0
            
            if unitriangular:
                for i in range(A_mat.shape[0]):
                    A_work[i, i] = 1.0
            
            X = np.linalg.solve(A_work, B_mat)
        else:
            if upper:
                A_work = np.copy(A_mat)
                for i in range(A_mat.shape[0]):
                    for j in range(i):
                        A_work[i, j] = 0
            else:
                A_work = np.copy(A_mat)
                for i in range(A_mat.shape[0]):
                    for j in range(i + 1, A_mat.shape[1]):
                        A_work[i, j] = 0
            
            if unitriangular:
                for i in range(A_mat.shape[0]):
                    A_work[i, i] = 1.0
            
            X = np.linalg.solve(A_work.T, B_mat.T).T
        
        X_np[b] = X
    
    return torch.from_numpy(X_np)


class TestSolveTriangular(TestCase):
    def test_solve_triangular_upper_left(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_lower_left(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_upper_right(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=False, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=False, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_lower_right(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=False, unitriangular=False)
        result = solve_triangular(A, B, upper=False, left=False, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_unitriangular_upper_left(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=True, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=True)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=True)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_unitriangular_lower_left(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=True, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=True, unitriangular=True)
        result = solve_triangular(A, B, upper=False, left=True, unitriangular=True)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_batch(self, device="npu"):
        n, k, batch_size = 4, 3, 2
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=batch_size)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=batch_size)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_large_matrix(self, device="npu"):
        n, k = 16, 8
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_fp16(self, device="npu"):
        n, k = 6, 5
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1).astype(np.float16)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1).astype(np.float16)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        A_fp32 = A.float()
        B_fp32 = B.float()
        cpu_result = cpu_solve_triangular(A_fp32, B_fp32, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        npu_result_np = result.cpu().numpy()
        cpu_result_np = cpu_result.half().numpy()
        is_pass = np.allclose(npu_result_np, cpu_result_np, rtol=0.02, atol=0.01)
        self.assertTrue(is_pass, f"Float16 precision tolerance exceeded")

    def test_solve_triangular_vector(self, device="npu"):
        n = 4
        k = 1
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_3d_batch(self, device="npu"):
        batch_size = 2
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=False, batch_size=batch_size)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=batch_size)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_small_batch(self, device="npu"):
        n, k = 3, 2
        for batch_size in [2, 3, 4]:
            A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=batch_size)
            B_np = gen_random_matrix_b(n, k, left=True, batch_size=batch_size)
            
            A = torch.from_numpy(A_np).npu()
            B = torch.from_numpy(B_np).npu()
            
            cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            
            self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_large_batch(self, device="npu"):
        n, k = 4, 3
        for batch_size in [8, 16]:
            A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=batch_size)
            B_np = gen_random_matrix_b(n, k, left=True, batch_size=batch_size)
            
            A = torch.from_numpy(A_np).npu()
            B = torch.from_numpy(B_np).npu()
            
            cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            
            self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_small_matrix(self, device="npu"):
        for n, k in [(2, 2), (3, 2), (2, 3)]:
            A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
            B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
            
            A = torch.from_numpy(A_np).npu()
            B = torch.from_numpy(B_np).npu()
            
            cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
            
            self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_k_equals_n(self, device="npu"):
        n = 4
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, n, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_k_larger_than_n(self, device="npu"):
        n, k = 3, 5
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_upper_right_unitriangular(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=True, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=False, unitriangular=True)
        result = solve_triangular(A, B, upper=True, left=False, unitriangular=True)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_lower_right_unitriangular(self, device="npu"):
        n, k = 4, 3
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=True, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=False, unitriangular=True)
        result = solve_triangular(A, B, upper=False, left=False, unitriangular=True)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_right_batch(self, device="npu"):
        n, k, batch_size = 4, 3, 4
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=batch_size)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=batch_size)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=False, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=False, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_all_combinations(self, device="npu"):
        n, k = 4, 3
        batch_size = 2
        
        all_pass = True
        for upper in [True, False]:
            for left in [True, False]:
                for unitriangular in [True, False]:
                    A_np = gen_triangular_matrix(n, upper, unitriangular, batch_size)
                    B_np = gen_random_matrix_b(n, k, left, batch_size)
                    
                    A = torch.from_numpy(A_np).npu()
                    B = torch.from_numpy(B_np).npu()
                    
                    cpu_result = cpu_solve_triangular(A, B, upper, left, unitriangular)
                    result = solve_triangular(A, B, upper, left, unitriangular)
                    
                    is_pass = np.allclose(result.cpu().numpy(), cpu_result.numpy(), rtol=1e-5, atol=1e-5)
             
                    if not is_pass:
                        all_pass = False
        
        self.assertTrue(all_pass, "Some tests failed")

    def test_solve_triangular_fp16_right(self, device="npu"):
        n, k = 7, 6
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=1).astype(np.float16)
        B_np = gen_random_matrix_b(n, k, left=False, batch_size=1).astype(np.float16)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        A_fp32 = A.float()
        B_fp32 = B.float()
        cpu_result = cpu_solve_triangular(A_fp32, B_fp32, upper=True, left=False, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=False, unitriangular=False)
        
        # Float16 has limited precision (~3-4 decimal digits), allow higher tolerance
        # Use np.allclose with relaxed tolerance for float16
        npu_result_np = result.cpu().numpy()
        cpu_result_np = cpu_result.half().numpy()
        is_pass = np.allclose(npu_result_np, cpu_result_np, rtol=0.02, atol=0.01)
        self.assertTrue(is_pass, f"Float16 precision tolerance exceeded")

    def test_solve_triangular_large_matrix_16x16(self, device="npu"):
        n, k = 16, 16
        A_np = gen_triangular_matrix(n, upper=False, unitriangular=False, batch_size=1)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=1)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=False, left=True, unitriangular=False)
        
        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy())

    def test_solve_triangular_medium_batch(self, device="npu"):
        n, k, batch_size = 2, 1, 1000
        A_np = gen_triangular_matrix(n, upper=True, unitriangular=False, batch_size=batch_size)
        B_np = gen_random_matrix_b(n, k, left=True, batch_size=batch_size)
        
        A = torch.from_numpy(A_np).npu()
        B = torch.from_numpy(B_np).npu()
        
        cpu_result = cpu_solve_triangular(A, B, upper=True, left=True, unitriangular=False)
        result = solve_triangular(A, B, upper=True, left=True, unitriangular=False)

        result_np = result.cpu().numpy()
        cpu_np = cpu_result.numpy()

        self.assertRtolEqual(result.cpu().numpy(), cpu_result.numpy(), 1e-3)

if __name__ == "__main__":
    run_tests()