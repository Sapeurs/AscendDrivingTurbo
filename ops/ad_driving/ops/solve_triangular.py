import torch
import torch_npu
from torch.autograd import Function
 
import ad_driving._C
 
class SolveTriangularFunction(Function):
    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        upper: bool,
        left: bool = True,
        unitriangular: bool = False,
    ) -> torch.Tensor:
        if not A.is_npu:
            print("Input tensor A should be on NPU.")
            return None
        
        if not B.is_npu:
            print("Input tensor B should be on NPU.")
            return None
 
        if A.get_device() != B.get_device():
            print("Input tensors A and B should be on the same device.")
            return None
 
        if not A.is_contiguous():
            A = A.contiguous()
         
        if not B.is_contiguous():
            B = B.contiguous()
 
        if A.dim() < 2:
            print(f"Expected A to be at least 2D, but got {A.dim()}D.")
            return None
            
        if A.size(-1) != A.size(-2):
            print(f"Expected A to be a square matrix in last two dims, but got {A.size(-2)}x{A.size(-1)}.")
            return None
 
        if B.dim() < 2:
            print(f"Expected B to be at least 2D, but got {B.dim()}D.")
            return None
 
        N = A.size(-1)
        if left:
            # 求解 AX = B -> A: [N, N], B: [N, K]
            if B.size(-2) != N:
                print(f"Dimension mismatch for AX=B (left=True). Expected B.shape[-2] to be {N}, but got {B.size(-2)}.")
                return None
        else:
            # 求解 XA = B -> A: [N, N], B: [K, N]
            if B.size(-1) != N:
                print(f"Dimension mismatch for XA=B (left=False). Expected B.shape[-1] to be {N}, but got {B.size(-1)}.")
                return None
 
        # 调用 C++ 扩展接口
        # 对应 C++: solve_triangular(A, B, upper, left, unitriangular)
        output = ad_driving._C.solve_triangular(
            A,
            B,
            upper,
            left,
            unitriangular
        )
 
        ctx.save_for_backward(A, output)
        ctx.upper = upper
        ctx.left = left
        ctx.unitriangular = unitriangular
 
        return output
 
    @staticmethod
    def backward(ctx, grad_output):
        A, X = ctx.saved_tensors
        upper = ctx.upper
        left = ctx.left
        unitriangular = ctx.unitriangular
        
        grad_A = None
        grad_B = None
        
        A_T = A.transpose(-1, -2).contiguous()
        grad_output = grad_output.contiguous()
        
        if left:
            # AX = B → grad_B = A^(-T) * grad_output
            # 解方程: A^T * grad_B = grad_output
            grad_B = ad_driving._C.solve_triangular(
                A_T, grad_output, not upper, True, unitriangular
            )
            
            if ctx.needs_input_grad[0]:
                grad_A = -torch.matmul(grad_B, X.transpose(-1, -2))
        else:
            # XA = B → grad_B = grad_output * A^(-T)
            # 解方程: grad_B * A^T = grad_output
            grad_B = ad_driving._C.solve_triangular(
                A_T, grad_output, not upper, False, unitriangular
            )
            
            if ctx.needs_input_grad[0]:
                grad_A = -torch.matmul(X.transpose(-1, -2), grad_B)
        
        if grad_A is not None:
            # 只保留三角部分的梯度
            if upper:
                grad_A = torch.triu(grad_A)
            else:
                grad_A = torch.tril(grad_A)
            
            # unitriangular: 对角线梯度也置零
            if unitriangular:
                grad_A.diagonal(dim1=-2, dim2=-1).fill_(0)
        
        return grad_A, grad_B, None, None, None
 
def solve_triangular(
    A: torch.Tensor,
    B: torch.Tensor,
    upper: bool,
    left: bool = True,
    unitriangular: bool = False,
) -> torch.Tensor:
    """
    SolveTriangular 算子: 求解三角线性方程组 AX=B 或 XA=B
    
    Args:
        A: 三角系数矩阵, shape [..., N, N]
        B: 右侧矩阵, shape [..., N, K] (if left=True) or [..., K, N] (if left=False)
        upper: A 是否为上三角矩阵 (Required)
        left: 是否求解 AX=B (True) 还是 XA=B (False). Default: True
        unitriangular: 是否假设 A 的对角线为 1 (忽略实际对角线元素). Default: False
        
    Returns:
        解矩阵 X, shape 与 B 相同
    """
    return SolveTriangularFunction.apply(
        A, B, upper, left, unitriangular
    )