#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor solve_triangular(const at::Tensor &A, const at::Tensor &B, bool upper, bool left, bool unitriangular)
{
    // 检查输入是否在 NPU 设备上
    TORCH_CHECK_NPU(A);
    TORCH_CHECK_NPU(B);

    at::Tensor output;

    // left 模式 (AX=B) - 最常见场景，直接处理
    if (left) {
        output = at::empty_like(B);

        EXEC_NPU_CMD(aclnnSolveTriangular, A, B, upper, unitriangular, output);
    } else {
        // right 模式 (XA=B) - 转置为 left 模式处理
        // X * A = B  =>  A^T * X^T = B^T
        at::Tensor A_t = A.transpose(-1, -2).contiguous();
        at::Tensor B_t = B.transpose(-1, -2).contiguous();

        // upper 需要反转（转置后上三角变下三角）
        bool left_upper = !upper;

        output = at::empty_like(B_t);

        EXEC_NPU_CMD(aclnnSolveTriangular, A_t, B_t, left_upper, unitriangular, output);

        // 转置结果回来
        output = output.transpose(-1, -2).contiguous();
    }

    return output;
}