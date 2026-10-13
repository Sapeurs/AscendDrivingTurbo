// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

/**
 * Pad 前向: NC1HWC0 + replicate pad (H/W 维), C0=8
 * x: (N, C1, H, W, C0=8)
 * y: (N, C1, H+phl+phr, W+pwl+pwr, C0=8)
 */
at::Tensor npu_pad_replicate(const at::Tensor &x, int64_t pad_h_l, int64_t pad_h_r,
                   int64_t pad_w_l, int64_t pad_w_r) {
    TORCH_CHECK(x.dim() == 5, "x must be 5D (NC1HWC0)");
    TORCH_CHECK(x.size(4) == 8, "C0 must be 8");
    TORCH_CHECK_NPU(x);

    auto N = x.size(0), C1 = x.size(1), H = x.size(2), W = x.size(3);
    auto HOut = H + pad_h_l + pad_h_r;
    auto WOut = W + pad_w_l + pad_w_r;
    auto y = at::empty({N, C1, HOut, WOut, 8}, x.options());

    EXEC_NPU_CMD(aclnnPadReplicate, x, pad_h_l, pad_h_r, pad_w_l, pad_w_r, y);
    return y;
}

/**
 * gradY: (N, C1, HOut, WOut, C0=8)
 * gradX: (N, C1, H, W, C0=8)
 */
at::Tensor npu_pad_replicate_backward(const at::Tensor &grad_y, int64_t N, int64_t C1,
                                      int64_t H, int64_t W, int64_t pad_h_l, int64_t pad_h_r,
                                      int64_t pad_w_l, int64_t pad_w_r) {
    TORCH_CHECK(grad_y.dim() == 5, "grad_y must be 5D (NC1HWC0)");
    TORCH_CHECK(grad_y.size(4) == 8, "C0 must be 8");
    TORCH_CHECK_NPU(grad_y);

    auto grad_x = at::zeros({N, C1, H, W, 8}, grad_y.options());
    EXEC_NPU_CMD(aclnnPadReplicateBackward, grad_y, pad_h_l, pad_h_r, pad_w_l, pad_w_r, grad_x);
    return grad_x;
}
