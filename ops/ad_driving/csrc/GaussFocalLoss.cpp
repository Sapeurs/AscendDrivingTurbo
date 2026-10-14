/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

// 【修改点 1】保持对外接口的 float 签名，以匹配 functions.h
at::Tensor gauss_focal_loss(const at::Tensor &pred, const at::Tensor &gaussian_target,
    double alpha, double gamma, double pos_weight, double neg_weight, double eps) {
    TORCH_CHECK(pred.sizes() == gaussian_target.sizes(),
        "pred and gaussian_target must have the same shape");

    at::Tensor output = at::empty_like(pred);

    // 直接传入原始 float 变量，与你的 4 字节连续内存完全闭环
    EXEC_NPU_CMD(aclnnGaussFocalLoss, pred, gaussian_target, alpha, gamma, pos_weight, neg_weight, eps, output);

    return output;
}

at::Tensor gauss_focal_loss_grad(const at::Tensor &pred, const at::Tensor &gaussian_target,
    const at::Tensor &grad_output, double alpha, double gamma, double pos_weight, double neg_weight, double eps) {
    TORCH_CHECK(pred.sizes() == gaussian_target.sizes(),
        "pred and gaussian_target must have the same shape");

    at::Tensor grad_pred = at::empty_like(pred);

    EXEC_NPU_CMD(aclnnGaussFocalLossGrad, pred, gaussian_target, grad_output, alpha, gamma, pos_weight, neg_weight, eps, grad_pred);

    return grad_pred;
}