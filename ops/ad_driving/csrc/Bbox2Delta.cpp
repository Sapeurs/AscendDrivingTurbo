/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * pybind 桥接：npu_bbox2delta。
 * 与 mmdet delta_xywh_bbox_coder.bbox2delta 对齐：
 *   proposals [N,4] float32，gt [N,4] float32 -> output [N,4] float32。
 */
#include <vector>
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor npu_bbox2delta(const at::Tensor& proposals, const at::Tensor& gt,
                          std::vector<double> means, std::vector<double> stds)
{
    TORCH_CHECK(proposals.dim() == 2 && proposals.size(1) == 4, "proposals must be [N,4]");
    TORCH_CHECK(gt.dim() == 2 && gt.size(1) == 4, "gt must be [N,4]");
    TORCH_CHECK(proposals.size(0) == gt.size(0), "proposals/gt row mismatch");

    const int64_t N = proposals.size(0);

    if (N == 0) {
        return at::empty({0, 4}, proposals.options());
    }

    // kernel 契约：proposals/gt [N,4] 行主序直通，output [4, align8(N)] 通道主序。
    const int64_t nPad = (N + 7) / 8 * 8;
    at::Tensor props_l = proposals.contiguous();
    at::Tensor gt_l = gt.contiguous();
    at::Tensor out_cm = at::empty({4, nPad}, proposals.options());

    double m0 = means[0], m1 = means[1], m2 = means[2], m3 = means[3];
    double s0 = stds[0], s1 = stds[1], s2 = stds[2], s3 = stds[3];

    EXEC_NPU_CMD(aclnnAdDrivingBbox2delta, props_l, gt_l,
                 m0, m1, m2, m3, s0, s1, s2, s3, out_cm);

    return out_cm.narrow(1, 0, N).transpose(0, 1).contiguous(); // [4,nPad] -> [N,4]
}

