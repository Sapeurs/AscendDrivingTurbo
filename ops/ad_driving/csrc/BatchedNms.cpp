// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

std::tuple<at::Tensor, at::Tensor> batched_nms(const at::Tensor &boxes, const at::Tensor &scores,
                                              const at::Tensor &idxs, double iou_threshold, int64_t offset) {
    int64_t box_num = boxes.size(0);
    at::Tensor keep = at::zeros({box_num}, boxes.options().dtype(at::kLong));
    at::Tensor num_out = at::zeros(1, boxes.options().dtype(at::kLong));
    if (box_num == 0) {
        return std::tie(keep, num_out); // 空输入：num_out 预置 0 即终态
    }
    // OD-15 实参序：输入张量 -> Attr -> 输出张量
    EXEC_NPU_CMD(aclnnBatchedNms, boxes, scores, idxs, iou_threshold, offset, keep, num_out);
    return std::tie(keep, num_out);
}
