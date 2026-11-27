"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

Optimized NMS Rotated module using vectorized boxes_overlap_bev_v1.

This is the two-phase approach:
  Phase 1: aclnnAdBoxesOverlapBevV1 computes N×N IoU matrix (vectorized, multi-core)
  Phase 2: aten ops threshold to suppression mask + aclnnGatherNms3dMask greedy extract

Zero Host-Device sync: uses keep >= 0 boolean mask instead of keep[:num_out] slicing
to avoid aten::item D2H synchronization.
"""

import torch
from torch.autograd import Function
import ad_driving._C


class NmsRotatedFunction(Function):
    @staticmethod
    def forward(ctx, boxes, scores, iou_threshold: float):
        if boxes.device.type != 'npu' or scores.device.type != 'npu':
            raise ValueError("Input boxes and scores must be on NPU")

        order = scores.sort(0, descending=True)[1]
        boxes = boxes[order].contiguous()
        keep, num_out = ad_driving._C.nms_rotated(boxes, iou_threshold)  # pylint: disable=c-extension-no-member
        # keep 尾部为 -1 sentinel（gather kernel 初始化），用 keep>=0 过滤，
        # 全程 NPU op，避免 keep[:num_out] 切片触发 aten::item 的 D2H Host 同步
        valid_mask = keep >= 0
        keep_valid = keep[valid_mask]
        return order[keep_valid.long()].contiguous()


nms_rotated = NmsRotatedFunction.apply
