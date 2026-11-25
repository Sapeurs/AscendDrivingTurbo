# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# 融合 bbox 编码（对应 mmdet delta_xywh_bbox_coder.bbox2delta）。
# 前向编码用于回归目标计算；不需要反向（encode 目标不参与梯度）。
import torch
import torch_npu
import ad_driving._C


def bbox2delta(proposals, gt, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.)):
    """与 mmdet delta_xywh_bbox_coder.bbox2delta 签名对齐的融合实现。

    Args:
        proposals (Tensor): Boxes to be transformed, shape (N, 4)
        gt (Tensor): Ground-truth bboxes, shape (N, 4)
        means (Sequence[float]): Denormalizing means for delta coordinates
        stds (Sequence[float]): Denormalizing standard deviation for delta coordinates

    Returns:
        Tensor: deltas with shape (N, 4), where columns represent dx, dy, dw, dh.
    """
    return ad_driving._C.npu_bbox2delta(
        proposals, gt, list(means), list(stds))

