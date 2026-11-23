# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# 融合 bbox 解码（对应 mmdet delta_xywh_bbox_coder.delta2bbox）。
# 前向解码用于 NMS/后处理；同时提供可微分反向（grad wrt deltas/rois），
# 与 torch.autograd 对纯 torch 版 delta2bbox 求导一致。
import torch
import torch_npu
from torch.autograd import Function

import ad_driving._C


class Delta2BBoxFunction(Function):
    @staticmethod
    def forward(ctx, rois, deltas, means, stds, wh_ratio_clip, max_h, max_w,
                clip_border, add_ctr_clamp, ctr_clamp):
        # 反向需 rois/deltas 重算前向中间量；属性用 ctx 存标量，不做反传。
        ctx.save_for_backward(rois, deltas)
        ctx.means = tuple(means)
        ctx.stds = tuple(stds)
        ctx.wh_ratio_clip = float(wh_ratio_clip)
        ctx.max_h = int(max_h)
        ctx.max_w = int(max_w)
        ctx.clip_border = bool(clip_border)
        ctx.add_ctr_clamp = bool(add_ctr_clamp)
        ctx.ctr_clamp = float(ctr_clamp)
        return ad_driving._C.npu_delta2bbox(
            rois, deltas, list(means), list(stds),
            float(wh_ratio_clip), int(max_h), int(max_w),
            bool(clip_border), bool(add_ctr_clamp), float(ctr_clamp))

    @staticmethod
    def backward(ctx, grad_output):
        rois, deltas = ctx.saved_tensors
        grad_deltas, grad_rois = ad_driving._C.npu_delta2bbox_backward(
            grad_output, rois, deltas, list(ctx.means), list(ctx.stds),
            float(ctx.wh_ratio_clip), int(ctx.max_h), int(ctx.max_w),
            bool(ctx.clip_border), bool(ctx.add_ctr_clamp), float(ctx.ctr_clamp))
        # 与 forward 入参一一对应：rois, deltas, 其余为属性（不可导）
        return grad_rois, grad_deltas, None, None, None, None, None, None, None, None


def delta2bbox(rois, deltas, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.),
               max_shape=None, wh_ratio_clip=16 / 1000, clip_border=True,
               add_ctr_clamp=False, ctr_clamp=32):
    """与 mmdet delta_xywh_bbox_coder.delta2bbox 签名对齐的融合实现（含反向）。"""
    if max_shape is not None:
        max_h = int(max_shape[0])
        max_w = int(max_shape[1])
    else:
        max_h = 0
        max_w = 0
    return Delta2BBoxFunction.apply(
        rois, deltas, tuple(means), tuple(stds), float(wh_ratio_clip),
        max_h, max_w, bool(clip_border), bool(add_ctr_clamp), float(ctr_clamp))
