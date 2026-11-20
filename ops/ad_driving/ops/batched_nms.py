# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import torch
from torch.autograd import Function

import ad_driving._C


class BatchedNmsModel(torch.nn.Module):
    def forward(self, boxes, scores, idxs, iou_threshold=0.5, offset=0):
        return batched_nms(boxes, scores, idxs, iou_threshold, offset)


class BatchedNmsFunction(Function):
    @staticmethod
    def forward(ctx, boxes, scores, idxs, iou_threshold, offset=0):
        # [perf-opt] 批聚集排序链（T8-O2 组连续排序 + T8-O3 fp32 快路径思想）、keep 稀疏
        # 映射与 (score desc, idx asc) 输出契约还原全部下沉到 csrc/BatchedNms.cpp
        # （C++ at:: 调用免 python dispatch，消除每次调用 ~20-24 个碎片小算子）。
        # 输入输出契约与原 python 版逐位等价：keep = 降序 score 的保留框原始索引（int64，
        # 长 M）；num_out 为 (1,) int64 device 标量（取值会触发同步，热路径勿 .item()）。
        keep, num_out = ad_driving._C.batched_nms(boxes, scores, idxs, iou_threshold, offset)
        return keep, num_out

    @staticmethod
    def backward(ctx, grad_output):
        # [R2-fix r1] OD-195：非可微算子禁止梯度静默断链，显式 raise（先例无 backward）
        raise RuntimeError("batched_nms is not differentiable, backward is not supported")


def batched_nms(boxes, scores, idxs, iou_threshold=0.5, offset=0):
    """跨批 NMS：boxes (N,4) fp32、scores (N,) fp32、idxs (N,) int64（批号）。

    返回 (keep, num_out) 二元组：keep 为降序 score 的保留框原始索引（int64，长度 M）；
    num_out 是 (1,) int64（device 标量，取值会触发同步，热路径勿 .item()）。
    offset 为退化框几何补偿（默认 0）。
    """
    return BatchedNmsFunction.apply(boxes, scores, idxs, iou_threshold, offset)
