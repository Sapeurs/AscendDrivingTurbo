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
        # [T8-O2] 组连续排序：主键 idxs 升序 + 次键 score 降序。组内 score 降序 == 全局贪心在
        # 组内的限制序（抑制仅组内发生 → 各组独立贪心 = 全局贪心，keep 集合位级不变）；
        # 组间 idx 升序使 kernel 可 break-on-group-change（kernel 预扫 idxNonDec_ 探测）。
        # [T8-O3] 排序 dtype 面优化（实锚：torch_npu int32/int64 sort 派发 SortAiCpu ~1.1ms，
        # fp32 sort 走 AiCore ~25us——T8 sortprobe 双探测）：idx < 2^24 时 fp32 精确无损，
        # stable fp32 argsort 保 o1 序 → 与 int64 stable 版 tie 行为逐位等价且走快路径；
        # idx 域外（负值/≥2^24）回退 int64 慢路径（语义优先）。
        # 注：kernel [② 去fp32] 后 VECTOR 域门已扩至 int32 全域 [-2^31, 2^31)，此处 2^24
        # 门仅为 Python fp32 sort 精度边界，两者独立（域外仍先走 int64 排序、kernel 照常
        # VECTOR 精确比较）。
        o1 = torch.argsort(scores, descending=True)  # SPEC §7 score 无重复 → 确定性
        idx_o1 = idxs[o1].long()
        if idx_o1.numel() == 0 or (idx_o1.min() >= 0 and idx_o1.max() < 16777216):
            o2 = torch.argsort(idx_o1.float(), stable=True)
        else:
            o2 = torch.argsort(idx_o1, stable=True)
        order = o1[o2]
        boxes_sort = boxes[order].contiguous()
        scores_sort = scores[order].contiguous()
        idxs_sort = idxs[order].long().contiguous()  # idxs 同步重排 + int64 适配
        keep, num_out = ad_driving._C.batched_nms(boxes_sort, scores_sort, idxs_sort, iou_threshold, offset)
        # [P1] 去同步：kernel 已把 keep[M..N) 填 -1，device 端掩码切分取有效段（不再 .item()）
        keep_orig = order[keep[keep >= 0].long()].contiguous()
        if keep_orig.numel() > 1:  # [T8-O2] 保留集按 (score desc, 原始索引 asc) 还原输出契约
            # [T8-O3] 索引 < 2^24 恒精确（N ≤ 65536）→ fp32 快路径；score stable desc 保 tie 序
            f1 = torch.argsort(keep_orig.float())
            f2 = torch.argsort(scores[keep_orig[f1]], descending=True, stable=True)
            keep_orig = keep_orig[f1[f2]].contiguous()
        return keep_orig, num_out

    @staticmethod
    def backward(ctx, grad_output):
        # [R2-fix r1] OD-195：非可微算子禁止梯度静默断链，显式 raise（先例无 backward）
        raise RuntimeError("batched_nms is not differentiable, backward is not supported")


def batched_nms(boxes, scores, idxs, iou_threshold=0.5, offset=0):
    """跨批 NMS：boxes (N,4) fp32、scores (N,) fp32、idxs (N,) int64（批号）。

    返回 (keep, num_out) 双元组：keep 为降序 score 的保留框原始索引（int64，长度 M）；
    num_out 为 (1,) int64（device 标量，取值会触发同步，热路径勿 .item()）。
    offset 为退化框几何补偿（默认 0）。
    """
    return BatchedNmsFunction.apply(boxes, scores, idxs, iou_threshold, offset)
