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
        # [mmcv 路线] 坐标平移技巧（第 c 批框整体平移 c*(boxes.max()+1)，批间距严格
        # 大于任何框坐标跨度 → 跨批框 IoU 恒 0 → 多类 NMS 降维成单次全局 NMS）——
        # [r13 §12.8] 平移整体下沉算子内部：kernel 完成 raw max 归约 + 三步舍入链
        # 平移（mc1=fl(M+1)/t=fl(fp32(idx)*mc1)/x'=fl(x+t)），与 mmcv Python 层
        # max/cast/add/mul/bcast-add 五式逐位同式，图内 5 个 aten 节点归零，
        # 端到端位级不变。wrapper 与 mmcv Python 层语义同构，只剩调用
        # （mmcv: keep = nms(boxes + offsets, scores, thr)[1]，本仓 offsets 在 kernel 内）。
        # idxs 随 op 签名传入：mode=3（N≤12000）下 kernel 按其跳变自建段表并做
        # 相邻批分离验证（域不安全自动转 C=1 稠密兜底）+ 段级平移；mode=1 做
        # 行级平移（同组 j 复用同 t）。注：idx≥2^24 时 fp32 平移量有舍入
        # （mmcv 官方实现同款语义）。
        keep, num_out = ad_driving._C.batched_nms(boxes, scores, idxs, iou_threshold, offset)
        return keep, num_out

    @staticmethod
    def backward(ctx, grad_output):
        # [R2-fix r1] OD-195：非可微算子禁止梯度静默断链，显式 raise（先例无 backward）
        raise RuntimeError("batched_nms is not differentiable, backward is not supported")


def batched_nms(boxes, scores, idxs, iou_threshold=0.5, offset=0):
    """跨批 NMS（mmcv 路线：坐标平移技巧）：boxes (N,4) fp32 原始坐标、
    scores (N,) fp32、idxs (N,) int64（批号）。第 c 批框整体平移
    c*(boxes.max()+1) 使跨批框 IoU 恒 0——[r13 §12.8] 平移在算子内部
    （kernel）完成（端到端位级与 mmcv Python 层平移一致）；kernel 主体为
    无批概念的纯 IoU 贪心 NMS（mode=3 段表驱动稀疏，跨批结构跳过）。

    输入可为任意顺序（score 降序排序在算子内部完成，torchvision.ops.nms 同构）。
    返回 (keep, num_out) 双元组：keep 为原始输入索引（int64，长度 M=num_out.item()，
    按 score 降序）；num_out 为 (1,) int64。offset 为退化框几何补偿（默认 0）。
    """
    return BatchedNmsFunction.apply(boxes, scores, idxs, iou_threshold, offset)
