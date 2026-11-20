#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.

"""batched_nms golden 参考实现 + NPU 对拍测试（合并件，原 golden_batched_nms.py 并入）。

结构:
  1. batched_nms_golden: 纯 CPU 确定性参考实现（不导入被测算子 ad_driving 与
     设备库 torch_npu, device 固定 CPU, 保证可复现）
  2. 输入确定性生成器（固定 seed, CPU 生成）
  3. 判据函数 check_*（NPU TestCase 与 CPU 验证/自检共用）
  4. validate_golden: golden + 生成器 CPU 验证套件（--validate, 无需 NPU）
  5. TestBatchedNms: NPU 对拍 TestCase（仅 torch_npu 环境定义, 默认 run_tests）
  6. self_test: 判据故障注入反向核对（无 NPU 环境验证测试有效性）
  7. run_profile: 单 shape profiling + kernel 统计 + 纯算子时延（--profile, 需 NPU）

golden 语义:
  - IoU(a,b) = w_ab*h_ab / (w_a*h_a + w_b*h_b - w_ab*h_ab)
    w_k = x2_k - x1_k + offset（面积与交集宽高统一加 offset）
  - 输入可为任意顺序, 内部按 score 降序稳定排序
  - [mmcv 路线] 坐标平移技巧: 排序前第 c 组框整体平移 c*(boxes.max()+1),
    组间距严格大于任何框坐标跨度 → 跨组框交集恒 0（IoU 恒 0）→ 退化为无组
    概念的纯 IoU 贪心（与 mmcv.ops.batched_nms 语义一致; idx>=2^24 时 fp32
    平移量有舍入, 为 mmcv 官方同款行为）
  - IoU 严格大于 iou_threshold 才抑制（非 >=）
  - keep 为原始输入索引（按 score 降序）, num_out (1,) int64 有效个数

判据谱系:
  J1 位级主判据: 测试数据 score 无重复（生成器区间法保证）→ NPU keep/num_out
     与 golden 逐元素 int64 精确一致（atol=rtol=0, NPU 张量先 .cpu() 再比对）
  J2 同组抑制/跨组保留 | J3 严格大于 | J4 offset 语义 | J7 idxs 域外
     （mmcv 平移精度语义）: 期望值手推独立重算（SEMANTIC_EXPECTED,
     与 golden 现算交叉核对）
  J5 全零/空输出检出: N>0 且 thr<1 → M>=1; N=0 → 空 keep + num_out=0
  J6 退化框 union<=0 → IoU 记 0（不抑制, 无 NaN/Inf）
  J8 双路径卡点: N=12000（mode=3 VECTOR 批稀疏上界）/ N=12001（mode=1 SCALAR 首档）
  J9 批分布极值（r13 mode=3 段表驱动路径专档）: 单批独占（C=1 单段选路）/
     混合极端（大批+单框批+小批共存）/ 稀疏批号（域内大 idx 123456, 2^24-1）/
     域内大 idx 相邻批（fp32 平移坍缩边界）/ cast 碰撞碎片化（idx=2^24+2/2^24+4
     同 cast 同平移量, csrc stable 排序布局交错 → kernel idx 域门强制 C=1 兜底）/
     负 idx+域外混合（域门全捕获）/ offset=1 单批 / thr=0.1 重抑制
  型 3 结构不变量（恒检）: keep 按 score 降序/无重复/值域 [0,N)/num_out==M/
     同组保留框两两 IoU<=thr
  型 2 tie 防御: 不主动生成 tie case（golden stable argsort 与 kernel 输入序
     在 tie 时可能分叉, 避免非确定性 flake; 仅文档披露）

[r13 mode=3] N∈(0,12000] 走批稀疏路径（csrc 批聚集布局 + kernel 段表驱动）;
  kernel Phase0 idx 域门: 任一段 idx ∉ [0,2^24) → domainSafe=false → C=1 稠密
  兜底（scoreOrder 全局分数序贪心, 保底不劣化）——J7/J9 域外档预期走兜底,
  位级结果与 golden（mmcv 平移纯 IoU 全量贪心）恒一致。
"""

import argparse
import csv
import glob
import os
import time
import unittest

import torch

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = torch.npu.is_available() and torch.npu.device_count() > 0
except ImportError:
    _HAS_NPU = False

if _HAS_NPU:
    import ad_driving


# ==========================================
# Golden 参考实现（纯 CPU 确定性路径）
# ==========================================

def batched_nms_golden(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor,
    iou_threshold: float = 0.5,
    offset: int = 0,
):
    """Batched Greedy NMS 参考实现（纯 torch CPU）。

    Args:
        boxes: (N, 4) float32，框坐标 (x1, y1, x2, y2)，输入可为任意顺序。
        scores: (N,) float32，置信度（建议无重复以规避 tie-break）。
        idxs: (N,) int64，组索引；用于排序前的坐标平移（mmcv 路线），
            第 c 组框整体平移 c*(boxes.max()+1) 实现跨组隔离。
        iou_threshold: IoU 抑制阈值，严格大于才抑制。
        offset: 宽高语义 w = x2 - x1 + offset（0 或 1，mmcv 默认 0）。

    Returns:
        (keep, num_out):
          - keep (M,) int64: 保留框在原始输入中的索引，按 score 降序。
          - num_out (1,) int64: 保留框有效个数，M = num_out。
    """
    device = torch.device("cpu")
    boxes = boxes.to(device).float()
    scores = scores.to(device).float()
    idxs = idxs.to(device)
    n = boxes.shape[0]

    if n == 0:  # 边界：空输入 -> 空 keep + num_out=0
        keep = torch.zeros(0, dtype=torch.int64, device=device)
        num_out = torch.zeros(1, dtype=torch.int64, device=device)
        return keep, num_out

    # [mmcv 路线] 坐标平移技巧（mmcv.ops.batched_nms 同式）: 第 c 组框整体
    # 平移 c*(boxes.max()+1)，组间距严格大于任何框坐标跨度 → 跨组框交集
    # 恒 0（IoU 恒 0），贪心循环无需组过滤; IoU 平移不变性保证组内抑制行为
    # 与不平移一致。idx>=2^24 时 fp32 平移量有舍入（mmcv 官方实现同款语义）。
    # CPU fp32 与 NPU 逐位一致（IEEE 754）→ 平移镜像保证 J1 bitwise 对拍。
    max_coordinate = boxes.max()
    shifts = idxs.to(boxes.dtype) * (max_coordinate + 1)
    boxes = boxes + shifts[:, None]

    # 1. score 降序稳定排序（稳定排序保证同分框按原始顺序处理）
    try:
        order = torch.argsort(scores, descending=True, stable=True)
    except TypeError:  # 旧版本 torch 无 stable 参数
        order = torch.argsort(scores, descending=True)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + offset) * (y2 - y1 + offset)

    # 2. 贪心主循环：score 从高到低，逐个保留并抑制同组高 IoU 候选
    order_list = order.tolist()
    suppressed = torch.zeros(n, dtype=torch.bool, device=device)
    keep_list = []
    for pos, i in enumerate(order_list):
        if suppressed[i]:
            continue
        keep_list.append(i)
        # 候选：排在 i 之后、未被抑制（[mmcv 路线] 跨组框平移后 IoU 恒 0，
        # 自然不抑制，无需组过滤）
        cand = order[pos + 1:]
        if cand.numel() == 0:
            continue
        cand = cand[~suppressed[cand]]
        if cand.numel() == 0:
            continue
        xx1 = torch.maximum(x1[i], x1[cand])
        yy1 = torch.maximum(y1[i], y1[cand])
        xx2 = torch.minimum(x2[i], x2[cand])
        yy2 = torch.minimum(y2[i], y2[cand])
        w = torch.clamp(xx2 - xx1 + offset, min=0)
        h = torch.clamp(yy2 - yy1 + offset, min=0)
        inter = w * h
        union = areas[i] + areas[cand] - inter
        # union <= 0（退化框）时 IoU 记 0：不抑制、不产生 NaN/Inf
        iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
        suppressed[cand[iou > iou_threshold]] = True  # 严格大于才抑制

    keep = torch.tensor(keep_list, dtype=torch.int64, device=device)
    num_out = torch.tensor([len(keep_list)], dtype=torch.int64, device=device)
    return keep, num_out


# ==========================================
# 输入构造（确定性生成器，固定 seed 可复现）
# ==========================================

def _gen_boxes(n, device, seed=0, coord_scale=100.0, idxs=None):
    """构造合法框（x1 <= x2, y1 <= y2）。

    - 给定 idxs（分组感知）：每组一个空间簇，组内位置小抖动、尺寸为组基准
      x U(0.85, 1.15)，对齐真实检测场景（同类框聚于同一目标、尺寸相近），
      保证抑制路径充分覆盖；
    - 不给 idxs：按 n//8 个聚簇随机放置。固定 seed，完全可复现。"""
    if n == 0:
        return torch.zeros(0, 4, dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    if idxs is not None:
        num_groups = int(idxs.max().item()) + 1
        idx_cpu = idxs.detach().cpu()
        centers = torch.rand(num_groups, 2, generator=g) * coord_scale
        sizes = (torch.rand(num_groups, 2, generator=g)
                 * (coord_scale / 10.0) + coord_scale / 25.0)   # 组基准尺寸 4~14
        jitter = torch.randn(n, 2, generator=g) * (coord_scale / 200.0)
        scale = torch.rand(n, 2, generator=g) * 0.3 + 0.85       # 组内尺寸抖动
        ctr = centers[idx_cpu] + jitter
        hw = sizes[idx_cpu] * scale
    else:
        num_clusters = max(1, n // 8)
        centers = torch.rand(num_clusters, 2, generator=g) * coord_scale
        assign = torch.randint(0, num_clusters, (n,), generator=g)
        jitter = torch.randn(n, 2, generator=g) * (coord_scale / 50.0)
        ctr = centers[assign] + jitter
        hw = torch.rand(n, 2, generator=g) * (coord_scale / 10.0) + (coord_scale / 100.0)
    boxes = torch.cat([ctr - hw / 2.0, ctr + hw / 2.0], dim=1)
    return boxes.to(device=device, dtype=torch.float32)


def _gen_distinct_scores(n, device, seed=0):
    """无重复 score：第 k 个值落在区间 [k/n, (k+1)/n) 内（区间互不相交 -> 必然
    无重复，规避同分 tie-break）；随机置换打破与框序的相关性。"""
    if n == 0:
        return torch.zeros(0, dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    base = (torch.arange(n, dtype=torch.float32) + torch.rand(n, generator=g)) / n
    return base[torch.randperm(n, generator=g)].to(device=device)


def _gen_group_idxs(n, device, seed=0, min_rep=1, max_rep=6):
    """组索引：每组 1~6 框（对齐实测画像），非负连续组号 int64。"""
    if n == 0:
        return torch.zeros(0, dtype=torch.int64, device=device)
    g = torch.Generator().manual_seed(seed)
    reps, total = [], 0
    while total < n:
        r = int(torch.randint(min_rep, max_rep + 1, (1,), generator=g).item())
        reps.append(r)
        total += r
    idxs = torch.repeat_interleave(
        torch.arange(len(reps), dtype=torch.int64),
        torch.tensor(reps, dtype=torch.int64))
    return idxs[:n].to(device=device)


_CASES_CACHE = None


def _make_case_inputs():
    """构造全部用例输入 {case_name: (boxes, scores, idxs, kwargs)}（CPU 生成，
    确定性 seed）。

    覆盖: N 对齐档 9056/9057/9058/8750 + J8 卡点 12000/12001 + 边界 0/1/8 +
    分布档（密集组/独立组/同组不重叠, N=100）+ 语义构造 case（J2/J3/J4/J6/J7）。

    [fix] 全量 case 只构建一次并缓存（原实现每个 _run_case 全量重建 ~25 case，
    NPU 套件内重复构建 ~15 次；生成器确定性（固定 seed），缓存安全）。"""
    global _CASES_CACHE
    if _CASES_CACHE is not None:
        return _CASES_CACHE
    device = torch.device("cpu")
    cases = {}

    # -- 随机画像档（多 batch idxs ~N/3.5 组、每组 1~6 框）--
    for name, n, seed in [
        ("n9056_aligned16", 9056, 201),
        ("n9057_unaligned", 9057, 202),
        ("n9058_profile", 9058, 203),
        ("n8750_p0", 8750, 204),
        ("n12000_vector_max", 12000, 205),
        ("n12001_scalar_first", 12001, 206),
    ]:
        idxs = _gen_group_idxs(n, device, seed=seed + 2)
        boxes = _gen_boxes(n, device, seed=seed, idxs=idxs)
        scores = _gen_distinct_scores(n, device, seed=seed + 1)
        cases[name] = (boxes, scores, idxs, {"iou_threshold": 0.5, "offset": 0})

    # -- 边界档 --
    for name, n, seed in [("n0_empty", 0, 1), ("n1_single", 1, 2), ("n8_small", 8, 3)]:
        idxs = _gen_group_idxs(n, device, seed=seed + 2)
        boxes = _gen_boxes(n, device, seed=seed, idxs=idxs)
        scores = _gen_distinct_scores(n, device, seed=seed + 1)
        cases[name] = (boxes, scores, idxs, {"iou_threshold": 0.5, "offset": 0})

    # -- 多 batch idxs 分布对比档（N=100）--
    n = 100
    idxs_dense = torch.zeros(n, dtype=torch.int64, device=device)      # 单组密集
    boxes_dense = _gen_boxes(n, device, seed=31, idxs=idxs_dense)
    cases["dense_groups_n100"] = (boxes_dense, _gen_distinct_scores(n, device, 41),
                                  idxs_dense, {"iou_threshold": 0.5, "offset": 0})
    idxs_singleton = torch.arange(n, dtype=torch.int64, device=device)  # 每框独立组
    boxes_singleton = _gen_boxes(n, device, seed=32, idxs=idxs_singleton)
    cases["singleton_groups_n100"] = (boxes_singleton, _gen_distinct_scores(n, device, 42),
                                      idxs_singleton, {"iou_threshold": 0.5, "offset": 0})
    # 同组全不重叠（横向等距排列，x 间隔 > 框宽）
    xs = torch.arange(n, dtype=torch.float32, device=device) * 20.0
    boxes_disjoint = torch.stack([xs, torch.zeros(n), xs + 8.0,
                                  torch.full((n,), 8.0)], dim=1)
    cases["disjoint_same_group_n100"] = (boxes_disjoint, _gen_distinct_scores(n, device, 43),
                                         torch.zeros(n, dtype=torch.int64, device=device),
                                         {"iou_threshold": 0.5, "offset": 0})

    # -- 语义构造档（J2/J3/J4/J7，期望值手推见 SEMANTIC_EXPECTED 注释）--
    b3 = torch.tensor([[0, 0, 10, 10]] * 3, dtype=torch.float32, device=device)
    s3 = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32, device=device)
    cases["j2_cross_group_keep"] = (b3, s3,
                                    torch.tensor([0, 0, 1], dtype=torch.int64, device=device),
                                    {"iou_threshold": 0.5, "offset": 0})
    cases["j2_same_group_overlap"] = (b3, s3,
                                      torch.tensor([0, 0, 0], dtype=torch.int64, device=device),
                                      {"iou_threshold": 0.5, "offset": 0})
    b2 = torch.tensor([[0, 0, 2, 1], [0, 0, 1, 1]], dtype=torch.float32, device=device)
    s2 = torch.tensor([0.9, 0.8], dtype=torch.float32, device=device)
    z2 = torch.zeros(2, dtype=torch.int64, device=device)
    cases["j3_iou_eq_threshold"] = (b2, s2, z2, {"iou_threshold": 0.5, "offset": 0})
    cases["j3_iou_gt_threshold"] = (b2, s2, z2, {"iou_threshold": 0.4999, "offset": 0})
    bo = torch.tensor([[0, 0, 9, 9], [0, 0, 10, 10]], dtype=torch.float32, device=device)
    so = torch.tensor([0.9, 0.8], dtype=torch.float32, device=device)
    cases["j4_offset0_keep"] = (bo, so, z2, {"iou_threshold": 0.82, "offset": 0})
    cases["j4_offset1_suppress"] = (bo, so, z2, {"iou_threshold": 0.82, "offset": 1})

    # J7 域外（mmcv 平移精度语义）: 负组号 + 组号 >= 2^24 —— 平移量 c*(max+1)
    # 在 fp32 大数域产生舍入: 2^25 组框宽坍缩 0（union=0 不抑制）,
    # 2^24 组幸运舍入框宽 16（IoU=1 正常互抑）, 与 mmcv 官方实现逐位一致
    n7 = 12
    boxes7 = torch.tensor([[0, 0, 10, 10]] * n7, dtype=torch.float32, device=device)
    scores7 = torch.tensor([0.99, 0.9, 0.8, 0.7, 0.6, 0.5,
                            0.49, 0.4, 0.3, 0.2, 0.15, 0.1],
                           dtype=torch.float32, device=device)
    # 组分布: [-1]x3 全重叠 / [0]x3 全重叠 / [2^25]x3 全重叠 / [2^24]x3 全重叠
    big = 1 << 24
    idxs7 = torch.tensor([-1, -1, -1, 0, 0, 0, 1 << 25, 1 << 25, 1 << 25,
                          big, big, big], dtype=torch.int64, device=device)
    cases["j7_domain_out"] = (boxes7, scores7, idxs7, {"iou_threshold": 0.5, "offset": 0})

    # J6 数值稳定：大坐标 1e4 + 退化框（x2 < x1 负宽度）+ 零面积
    n5 = 64
    idxs5 = _gen_group_idxs(n5, device, seed=23)
    boxes5 = _gen_boxes(n5, device, seed=21, idxs=idxs5) * 10000.0
    boxes5[0] = torch.tensor([5.0, 5.0, -5.0, 8.0])   # 退化: x2 < x1
    boxes5[1] = torch.tensor([1.0, 1.0, 1.0, 9.0])    # 零面积
    cases["j6_degenerate_large_coord"] = (boxes5, _gen_distinct_scores(n5, device, seed=22),
                                          idxs5, {"iou_threshold": 0.5, "offset": 0})

    # -- J9 批分布极值档（r13 mode=3 段表驱动路径专档，§12.6 决断 9）--
    # a) 单批独占（C=1 单段 → kernel batchOff[1]==N 选路稠密兜底形态）
    idxs_a = torch.zeros(2048, dtype=torch.int64, device=device)
    cases["j9_single_batch_n2048"] = (_gen_boxes(2048, device, seed=71, idxs=idxs_a),
                                      _gen_distinct_scores(2048, device, seed=72), idxs_a,
                                      {"iou_threshold": 0.5, "offset": 0})
    # b) 混合极端：1 批 1000 + 60 小批(3~6 框) + 200 单框批共存
    parts = [torch.zeros(1000, dtype=torch.int64, device=device)]
    val = 1
    for k in range(60):
        parts.append(torch.full((3 + (k % 4),), val, dtype=torch.int64, device=device))
        val += 1
    for _ in range(200):
        parts.append(torch.tensor([val], dtype=torch.int64, device=device))
        val += 1
    idxs_b = torch.cat(parts)
    n_b = idxs_b.numel()
    cases["j9_mixed_extreme"] = (_gen_boxes(n_b, device, seed=73, idxs=idxs_b),
                                 _gen_distinct_scores(n_b, device, seed=74), idxs_b,
                                 {"iou_threshold": 0.5, "offset": 0})
    # c) 稀疏批号（0/999/123456/2^24-1 域内上界；大 idx 不能作分组聚簇下标 → 非分组生成）
    idxs_c = torch.repeat_interleave(
        torch.tensor([0, 999, 123456, (1 << 24) - 1], dtype=torch.int64, device=device),
        torch.tensor([50, 60, 70, 80], dtype=torch.int64))
    n_c = idxs_c.numel()
    cases["j9_sparse_batchid"] = (_gen_boxes(n_c, device, seed=75),
                                  _gen_distinct_scores(n_c, device, seed=76), idxs_c,
                                  {"iou_threshold": 0.5, "offset": 0})
    # d) 域内大 idx 相邻批（2^24-2 / 2^24-1：fp32 平移坍缩边界, 域门内不触发兜底）
    idxs_d = torch.repeat_interleave(
        torch.tensor([(1 << 24) - 2, (1 << 24) - 1], dtype=torch.int64, device=device),
        torch.tensor([30, 30], dtype=torch.int64))
    n_d = idxs_d.numel()
    cases["j9_bigidx_in_domain"] = (_gen_boxes(n_d, device, seed=77),
                                    _gen_distinct_scores(n_d, device, seed=78), idxs_d,
                                    {"iou_threshold": 0.5, "offset": 0})
    # e) cast 碰撞碎片化（idx=2^24+2/2^24+4 同 fp32 cast 同平移量 → csrc stable 排序
    #    布局交错 + kernel idx 域门捕获 → C=1 兜底序无关位级保真）
    idxs_e = torch.tensor(([2 ** 24 + 2] * 20 + [2 ** 24 + 4] * 20) * 2,
                          dtype=torch.int64, device=device)
    n_e = idxs_e.numel()
    cases["j9_cast_collision"] = (_gen_boxes(n_e, device, seed=79),
                                  _gen_distinct_scores(n_e, device, seed=80), idxs_e,
                                  {"iou_threshold": 0.5, "offset": 0})
    # f) 负 idx + 域外混合（-3 / 0 / -2^25 / 2^24：域门全捕获走兜底）
    idxs_f = torch.tensor(([-3] * 15 + [0] * 15 + [-(1 << 25)] * 15 + [1 << 24] * 15),
                          dtype=torch.int64, device=device)
    n_f = idxs_f.numel()
    cases["j9_neg_and_out_domain"] = (_gen_boxes(n_f, device, seed=81),
                                      _gen_distinct_scores(n_f, device, seed=82), idxs_f,
                                      {"iou_threshold": 0.5, "offset": 0})
    # g) offset=1 单批（宽高语义 + C=1 单段选路）
    idxs_g = torch.zeros(500, dtype=torch.int64, device=device)
    cases["j9_offset1_single_batch"] = (_gen_boxes(500, device, seed=83, idxs=idxs_g),
                                        _gen_distinct_scores(500, device, seed=84), idxs_g,
                                        {"iou_threshold": 0.5, "offset": 1})
    # h) thr=0.1 重抑制多批（段表驱动稀疏路径充分抑制覆盖）
    idxs_h = _gen_group_idxs(1500, device, seed=85)
    cases["j9_thr01_heavy"] = (_gen_boxes(1500, device, seed=86, idxs=idxs_h),
                               _gen_distinct_scores(1500, device, seed=87), idxs_h,
                               {"iou_threshold": 0.1, "offset": 0})
    _CASES_CACHE = cases
    return cases


# ==========================================
# 判据函数（NPU TestCase 与 CPU 验证/自检共用）
# ==========================================

def check_contract(boxes, scores, idxs, keep, num_out, iou_threshold):
    """型 3 结构不变量 + J5 全零检出（OD-11）。全部 case 必检：
    keep (M,) int64 / num_out (1,) int64 / M == num_out <= N / 索引无重复且
    ∈ [0, N) / 按 score 降序 / N>0 且 thr<1 时 M>=1（贪心最高分必保留）。"""
    n = boxes.shape[0]
    assert keep.dtype == torch.int64 and keep.dim() == 1, "keep 应为 (M,) int64"
    assert num_out.dtype == torch.int64 and tuple(num_out.shape) == (1,), \
        "num_out 应为 (1,) int64"
    assert int(num_out.item()) == keep.numel(), "num_out 应等于 keep 长度"
    assert keep.numel() <= n, "M 应 <= N"
    if n > 0 and iou_threshold < 1.0:
        assert keep.numel() >= 1, \
            "全零输出检出（OD-11）: N>0 且 thr<1 时贪心必保留最高分框, M>=1"
    if keep.numel() > 0:
        assert keep.min().item() >= 0 and keep.max().item() < n, "keep 索引越界"
        assert torch.unique(keep).numel() == keep.numel(), "keep 存在重复索引"
        s = scores[keep]
        if s.numel() > 1:
            assert bool((s[:-1] >= s[1:]).all()), "keep 未按 score 降序"


def check_bitwise(keep_golden, num_out_golden, keep_x, num_out_x):
    """J1 位级主判据（型 1）: keep 逐元素 + 序级双比对（列表相等同时保证元素
    集合与顺序一致）, num_out 一致; int64 精确, atol=rtol=0。
    NPU 张量先统一 detach().cpu() 再比对。"""
    keep_x = keep_x.detach().cpu()
    num_out_x = num_out_x.detach().cpu()
    assert keep_x.dtype == torch.int64, f"keep dtype={keep_x.dtype}, 应 int64"
    assert num_out_x.dtype == torch.int64, f"num_out dtype={num_out_x.dtype}, 应 int64"
    assert keep_x.tolist() == keep_golden.tolist(), (
        f"J1 位级不一致:\n  golden keep={keep_golden.tolist()[:10]}(len="
        f"{keep_golden.numel()})\n  实际   keep={keep_x.tolist()[:10]}(len={keep_x.numel()})")
    assert int(num_out_x.item()) == int(num_out_golden.item()), (
        f"J1 num_out 不一致: golden={int(num_out_golden.item())} "
        f"实际={int(num_out_x.item())}")


def check_nms_invariant(boxes, idxs, keep, iou_threshold, offset):
    """型 2/3 NMS 不变量：保留框中同组任意两框 IoU <= iou_threshold（恒检）。

    [mmcv 路线] IoU 在平移坐标系下检验（与 wrapper 同式取 max_coordinate）:
    算子实际在平移坐标上贪心，大组号平移量 ~2^24+ 处 fp32 ulp 漂移会使原始
    坐标 IoU 与平移坐标 IoU 在临界对上翻转，判据须与算子同坐标系。"""
    if keep.numel() <= 1:
        return
    boxes, idxs, keep = boxes.cpu(), idxs.cpu(), keep.cpu()
    max_coordinate = boxes.max()
    shifts = idxs.to(boxes.dtype) * (max_coordinate + 1)
    boxes = boxes + shifts[:, None]
    kb, ki = boxes[keep], idxs[keep]
    kx1, ky1, kx2, ky2 = kb[:, 0], kb[:, 1], kb[:, 2], kb[:, 3]
    kareas = (kx2 - kx1 + offset) * (ky2 - ky1 + offset)
    m = keep.numel()
    # [fix] 原 O(M) 迭代 × ~12 次 torch 派发（M~5k 时数千次派发/case）改为
    # 1024 行分块广播一次算出（逐元素同式，位级一致）；1024² fp32 块 ~4MB/张量
    for s0 in range(0, m, 1024):
        s1 = min(s0 + 1024, m)
        xx1 = torch.maximum(kx1[s0:s1, None], kx1[None, :])
        yy1 = torch.maximum(ky1[s0:s1, None], ky1[None, :])
        xx2 = torch.minimum(kx2[s0:s1, None], kx2[None, :])
        yy2 = torch.minimum(ky2[s0:s1, None], ky2[None, :])
        inter = (torch.clamp(xx2 - xx1 + offset, min=0)
                 * torch.clamp(yy2 - yy1 + offset, min=0))
        union = kareas[s0:s1, None] + kareas[None, :] - inter
        iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
        same = ki[s0:s1, None] == ki[None, :]
        # 排除自身对（自身 IoU=1 恒真）：same 形状 (块行, 全 M)，自身对位于列 s0:s1 的对角线
        # [fix] 原 ~torch.eye(s1-s0) 在 m>1024 时与 (块行, M) 形状不匹配，改为对角掩码构造
        diag = torch.zeros(s1 - s0, m, dtype=torch.bool)
        diag[torch.arange(s1 - s0), torch.arange(s0, s1)] = True
        same = same & ~diag
        assert not bool((iou[same] > iou_threshold).any()), \
            "保留框中存在同组 IoU > 阈值的框对（NMS 不变量破坏）"


# 语义构造 case 手推期望（独立于 golden 现算的推导值, CPU 验证与 NPU 对拍共用）:
#   j2_cross_group_keep: 框0/框1 同组 IoU=1>0.5 抑制, 框2 跨组不比较 -> [0,2]
#   j2_same_group_overlap: 3 框同组全重叠 IoU=1, 只留最高分 -> [0]
#   j3_iou_eq_threshold: inter=1x1, union=2+1-1=2, IoU=0.5;
#       thr=0.5 严格大于不抑制 -> [0,1]; j3_iou_gt_threshold: thr=0.4999 抑制 -> [0]
#   j4: 框0=[0,0,9,9] 框1=[0,0,10,10]; offset=0 IoU=81/100=0.81<0.82 -> [0,1];
#       offset=1 IoU=100/121≈0.8264>0.82 -> [0]
#   j7_domain_out（mmcv 平移 fp32 舍入语义, 手推）: max_coordinate=10,
#       组平移量 11c —— 组-1 平移 -11（精确, 框宽不变）IoU=1 互抑 -> [0];
#       组0 不平移 -> [3]; 组 2^25 平移 369098752(=1.011*2^28, 精确),
#       x2=10+369098752 舍到 369098752（ulp=32）→ 框宽坍缩 0 → union=0
#       不抑制 -> [6,7,8] 全留; 组 2^24 平移 184549376, x2 舍到 184549392
#       （ulp=16, 向上）→ 框宽 16 → IoU=1 正常互抑 -> [9]。
#       期望 [0,3,6,7,8,9]（与 mmcv 官方行为逐位一致; 旧组过滤路线为 [0,3,6,9]）
SEMANTIC_EXPECTED = {
    "j2_cross_group_keep": [0, 2],
    "j2_same_group_overlap": [0],
    "j3_iou_eq_threshold": [0, 1],
    "j3_iou_gt_threshold": [0],
    "j4_offset0_keep": [0, 1],
    "j4_offset1_suppress": [0],
    "j7_domain_out": [0, 3, 6, 7, 8, 9],
}


# ==========================================
# golden CPU 验证套件（--validate 触发, 无需 NPU）
# ==========================================

def validate_golden():
    """golden + 生成器 CPU 验证套件（输出逐 case PASS 行）。

    期望值独立重算: 语义构造 case 由手推几何推导（SEMANTIC_EXPECTED 注释给出
    推导链）与 golden 现算交叉核对, 非自带常量自证。"""
    device = torch.device("cpu")
    print("=" * 64)
    print("batched_nms golden 验证报告（CPU 实跑）")
    print("=" * 64)
    print(f"Device: {device}\ntorch: {torch.__version__}")

    cases = _make_case_inputs()

    # -- 1. 随机画像档 + 边界档（契约 + NMS 不变量 + 全零检出 + 特例断言）--
    print("\n[1] 随机画像 + 边界档（契约断言 + NMS 不变量 + 全零检出）")
    for name in ("n9056_aligned16", "n9057_unaligned", "n9058_profile",
                 "n8750_p0", "n12000_vector_max", "n12001_scalar_first",
                 "n0_empty", "n1_single", "n8_small",
                 "dense_groups_n100", "singleton_groups_n100",
                 "disjoint_same_group_n100", "j6_degenerate_large_coord",
                 "j9_single_batch_n2048", "j9_mixed_extreme", "j9_sparse_batchid",
                 "j9_bigidx_in_domain", "j9_cast_collision", "j9_neg_and_out_domain",
                 "j9_offset1_single_batch", "j9_thr01_heavy"):
        boxes, scores, idxs, kw = cases[name]
        keep, num_out = batched_nms_golden(boxes, scores, idxs, **kw)
        check_contract(boxes, scores, idxs, keep, num_out, kw["iou_threshold"])
        check_nms_invariant(boxes, idxs, keep, kw["iou_threshold"], kw["offset"])
        if name == "n1_single":
            assert keep.tolist() == [0], "单框输入应保留自身"
        if name == "n0_empty":
            assert keep.numel() == 0 and int(num_out.item()) == 0, "空输入应返回空 keep"
        if name == "singleton_groups_n100":
            assert keep.numel() == 100, "每框独立组时互不抑制, 应全保留"
        if name == "disjoint_same_group_n100":
            assert keep.numel() == 100, "同组全不重叠时互不抑制, 应全保留"
        print(f"  {name}: N={boxes.shape[0]} M={int(num_out.item())} ... PASS")

    # -- 2. 阈值扫描档（同输入 thr=0.3/0.5/0.7, M 单调不减）--
    print("\n[2] 阈值扫描（同输入 iou_threshold=0.3/0.5/0.7, M 单调不减）")
    boxes, scores, idxs, _ = cases["n9056_aligned16"]
    m_prev = None
    for thr in (0.3, 0.5, 0.7):
        keep, num_out = batched_nms_golden(boxes, scores, idxs,
                                           iou_threshold=thr, offset=0)
        check_contract(boxes, scores, idxs, keep, num_out, thr)
        m = int(num_out.item())
        if m_prev is not None:
            assert m >= m_prev, "阈值越大抑制越少, M 应单调不减"
        m_prev = m
        print(f"  n9056 thr={thr}: M={m} ... PASS")

    # -- 3. 语义判据档（手推期望表 vs golden 现算交叉核对）--
    print("\n[3] 语义判据（J2/J3/J4/J7, 手推期望 vs golden 现算）")
    for name, expected in SEMANTIC_EXPECTED.items():
        boxes, scores, idxs, kw = cases[name]
        keep, num_out = batched_nms_golden(boxes, scores, idxs, **kw)
        check_contract(boxes, scores, idxs, keep, num_out, kw["iou_threshold"])
        assert keep.tolist() == expected, \
            f"{name} 手推期望 {expected}, 实得 {keep.tolist()}"
        print(f"  {name}: keep={expected} ... PASS")

    # -- 4. API 对比（torchvision.ops.nms 单类语义交叉验证, 可选依赖）--
    print("\n[4] API 交叉对比（torchvision 单类语义, 未安装则 SKIP）")
    try:
        from torchvision.ops import nms as tv_nms
    except ImportError:
        tv_nms = None
        print("  torchvision 未安装, SKIP")
    if tv_nms is not None:
        for n, seed in [(64, 31), (1024, 32)]:
            bt = _gen_boxes(n, device, seed=seed)
            st = _gen_distinct_scores(n, device, seed=seed + 1)
            zt = torch.zeros(n, dtype=torch.int64)
            keep_t, _ = batched_nms_golden(bt, st, zt, iou_threshold=0.5, offset=0)
            assert keep_t.tolist() == tv_nms(bt, st, 0.5).tolist(), \
                f"与 torchvision.ops.nms 结果不一致 (N={n})"
            print(f"  torchvision.ops.nms 单类语义一致 (N={n}) ... PASS")

    print("\n" + "=" * 64)
    print("所有验证通过")
    print("=" * 64)


# ==========================================
# NPU 对拍 TestCase（无 torch_npu 时不定义; NPU 机默认 run_tests 执行）
# ==========================================

# [fix] golden 结果缓存：按 (case, thr, offset) 键缓存确定性 golden 输出，
# 阈值扫描/重复 case 不再重算 Python 逐框贪心（单次 O(N) 迭代 × ~10 dispatch）
_GOLDEN_CACHE = {}

if _HAS_NPU:
    torch.npu.config.allow_internal_format = False
    torch_npu.npu.set_compile_mode(jit_compile=False)

    # 环境兼容补丁: transfer_to_npu 将 torch.cuda 映射至 npu 后
    # get_device_capability() 返回 None, torch_npu.testing.testcase 导入链
    # 抛 TypeError —— 注入合法 capability 元组。
    if torch.cuda.is_available() and torch.cuda.get_device_capability() is None:
        torch.cuda.get_device_capability = lambda *args, **kwargs: (5, 3)

    from torch_npu.testing.testcase import TestCase, run_tests

    class TestBatchedNms(TestCase):
        """batched_nms NPU 对拍（每 case: CPU 生成输入 → NPU 执行 → .cpu() 对拍 golden）。"""

        def _run_case(self, name, thr=0.5):
            t0 = time.perf_counter()
            boxes, scores, idxs, kw = _make_case_inputs()[name]
            if thr is not None:  # thr=None 用各用例设计阈值（如 j3_gt=0.4999/j4=0.82）
                kw = dict(kw)
                kw["iou_threshold"] = thr
            # golden 基线（CPU 确定性路径, [fix] 按 (case, thr, offset) 缓存）
            key = (name, float(kw["iou_threshold"]), int(kw["offset"]))
            if key not in _GOLDEN_CACHE:
                _GOLDEN_CACHE[key] = batched_nms_golden(boxes, scores, idxs, **kw)
            keep_g, num_g = _GOLDEN_CACHE[key]
            t1 = time.perf_counter()
            # NPU 执行（score 降序排序与 keep 映射由算子内部完成，csrc，torchvision.ops.nms 同构）
            keep_n, num_n = ad_driving.batched_nms(
                boxes.npu(), scores.npu(), idxs.npu(),
                kw["iou_threshold"], kw["offset"])
            keep_n, num_n = keep_n.cpu(), num_n.cpu()
            t2 = time.perf_counter()
            # 判据链: 型 3 恒检 → J1 位级 → NMS 不变量
            check_contract(boxes, scores, idxs, keep_n, num_n, kw["iou_threshold"])
            check_bitwise(keep_g, num_g, keep_n, num_n)
            check_nms_invariant(boxes, idxs, keep_n, kw["iou_threshold"], kw["offset"])
            # [fix] per-case 计时与进度（原实现黑盒无输出，无法区分"慢"与"挂死"）
            print(f"[case] {name}: N={boxes.shape[0]} M(g)={keep_g.numel()} "
                  f"M(npu)={keep_n.numel()} golden={t1 - t0:.2f}s "
                  f"npu={t2 - t1:.2f}s check={time.perf_counter() - t2:.2f}s", flush=True)
            return keep_g, num_g, keep_n, num_n

        def test_01_align_profile_cases(self):
            """N 对齐档 9056/9057/9058 + 8750 + J8 卡点 12000（mode=3 VECTOR）。

            [fix] n12001（mode=1 SCALAR 首档）拆到 test_09 单独执行——SCALAR 路径
            为逐对 O(N²) 贪心，N=12001 即 1.44 亿对，设备端分钟级，混在本方法里
            会拖住全套件且无法区分"慢"与"挂死"。"""
            for name in ("n9056_aligned16", "n9057_unaligned", "n9058_profile",
                         "n8750_p0", "n12000_vector_max"):
                self._run_case(name)

        def test_02_boundary_cases(self):
            """边界档 N=0/1/8。"""
            for name in ("n0_empty", "n1_single", "n8_small"):
                self._run_case(name)

        def test_03_threshold_sweep(self):
            """iou_threshold 0.3/0.5/0.7 同输入扫描, M 单调不减（N=9056）。"""
            m_prev = None
            for thr in (0.3, 0.5, 0.7):
                _, num_g, _, _ = self._run_case("n9056_aligned16", thr=thr)
                m = int(num_g.item())
                if m_prev is not None:
                    assert m >= m_prev, "阈值越大抑制越少, M 应单调不减"
                m_prev = m

        def test_04_semantic_j2_j3_j4(self):
            """J2 同组抑制/跨组保留 + J3 严格大于 + J4 offset 语义（期望值手推）。"""
            for name in ("j2_cross_group_keep", "j2_same_group_overlap",
                         "j3_iou_eq_threshold", "j3_iou_gt_threshold",
                         "j4_offset0_keep", "j4_offset1_suppress"):
                _, _, keep_n, _ = self._run_case(name, thr=None)
                expected = SEMANTIC_EXPECTED[name]
                assert keep_n.tolist() == expected, \
                    f"{name} NPU 输出 {keep_n.tolist()} != 手推期望 {expected}"

        def test_05_j7_domain_out(self):
            """J7 idxs 域外（-1/2^25/2^24）混合分组（mmcv 平移精度语义）。"""
            _, _, keep_n, _ = self._run_case("j7_domain_out")
            assert keep_n.tolist() == SEMANTIC_EXPECTED["j7_domain_out"], \
                f"域外分组手推期望 [0,3,6,7,8,9]（mmcv 平移 fp32 舍入语义）, " \
                f"NPU 实得 {keep_n.tolist()}"

        def test_06_batch_distribution(self):
            """多 batch idxs 分布: 密集单组/独立成组/同组全不重叠。"""
            for name in ("dense_groups_n100", "singleton_groups_n100",
                         "disjoint_same_group_n100"):
                self._run_case(name)

        def test_07_j6_degenerate(self):
            """J6 数值稳定: 大坐标 1e4 + 退化框（x2<x1）/零面积。"""
            self._run_case("j6_degenerate_large_coord")

        def test_08_batch_extremes(self):
            """J9 批分布极值（mode=3 段表驱动专档）: 单批独占/混合极端/稀疏批号/
            域内大 idx 坍缩/cast 碰撞碎片化/负 idx+域外/offset=1 单批/thr=0.1 重抑制。"""
            for name in ("j9_single_batch_n2048", "j9_mixed_extreme", "j9_sparse_batchid",
                         "j9_bigidx_in_domain", "j9_cast_collision", "j9_neg_and_out_domain",
                         "j9_offset1_single_batch", "j9_thr01_heavy"):
                self._run_case(name)

        @unittest.skipUnless(os.environ.get("BNMS_RUN_SLOW") == "1",
                             "SCALAR O(N^2) 慢档（设备端分钟级）；设 BNMS_RUN_SLOW=1 启用")
        def test_09_j8_scalar_first(self):
            """J8 卡点：N=12001 跨过 VECTOR 上界 1 框 → mode=1 SCALAR 路径位级对拍。"""
            self._run_case("n12001_scalar_first")


# ==========================================
# CPU 判据自检（无 NPU 环境的测试有效性反向核对）
# ==========================================

def self_test():
    """判据故障注入反向核对: 用 golden 现算正确基线, 注入 7 类缺陷, 断言判据
    函数必然 raise AssertionError —— A 全零输出 / B 漏选 / C 换位（降序破坏）/
    D num_out 错值 / E 索引越界。返回检出数（应为 7）。"""
    device = torch.device("cpu")
    cases = _make_case_inputs()
    n_fail_detected = 0

    def _expect_caught(fn, tag):
        nonlocal n_fail_detected
        try:
            fn()
        except AssertionError:
            n_fail_detected += 1
            print(f"  [{tag}] 判据检出 AssertionError ... PASS")
            return
        raise RuntimeError(f"[{tag}] 判据未检出注入缺陷 —— 测试有效性失效（FAIL）")

    # 基线 case: n8_small（M>=3, 可控）
    boxes, scores, idxs, kw = cases["n8_small"]
    keep_g, num_g = batched_nms_golden(boxes, scores, idxs, **kw)
    assert keep_g.numel() >= 3, "自检基线 M 应 >=3"

    # 0) 正确基线不误报
    check_contract(boxes, scores, idxs, keep_g, num_g, kw["iou_threshold"])
    check_bitwise(keep_g, num_g, keep_g, num_g)
    print("  [baseline] 正确基线全判据通过（不误报） ... PASS")

    # A) 全零输出注入: keep 空 + num_out=0
    _expect_caught(lambda: check_contract(
        boxes, scores, idxs, torch.zeros(0, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64), 0.5), "A1 全零输出->契约(OD-11)")
    _expect_caught(lambda: check_bitwise(
        keep_g, num_g, torch.zeros(0, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64)), "A2 全零输出->位级")

    # B) 漏选注入: keep 去掉最后一个保留框, num_out 同步减 1
    keep_b = keep_g[:-1].clone()
    num_b = torch.tensor([keep_b.numel()], dtype=torch.int64)
    _expect_caught(lambda: check_bitwise(keep_g, num_g, keep_b, num_b), "B 漏选")

    # C) 换位注入: 交换相邻两个保留框（破坏 score 降序, 元素集合不变）
    keep_c = keep_g.clone()
    keep_c[0], keep_c[1] = keep_c[1].clone(), keep_c[0].clone()
    num_c = torch.tensor([keep_c.numel()], dtype=torch.int64)
    _expect_caught(lambda: check_contract(boxes, scores, idxs, keep_c, num_c, 0.5),
                   "C 换位(降序破坏)")
    _expect_caught(lambda: check_bitwise(keep_g, num_g, keep_c, num_c),
                   "C2 换位->位级(序级)")

    # D) num_out 错值注入
    _expect_caught(lambda: check_contract(
        boxes, scores, idxs, keep_g,
        torch.tensor([keep_g.numel() + 1], dtype=torch.int64), 0.5), "D num_out 错值")

    # E) 索引越界注入
    keep_e = keep_g.clone()
    keep_e[-1] = boxes.shape[0]  # 越界到 N
    _expect_caught(lambda: check_contract(boxes, scores, idxs, keep_e, num_g, 0.5),
                   "E 索引越界")

    print(f"  故障注入反向核对: {n_fail_detected}/7 类缺陷全部被判据检出 ... PASS")
    return n_fail_detected


# ==========================================
# 单 shape profiling + 纯算子时延（--profile, 需 NPU; 输出均为可再生成产物）
# ==========================================

PROFILE_CASE = "n9058_profile"
N_BOXES = 9058
WAIT_STEPS, WARMUP_STEPS, ACTIVE_STEPS = 4, 2, 16   # profiling: wait + warmup + active
BENCH_ITERS = 100                                    # 纯算子时延统计轮数
PROFILE_DIR = os.path.join(".", "profiling_batched_nms_ad_driving", f"{N_BOXES}_fp32")
KERNEL_CSV = os.path.join(".", "kernel_stats_batched_nms_ad_driving.csv")
PERF_CSV = os.path.join(".", "perf_batched_nms_ad_driving_fp32.csv")


def _sorted_stats(per_name):
    return {k: per_name[k] for k in sorted(
        per_name, key=lambda n: -(per_name[n]["host_us"] + per_name[n]["device_us"]))}


def kernel_stats(prof_dir):
    """提取 profiling 产物逐算子统计 {name: {count, host_us, device_us}}
    （按 host+device 总耗时降序）。

    优先 kernel_details.csv（device kernel 明细, host_us 记 0）; 无该文件时回退
    operator_details.csv（Ascend910 上 TASK 表解析失败的兜底, 含 Host 级汇总,
    同步算子的 host total 含 device 等待时间）。
    返回 (stats, source), source ∈ {"kernel_details", "operator_details", "none"}。
    """
    specs = [  # (文件名, device 耗时列, host 耗时列)
        ("kernel_details.csv", "Duration(us)", None),
        ("operator_details.csv", "Device Self Duration(us)", "Host Total Duration(us)"),
    ]
    for fname, dev_col, host_col in specs:
        files = glob.glob(os.path.join(prof_dir, "*", "ASCEND_PROFILER_OUTPUT", fname))
        if not files:
            files = glob.glob(os.path.join(prof_dir, "**", fname), recursive=True)
        if not files:
            continue
        per_name = {}
        with open(sorted(files)[-1]) as f:
            for row in csv.DictReader(f):
                name = row.get("Name", "")
                if not name:
                    continue
                s = per_name.setdefault(name, {"count": 0, "host_us": 0.0,
                                               "device_us": 0.0})
                s["count"] += 1
                s["device_us"] += float(row.get(dev_col) or 0)
                if host_col:
                    s["host_us"] += float(row.get(host_col) or 0)
        return _sorted_stats(per_name), fname[:-len(".csv")]
    return {}, "none"


def save_kernel_stats(stats, source, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel_name", "count", "host_us", "device_us",
                    "avg_host_us", "avg_device_us", "source"])
        for name, s in stats.items():
            w.writerow([name, s["count"], f"{s['host_us']:.2f}",
                        f"{s['device_us']:.2f}",
                        f"{s['host_us'] / s['count']:.2f}",
                        f"{s['device_us'] / s['count']:.2f}", source])


def run_profile(device=0):
    """单 shape（N=9058, fp32）: 精度校验 -> profiling(wait/warmup/active) ->
    纯算子时延。输入取 _make_case_inputs 的 n9058_profile 档（固定 seed 确定性
    生成, 不落盘）, 与 test_01 NPU 对拍共用同一数据路径。
    """
    torch.npu.set_device(device)
    boxes, scores, idxs, kw = _make_case_inputs()[PROFILE_CASE]
    assert tuple(boxes.shape) == (N_BOXES, 4), tuple(boxes.shape)
    iou_threshold, offset = kw["iou_threshold"], kw["offset"]

    # -- 精度校验（1 次, NPU 执行 + CPU golden 位级对拍, 复用判据函数）--
    keep_n, num_n = ad_driving.batched_nms(
        boxes.npu(), scores.npu(), idxs.npu(), iou_threshold, offset)
    keep_g, num_g = batched_nms_golden(boxes, scores, idxs, **kw)
    check_contract(boxes, scores, idxs, keep_n.cpu(), num_n.cpu(), iou_threshold)
    check_bitwise(keep_g, num_g, keep_n, num_n)
    check_nms_invariant(boxes, idxs, keep_n.cpu(), iou_threshold, offset)
    num_keep = keep_g.numel()
    print(f"[accuracy] ad_driving.batched_nms N={N_BOXES} M={num_keep}: "
          f"位级一致 (atol=rtol=0) PASS")

    # -- profiling: 每步调用一次算子 --
    # 轻量采集（不开 AIC metrics）: Ascend910 实测开启后 kernel_details 的 TASK
    # 表解析失败, 且 AI CPU kernel（aclnnNonzeroV2）采集下偶发秒级卡顿畸变。
    b_npu, s_npu, i_npu = boxes.npu(), scores.npu(), idxs.npu()
    with torch_npu.profiler.profile(
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                export_type=torch_npu.profiler.ExportType.Text,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1
            ),
            profile_memory=False,
            record_shapes=False,
            schedule=torch_npu.profiler.schedule(
                wait=WAIT_STEPS,      # 跳过前几步
                warmup=WARMUP_STEPS,  # 预热（结果会被丢弃）
                active=ACTIVE_STEPS,  # 记录有效数据
                repeat=1
            ),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(PROFILE_DIR)
    ) as prof:
        for step in range(WAIT_STEPS + WARMUP_STEPS + ACTIVE_STEPS):
            out = ad_driving.batched_nms(b_npu, s_npu, i_npu,
                                         iou_threshold, offset)
            torch.npu.synchronize()
            prof.step()
            print(f"process {step} ", out[0].shape)

    # -- kernel 统计（active 窗口内）--
    stats, stats_source = kernel_stats(PROFILE_DIR)
    save_kernel_stats(stats, stats_source, KERNEL_CSV)
    host_all_us = sum(s["host_us"] for s in stats.values())
    device_all_us = sum(s["device_us"] for s in stats.values())
    host_nms_us = sum(s["host_us"] for n, s in stats.items() if "nms" in n.lower())
    device_nms_us = sum(s["device_us"] for n, s in stats.items() if "nms" in n.lower())
    kernel_all_avg_us = (device_all_us or host_all_us) / ACTIVE_STEPS
    kernel_nms_avg_us = (device_nms_us or host_nms_us) / ACTIVE_STEPS
    print(f"[kernel] source={stats_source}, active={ACTIVE_STEPS} 步, "
          f"共 {len(stats)} 类算子/kernel, per-iter all={kernel_all_avg_us:.1f}us, "
          f"nms-core={kernel_nms_avg_us:.1f}us")
    print("[kernel] top10 (by total_us):")
    for name, s in list(stats.items())[:10]:
        print(f"    {name}: count={s['count']} host={s['host_us']:.1f}us "
              f"device={s['device_us']:.1f}us")

    # -- 纯算子时延（不含数据加载）--
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(BENCH_ITERS):
        out = ad_driving.batched_nms(b_npu, s_npu, i_npu,
                                     iou_threshold, offset)
    torch.npu.synchronize()
    avg_ms = (time.perf_counter() - t0) / BENCH_ITERS * 1e3
    print(f"[perf] ad_driving.batched_nms shape=({N_BOXES},4) fp32: "
          f"avg_time={avg_ms:.3f}ms over {BENCH_ITERS} iters, M={num_keep}, "
          f"per-iter kernel_all={kernel_all_avg_us:.1f}us")

    result = {
        "op": "ad_driving.batched_nms",
        "shape": f"{N_BOXES}x4",
        "dtype": "fp32",
        "num_input": N_BOXES,
        "num_keep": num_keep,
        "accuracy": "PASS",
        "avg_time_ms": f"{avg_ms:.3f}",
        "stats_source": stats_source,
        "kernel_all_avg_us": f"{kernel_all_avg_us:.1f}",
        "kernel_nms_avg_us": f"{kernel_nms_avg_us:.1f}",
    }
    with open(PERF_CSV, "w") as f:
        f.write("op,shape,dtype,num_input,num_keep,accuracy,avg_time_ms,"
                "stats_source,kernel_all_avg_us,kernel_nms_avg_us\n")
        f.write(",".join(str(v) for v in result.values()) + "\n")
    print(f"[perf] summary saved to {PERF_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="batched_nms golden + NPU 对拍测试"
                    "（NPU 机默认 run_tests; 无 NPU 机执行 CPU 判据自检）")
    parser.add_argument("--validate", action="store_true",
                        help="golden + 生成器 CPU 验证套件（无需 NPU）")
    parser.add_argument("--profile", action="store_true",
                        help="单 shape (N=9058, fp32) profiling + kernel 统计 + 纯算子时延（需 NPU）")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备号")
    args = parser.parse_args()

    if args.validate:
        validate_golden()
    elif args.profile:
        if not _HAS_NPU:
            raise SystemExit("--profile 需要 torch_npu/NPU 环境（本机无 torch_npu）")
        run_profile(args.device)
    elif _HAS_NPU:
        run_tests()
    else:
        print("=" * 64)
        print("本机无 torch_npu —— 执行 CPU 判据自检（self_test）")
        print("NPU 对拍用例为预设计（判据谱系 J1-J8 + 型 3 恒检）, 由 NPU 机实拍执行")
        print("=" * 64)
        n = self_test()
        assert n == 7, f"应检出 7 类缺陷, 实检出 {n}"
        print("\n所有 CPU 判据自检通过（7/7 故障注入全检出）")

