# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Self-contained precision/functional test for the fused loss_by_feat operator.
#
# The operator is a vector-only data plane: 12 float32 inputs, 6 float32 outputs
# (cost / iou / ign_mask / valid_mask / argmin_gt / argmin_iou). Selection
# (top-k, dynamic-k, tie-break, conflict resolution) runs in the wrapper, so this
# file checks BOTH layers:
#
#   Part 1  CPU reference   - golden that mirrors the model's _get_targets_single
#                             line by line + deterministic case builder
#   Part 2  NPU helpers     - device move / prior grid / const packing /
#                             independent re-derivation of the 6 raw outputs
#   Part 3  tests           - wrapper 7-tuple vs golden, raw 6 outputs vs the
#                             re-derived spec, analytic device probes, sub-class
#                             targets, guards, randomized neg-ROI sweep and
#                             determinism
#
# Everything needed to run (golden, case builder, helpers) lives in this file;
# there are no sibling-module or case-generator dependencies.
#
# Run on an Ascend NPU environment:
#   python3 test_loss_by_feat.py
#   python3 -m pytest test_loss_by_feat.py -s

import math
import os
import random
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch_npu.testing.testcase import TestCase, run_tests

# Make sibling imports work when run as a script. Do NOT prepend the repo root:
# the source tree's ad_driving/_C is only a .pyi stub, so it would shadow the
# installed wheel and break `import ad_driving` with a missing _C attribute.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ad_driving  # noqa: F401,E402
from ad_driving.ops.loss_by_feat import (  # noqa: E402
    LossByFeatOpConfig,
    build_targets_for_loss,
    is_supported,
    loss_by_feat,
)

# Tolerance / constants shared by the golden and the tests.
TOL = dict(rtol=1e-5, atol=1e-6)
INF = 100000.0       # cost added for rows outside both in_gt and in_centre
EPS = 1.0e-7
IOU_EPS = 1.0e-16
LOG_CLAMP = 100.0
INF_PAD = 1.0e9      # cost added for padded (invalid) gt rows


# ===========================================================================
# Part 1: CPU reference (golden)
# ===========================================================================

def _pair(x):
    if isinstance(x, (tuple, list)):
        return int(x[0]), int(x[1])
    return int(x), int(x)


def grid_priors_single_level(feat_h: int, feat_w: int, stride, dtype, device):
    """MlvlPointGenerator with offset = 0 (NOT the mmdet default 0.5)."""
    stride_w, stride_h = _pair(stride)
    shift_x = torch.arange(0, feat_w, device=device, dtype=dtype) * stride_w
    shift_y = torch.arange(0, feat_h, device=device, dtype=dtype) * stride_h
    yy, xx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    xx, yy = xx.reshape(-1), yy.reshape(-1)
    sw = torch.full_like(xx, float(stride_w))
    sh = torch.full_like(yy, float(stride_h))
    return torch.stack([xx, yy, sw, sh], dim=-1)


def grid_priors(featmap_sizes, strides, dtype, device):
    return [grid_priors_single_level(h, w, strides[i], dtype, device)
            for i, (h, w) in enumerate(featmap_sizes)]


def bbox_decode(priors: torch.Tensor, bbox_preds: torch.Tensor) -> torch.Tensor:
    xys = bbox_preds[..., :2] * priors[:, 2:] + priors[:, :2]
    whs = bbox_preds[..., 2:].exp() * priors[:, 2:]
    return torch.stack([
        xys[..., 0] - whs[..., 0] / 2, xys[..., 1] - whs[..., 1] / 2,
        xys[..., 0] + whs[..., 0] / 2, xys[..., 1] + whs[..., 1] / 2], dim=-1)


def bbox_overlaps(bboxes1: torch.Tensor, bboxes2: torch.Tensor, aligned: bool = False):
    if bboxes1.numel() == 0 or bboxes2.numel() == 0:
        n, m = bboxes1.shape[0], bboxes2.shape[0]
        return bboxes1.new_zeros((n,) if aligned else (n, m))
    if aligned:
        lt = torch.max(bboxes1[:, :2], bboxes2[:, :2])
        rb = torch.min(bboxes1[:, 2:], bboxes2[:, 2:])
        inter = (rb - lt).clamp(min=0)
        inter = inter[:, 0] * inter[:, 1]
        area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
        area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
        union = area1 + area2 - inter
    else:
        lt = torch.max(bboxes1[:, None, :2], bboxes2[None, :, :2])
        rb = torch.min(bboxes1[:, None, 2:], bboxes2[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
        area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
        union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=IOU_EPS)


def get_in_gt_and_in_center_info(priors, gt_bboxes, center_radius=2.5):
    num_gt = gt_bboxes.size(0)
    rx = priors[:, 0].unsqueeze(1).repeat(1, num_gt)
    ry = priors[:, 1].unsqueeze(1).repeat(1, num_gt)
    rsx = priors[:, 2].unsqueeze(1).repeat(1, num_gt)
    rsy = priors[:, 3].unsqueeze(1).repeat(1, num_gt)

    deltas = torch.stack([rx - gt_bboxes[:, 0], ry - gt_bboxes[:, 1],
                          gt_bboxes[:, 2] - rx, gt_bboxes[:, 3] - ry], dim=1)
    is_in_gts = deltas.min(dim=1).values > 0
    is_in_gts_all = is_in_gts.sum(dim=1) > 0

    gcx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2.0
    gcy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2.0
    ct = torch.stack([rx - (gcx - center_radius * rsx), ry - (gcy - center_radius * rsy),
                      (gcx + center_radius * rsx) - rx, (gcy + center_radius * rsy) - ry], dim=1)
    is_in_cts = ct.min(dim=1).values > 0
    is_in_cts_all = is_in_cts.sum(dim=1) > 0

    is_in_gts_or_centers = is_in_gts_all | is_in_cts_all
    is_in_boxes_and_centers = (is_in_gts[is_in_gts_or_centers, :]
                               & is_in_cts[is_in_gts_or_centers, :])
    return is_in_gts_or_centers, is_in_boxes_and_centers


def _bce_prob(pred_prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """F.binary_cross_entropy on probabilities (log clamped at -100)."""
    log_p = torch.log(pred_prob).clamp(min=-LOG_CLAMP)
    log_1mp = torch.log1p(-pred_prob).clamp(min=-LOG_CLAMP)
    return -(target * log_p + (1.0 - target) * log_1mp)


def dynamic_k_matching(cost, pairwise_ious, num_gt, valid_mask, candidate_topk=10):
    matching = torch.zeros_like(cost, dtype=torch.uint8)
    k = min(candidate_topk, pairwise_ious.size(0))
    if k > 0:
        topk_ious, _ = torch.topk(pairwise_ious, k, dim=0)
        dynamic_ks = torch.clamp(topk_ious.sum(0).int(), min=1)
    else:
        dynamic_ks = torch.ones((num_gt,), dtype=torch.int32, device=cost.device)

    for gt_idx in range(num_gt):
        ki = min(int(dynamic_ks[gt_idx].item()), cost.size(0))
        if ki <= 0:
            continue
        _, pos_idx = torch.topk(cost[:, gt_idx], k=ki, largest=False)
        matching[:, gt_idx][pos_idx] = 1

    prior_match_gt_mask = matching.sum(1) > 1
    if bool(prior_match_gt_mask.any()):
        _, cost_argmin = torch.min(cost[prior_match_gt_mask, :], dim=1)
        matching[prior_match_gt_mask, :] *= 0
        matching[prior_match_gt_mask, cost_argmin] = 1

    fg_mask_inboxes = matching.sum(1) > 0
    num_valid = int(valid_mask.sum().item())
    if fg_mask_inboxes.numel() != num_valid:
        fg_mask_inboxes = torch.nn.functional.pad(
            fg_mask_inboxes[:num_valid],
            (0, max(0, num_valid - fg_mask_inboxes.numel())))
    valid_mask[valid_mask.clone()] = fg_mask_inboxes

    matched_gt_inds = matching[fg_mask_inboxes, :].argmax(1)
    matched_pred_ious = (matching * pairwise_ious).sum(1)[fg_mask_inboxes]
    return matched_pred_ious, matched_gt_inds


def simota_assign(priors, decoded_bboxes, pred_scores, gt_bboxes, gt_labels,
                  ign_bboxes=None, center_radius=2.5, candidate_topk=10,
                  iou_weight=3.0, cls_weight=1.0):
    num_gt = gt_bboxes.size(0)
    num_bboxes = decoded_bboxes.size(0)
    assigned_gt_inds = decoded_bboxes.new_full((num_bboxes,), 0, dtype=torch.long)

    num_ign = 0 if ign_bboxes is None else ign_bboxes.size(0)
    if num_ign > 0:
        ignore_mask, _ = get_in_gt_and_in_center_info(priors, ign_bboxes, center_radius)
        assigned_gt_inds[ignore_mask] = -100

    if num_gt == 0 or num_bboxes == 0:
        max_overlaps = decoded_bboxes.new_zeros((num_bboxes,))
        assigned_labels = decoded_bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
        return assigned_gt_inds, max_overlaps, assigned_labels

    valid_mask, in_boxes_and_centers = get_in_gt_and_in_center_info(
        priors, gt_bboxes, center_radius)
    valid_bbox = decoded_bboxes[valid_mask]
    valid_scores = pred_scores[valid_mask]

    if valid_bbox.size(0) == 0:
        max_overlaps = decoded_bboxes.new_zeros((num_bboxes,))
        assigned_labels = decoded_bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
        return assigned_gt_inds, max_overlaps, assigned_labels

    pairwise_ious = bbox_overlaps(valid_bbox, gt_bboxes)
    iou_cost = -torch.log(pairwise_ious + EPS)

    gt_onehot = torch.nn.functional.one_hot(
        gt_labels.to(torch.int64), pred_scores.shape[-1]).float()
    gt_onehot = gt_onehot.unsqueeze(0).repeat(valid_scores.size(0), 1, 1)
    valid_scores_r = valid_scores.unsqueeze(1).repeat(1, num_gt, 1)
    cls_cost = _bce_prob(valid_scores_r.float(), gt_onehot).sum(-1)

    cost_matrix = cls_cost * cls_weight + iou_cost * iou_weight
    cost_matrix = cost_matrix + (~in_boxes_and_centers).to(cost_matrix.dtype) * INF

    matched_ious, matched_gt_inds = dynamic_k_matching(
        cost_matrix, pairwise_ious, num_gt, valid_mask, candidate_topk)

    assigned_gt_inds[valid_mask] = matched_gt_inds + 1
    assigned_labels = assigned_gt_inds.new_full((num_bboxes,), -1)
    assigned_labels[valid_mask] = gt_labels[matched_gt_inds].long()
    max_overlaps = assigned_gt_inds.new_full((num_bboxes,), -INF, dtype=torch.float32)
    max_overlaps[valid_mask] = matched_ious
    return assigned_gt_inds, max_overlaps, assigned_labels


@dataclass
class LossByFeatConfig:
    num_classes: int = 1
    strides: Sequence = (8, 16, 32)
    center_radius: float = 2.5
    candidate_topk: int = 10
    iou_weight: float = 3.0
    cls_weight: float = 1.0
    ignore_index: Optional[int] = -100
    use_l1: bool = False
    neg_roi_focus: bool = False
    neg_roi_class_id: int = -2
    task_name: str = "task"
    loss_cls_weight: float = 1.0
    loss_obj_weight: float = 1.0
    loss_bbox_weight: float = 5.0
    loss_l1_weight: float = 1.0


def _centers_in_boxes(centers, boxes):
    cx, cy = centers[:, 0:1], centers[:, 1:2]
    return ((cx >= boxes[:, 0]) & (cx <= boxes[:, 2])
            & (cy >= boxes[:, 1]) & (cy <= boxes[:, 3])).any(dim=1)


def _split_neg_rois(ignore: Optional[dict], cfg: LossByFeatConfig):
    if (not cfg.neg_roi_focus or ignore is None
            or len(ignore.get("bboxes", [])) == 0 or "labels" not in ignore):
        return ignore, None
    labels, bboxes = ignore["labels"], ignore["bboxes"]
    is_neg = labels == cfg.neg_roi_class_id
    return ({"bboxes": bboxes[~is_neg], "labels": labels[~is_neg]}, bboxes[is_neg])


def _apply_neg_roi_focus(priors, obj_target, neg_rois, cfg: LossByFeatConfig):
    if not cfg.neg_roi_focus or neg_rois is None or neg_rois.numel() == 0:
        return obj_target
    centers = priors[:, :2] + priors[:, 2:] * 0.5
    in_neg = _centers_in_boxes(centers, neg_rois)
    obj = obj_target.squeeze(-1).clone()
    is_pos = obj == 1
    obj[in_neg & ~is_pos] = 0
    obj[~in_neg & ~is_pos] = cfg.ignore_index
    return obj.unsqueeze(-1)


def _get_l1_target(l1_target, gt_bboxes, priors, eps=1e-8):
    gt_cx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2
    gt_cy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2
    gt_w = gt_bboxes[:, 2] - gt_bboxes[:, 0]
    gt_h = gt_bboxes[:, 3] - gt_bboxes[:, 1]
    l1_target[:, 0] = (gt_cx - priors[:, 0]) / priors[:, 2]
    l1_target[:, 1] = (gt_cy - priors[:, 1]) / priors[:, 3]
    l1_target[:, 2] = torch.log(gt_w / priors[:, 2] + eps)
    l1_target[:, 3] = torch.log(gt_h / priors[:, 3] + eps)
    return l1_target


def get_targets_single(priors, cls_preds, decoded_bboxes, objectness,
                       gt: dict, ignore: Optional[dict], cfg: LossByFeatConfig):
    num_priors = priors.size(0)
    ignore, neg_rois = _split_neg_rois(ignore, cfg)
    num_gts = 0 if gt is None else len(gt.get("bboxes", []))
    num_igns = 0 if ignore is None else len(ignore.get("bboxes", []))

    if num_gts == 0:
        obj_target = cls_preds.new_zeros((num_priors, 1))
        obj_target = _apply_neg_roi_focus(priors, obj_target, neg_rois, cfg)
        return {
            "fg_mask": cls_preds.new_zeros(num_priors).bool(),
            "cls_target": cls_preds.new_zeros((0, cfg.num_classes)),
            "obj_target": obj_target,
            "bbox_target": cls_preds.new_zeros((0, 4)),
            "l1_target": cls_preds.new_zeros((0, 4)),
            "num_pos": 0,
            "assigned_gt_inds": cls_preds.new_zeros(num_priors, dtype=torch.long),
            "max_overlaps": cls_preds.new_full((num_priors,), -INF),
            "pos_inds": cls_preds.new_zeros((0,), dtype=torch.long),
            "pos_gt_inds": cls_preds.new_zeros((0,), dtype=torch.long),
            "pos_ious": cls_preds.new_zeros((0,)),
        }

    offset_priors = torch.cat(
        [priors[:, :2] + priors[:, 2:] * 0.5, priors[:, 2:]], dim=-1)
    scores = cls_preds.sigmoid() * objectness.unsqueeze(1).sigmoid()
    pred_scores = scores.sqrt()

    assigned_gt_inds, max_overlaps, assigned_labels = simota_assign(
        offset_priors, decoded_bboxes, pred_scores, gt["bboxes"], gt["labels"],
        None if num_igns == 0 else ignore["bboxes"],
        cfg.center_radius, cfg.candidate_topk, cfg.iou_weight, cfg.cls_weight)

    pos_inds = torch.nonzero(assigned_gt_inds > 0, as_tuple=False).squeeze(-1).unique()
    num_pos = pos_inds.size(0)
    pos_gt_inds = assigned_gt_inds[pos_inds] - 1
    pos_ious = max_overlaps[pos_inds]
    pos_gt_labels = assigned_labels[pos_inds]

    cls_target = torch.nn.functional.one_hot(
        pos_gt_labels, cfg.num_classes).float() * pos_ious.unsqueeze(-1)
    obj_target = torch.zeros_like(objectness).unsqueeze(-1)
    obj_target[pos_inds] = 1
    if num_igns > 0 and cfg.ignore_index is not None:
        ign_inds = (torch.nonzero(assigned_gt_inds == -100, as_tuple=False)
                    .squeeze(-1).unique())
        obj_target[ign_inds] = cfg.ignore_index
    obj_target = _apply_neg_roi_focus(priors, obj_target, neg_rois, cfg)

    bbox_target = gt["bboxes"][pos_gt_inds]
    l1_target = cls_preds.new_zeros((num_pos, 4))
    if cfg.use_l1:
        l1_target = _get_l1_target(l1_target, bbox_target, priors[pos_inds])

    fg_mask = torch.zeros_like(objectness).to(torch.bool)
    fg_mask[pos_inds] = 1

    return {
        "fg_mask": fg_mask, "cls_target": cls_target, "obj_target": obj_target,
        "bbox_target": bbox_target, "l1_target": l1_target, "num_pos": num_pos,
        "assigned_gt_inds": assigned_gt_inds, "max_overlaps": max_overlaps,
        "pos_inds": pos_inds, "pos_gt_inds": pos_gt_inds, "pos_ious": pos_ious,
    }


def golden_loss_by_feat(cls_scores, bbox_preds, objectnesses, gt_per_image,
                        cfg: LossByFeatConfig, ignore_per_image=None):
    num_imgs = len(gt_per_image)
    if ignore_per_image is None:
        ignore_per_image = [None] * num_imgs

    featmap_sizes = [tuple(c.shape[2:]) for c in cls_scores]
    flatten_priors = torch.cat(grid_priors(
        featmap_sizes, cfg.strides, cls_scores[0].dtype, cls_scores[0].device), dim=0)

    flatten_cls = torch.cat([c.permute(0, 2, 3, 1).reshape(num_imgs, -1, cfg.num_classes)
                             for c in cls_scores], dim=1)
    flatten_bbox = torch.cat([b.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
                              for b in bbox_preds], dim=1)
    flatten_obj = torch.cat([o.permute(0, 2, 3, 1).reshape(num_imgs, -1)
                             for o in objectnesses], dim=1)
    flatten_bboxes = bbox_decode(flatten_priors, flatten_bbox)

    targets = [get_targets_single(
        flatten_priors, flatten_cls[i].detach(), flatten_bboxes[i].detach(),
        flatten_obj[i].detach(), gt_per_image[i], ignore_per_image[i], cfg)
        for i in range(num_imgs)]

    pos_masks = torch.cat([t["fg_mask"] for t in targets], dim=0)
    cls_targets = torch.cat([t["cls_target"] for t in targets], dim=0)
    obj_targets = torch.cat([t["obj_target"] for t in targets], dim=0)
    bbox_targets = torch.cat([t["bbox_target"] for t in targets], dim=0)
    l1_targets = (torch.cat([t["l1_target"] for t in targets], dim=0)
                  if cfg.use_l1 else None)

    num_pos_int = int(sum(t["num_pos"] for t in targets))
    num_total = torch.tensor(float(max(num_pos_int, 1)),
                             device=flatten_cls.device)

    def _bce_logits(logits, target):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.float(), target.float(), reduction="none")
        if cfg.ignore_index is not None:
            loss = torch.where(target == cfg.ignore_index,
                               torch.zeros_like(loss), loss)
        return loss.sum()

    loss_obj = cfg.loss_obj_weight * _bce_logits(
        flatten_obj.view(-1, 1), obj_targets) / num_total

    if num_pos_int > 0:
        loss_cls = cfg.loss_cls_weight * _bce_logits(
            flatten_cls.view(-1, cfg.num_classes)[pos_masks], cls_targets) / num_total
        pred_boxes = flatten_bboxes.view(-1, 4)[pos_masks]
        ious = bbox_overlaps(pred_boxes, bbox_targets, aligned=True).clamp(min=IOU_EPS)
        loss_bbox = cfg.loss_bbox_weight * (1.0 - ious * ious).sum() / num_total
        loss_l1 = (cfg.loss_l1_weight * torch.nn.functional.l1_loss(
            flatten_bbox.view(-1, 4)[pos_masks], l1_targets, reduction="sum") / num_total
            if cfg.use_l1 else None)
    else:
        loss_cls = flatten_cls.sum() * 0
        loss_bbox = flatten_bboxes.sum() * 0
        loss_l1 = flatten_bbox.sum() * 0 if cfg.use_l1 else None

    out = {
        f"{cfg.task_name}_det2d_loss_cls": loss_cls,
        f"{cfg.task_name}_det2d_loss_bbox": loss_bbox,
        f"{cfg.task_name}_det2d_loss_obj": loss_obj,
    }
    if cfg.use_l1:
        out["loss_l1"] = loss_l1
    return out, targets, flatten_priors


def targets_to_op_outputs(targets: List[dict], num_priors: int, pad_value: int = -1):
    b = len(targets)
    dev = targets[0]["fg_mask"].device
    op = {
        "fg_mask": torch.zeros((b, num_priors), dtype=torch.uint8, device=dev),
        "gt_inds": torch.zeros((b, num_priors), dtype=torch.int32, device=dev),
        "max_overlaps": torch.full((b, num_priors), -INF, dtype=torch.float32, device=dev),
        "obj_target": torch.zeros((b, num_priors), dtype=torch.float32, device=dev),
        "pos_inds": torch.full((b, num_priors), pad_value, dtype=torch.int32, device=dev),
        "pos_count": torch.zeros((b,), dtype=torch.int32, device=dev),
        "pos_gt_inds": torch.full((b, num_priors), pad_value, dtype=torch.int32, device=dev),
        "pos_ious": torch.zeros((b, num_priors), dtype=torch.float32, device=dev),
    }
    for i, t in enumerate(targets):
        n = int(t["num_pos"])
        op["fg_mask"][i] = t["fg_mask"].to(torch.uint8)
        op["gt_inds"][i] = t["assigned_gt_inds"].to(torch.int32)
        op["max_overlaps"][i] = t["max_overlaps"].to(torch.float32)
        op["obj_target"][i] = t["obj_target"].reshape(-1).to(torch.float32)
        op["pos_inds"][i, :n] = t["pos_inds"].to(torch.int32)
        op["pos_count"][i] = n
        op["pos_gt_inds"][i, :n] = t["pos_gt_inds"].to(torch.int32)
        op["pos_ious"][i, :n] = t["pos_ious"].to(torch.float32)
    return op


# ===========================================================================
# Part 1b: deterministic case builder
# ===========================================================================

def _rand_boxes(num, extent_w, extent_h, gen):
    cx = torch.rand(num, generator=gen) * extent_w
    cy = torch.rand(num, generator=gen) * extent_h
    w = (torch.rand(num, generator=gen) * 0.25 + 0.02) * extent_w
    h = (torch.rand(num, generator=gen) * 0.25 + 0.02) * extent_h
    return torch.stack([
        (cx - w / 2).clamp(min=0.0), (cy - h / 2).clamp(min=0.0),
        (cx + w / 2).clamp(max=float(extent_w)), (cy + h / 2).clamp(max=float(extent_h))],
        dim=-1)


def make_case(name: str, batch: int = 4, num_classes: int = 1,
              levels=((32, 32, 8), (16, 16, 16), (8, 8, 32)),
              num_gt=(0, 3, 8, 1), num_ign=(0, 0, 0, 0),
              use_l1: bool = False, neg_roi_focus: bool = False, seed: int = 1024):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    cls_scores = [torch.randn(batch, num_classes, h, w, generator=gen) for h, w, _ in levels]
    bbox_preds = [torch.randn(batch, 4, h, w, generator=gen) * 0.5 for h, w, _ in levels]
    objectnesses = [torch.randn(batch, 1, h, w, generator=gen) for h, w, _ in levels]

    extent_w = levels[0][1] * levels[0][2]
    extent_h = levels[0][0] * levels[0][2]
    gt, ignore = [], []
    for i in range(batch):
        g = num_gt[i % len(num_gt)]
        labels = (torch.zeros(g, dtype=torch.int64) if num_classes == 1
                  else torch.randint(0, num_classes, (g,), generator=gen, dtype=torch.int64))
        gt.append({"bboxes": _rand_boxes(g, extent_w, extent_h, gen), "labels": labels})
        ig = num_ign[i % len(num_ign)]
        ignore.append(None if ig == 0 else {
            "bboxes": _rand_boxes(ig, extent_w, extent_h, gen),
            "labels": torch.full((ig,), -1, dtype=torch.int64)})

    cfg = LossByFeatConfig(num_classes=num_classes,
                           strides=tuple(s for (_h, _w, s) in levels),
                           use_l1=use_l1, neg_roi_focus=neg_roi_focus,
                           task_name=name)
    return {"name": name, "cfg": cfg, "cls_scores": cls_scores,
            "bbox_preds": bbox_preds, "objectnesses": objectnesses,
            "gt": gt, "ignore": ignore,
            "num_priors": sum(h * w for h, w, _s in levels)}


# ===========================================================================
# Part 2: operator-level CPU helpers (device-agnostic)
# ===========================================================================

def _pair_geom(s):
    return (float(s), float(s)) if isinstance(s, int) else (float(s[0]), float(s[1]))


def _prior_grid(featmap_sizes, strides, device):
    """Un-offset grid origins, level-major, row-major -- MlvlPointGenerator(offset=0)."""
    px_l, py_l, sw_l, sh_l = [], [], [], []
    for (h, w), s in zip(featmap_sizes, strides):
        sw, sh = _pair_geom(s)
        yy = torch.arange(h, dtype=torch.float32).view(-1, 1)
        xx = torch.arange(w, dtype=torch.float32).view(1, -1)
        px_l.append((xx * sw).expand(h, w).reshape(-1))
        py_l.append((yy * sh).expand(h, w).reshape(-1))
        sw_l.append(torch.full((h * w,), sw, dtype=torch.float32))
        sh_l.append(torch.full((h * w,), sh, dtype=torch.float32))
    cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
    return cat(px_l), cat(py_l), cat(sw_l), cat(sh_l)


def _pack_consts_all(instances, cap, device):
    """[B, cap, 512] constant blocks + [B, cap] valid, same layout the wrapper builds."""
    b = len(instances)
    packed = torch.zeros((b, cap, 512), dtype=torch.float32, device=device)
    valid = torch.zeros((b, cap), dtype=torch.float32, device=device)
    for i, inst in enumerate(instances):
        if inst is None:
            continue
        bb = inst["bboxes"].float().to(device)
        n = int(bb.shape[0])
        if n == 0:
            continue
        gcx = (bb[:, 0] + bb[:, 2]) * 0.5
        gcy = (bb[:, 1] + bb[:, 3]) * 0.5
        gidx = torch.arange(n, dtype=torch.float32, device=device)
        vals = [bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3], gcx, gcy,
                torch.ones(n, dtype=torch.float32, device=device), gidx]
        packed[i, :n] = torch.cat([v.unsqueeze(1).expand(n, 64) for v in vals], dim=1)
        valid[i, :n] = 1.0
    return packed, valid


def _flatten_flat(cls_scores, bbox_preds, objectnesses, num_classes):
    b = cls_scores[0].shape[0]
    cls_flat = torch.cat([c.permute(0, 2, 3, 1).reshape(b, -1, num_classes)
                          for c in cls_scores], dim=1)
    bbox_flat = torch.cat([t.permute(0, 2, 3, 1).reshape(b, -1, 4)
                           for t in bbox_preds], dim=1)
    obj_flat = torch.cat([o.permute(0, 2, 3, 1).reshape(b, -1)
                          for o in objectnesses], dim=1)
    return cls_flat, bbox_flat, obj_flat


def _in_box_center(centers, gt_box, radius):
    """[Np] in_gt / in_centre predicates for one gt box (strict, like the assigner)."""
    rx, ry = centers[:, 0], centers[:, 1]
    rsx, rsy = centers[:, 2], centers[:, 3]
    in_gt = ((rx - gt_box[0]) > 0) & ((gt_box[2] - rx) > 0) & \
            ((ry - gt_box[1]) > 0) & ((gt_box[3] - ry) > 0)
    gcx = (gt_box[0] + gt_box[2]) * 0.5
    gcy = (gt_box[1] + gt_box[3]) * 0.5
    in_ct = ((rx - (gcx - radius * rsx)) > 0) & (((gcx + radius * rsx) - rx) > 0) & \
            ((ry - (gcy - radius * rsy)) > 0) & (((gcy + radius * rsy) - ry) > 0)
    return in_gt, in_ct


def expected_raw_outputs(case, priors):
    """Independent re-derivation of the operator's 6 outputs (CPU, fp32 torch).

    Deliberately written from the spec instead of from the kernel: cost =
    cls_cost + iou_weight*(-ln(iou+eps)) + inf_cost*(1-both) + inf_pad*(1-valid),
    with the reference's compaction/tie rules.
    """
    cfg = case["cfg"]
    b = len(case["gt"])
    np_ = int(priors.shape[0])
    centers = torch.cat([priors[:, :2] + priors[:, 2:] * 0.5, priors[:, 2:]], dim=-1)
    cls_flat, bbox_flat, obj_flat = _flatten_flat(
        case["cls_scores"], case["bbox_preds"], case["objectnesses"], cfg.num_classes)
    decoded = torch.stack([bbox_decode(priors, bbox_flat[i]) for i in range(b)])

    score = (cls_flat.sigmoid() * obj_flat.unsqueeze(-1).sigmoid()).sqrt()
    cls_cost = -torch.log(score).clamp(min=-LOG_CLAMP)            # [B,Np,1]

    gmax = max([1] + [int(g["bboxes"].shape[0]) for g in case["gt"]])
    imax = max([1] + [int(g["bboxes"].shape[0]) for g in case["ignore"] if g is not None])
    cost = torch.zeros((b, gmax, np_), dtype=torch.float32)
    iou_m = torch.zeros((b, gmax, np_), dtype=torch.float32)
    ign_m = torch.zeros((b, np_), dtype=torch.float32)
    valid_m = torch.zeros((b, np_), dtype=torch.float32)

    for i in range(b):
        ign_boxes = (case["ignore"][i]["bboxes"].float() if case["ignore"][i] is not None
                     else torch.zeros((0, 4)))
        acc = torch.zeros(np_)
        for k in range(min(imax, int(ign_boxes.shape[0]))):
            in_gt, in_ct = _in_box_center(centers, ign_boxes[k], cfg.center_radius)
            acc = torch.maximum(acc, (in_gt | in_ct).float())
        ign_m[i] = acc

        gt_boxes = case["gt"][i]["bboxes"].float()
        gv = int(gt_boxes.shape[0])
        vacc = torch.zeros(np_)
        for g in range(gmax):
            padded = g >= gv
            box = torch.zeros(4) if padded else gt_boxes[g]
            gvalid = 0.0 if padded else 1.0
            in_gt, in_ct = _in_box_center(centers, box, cfg.center_radius)
            both = (in_gt & in_ct).float()
            valid = (in_gt | in_ct).float()
            iou = bbox_overlaps(decoded[i], box.reshape(1, 4))[:, 0]
            cost[i, g] = (cls_cost[i, :, 0] * cfg.cls_weight
                          + (-torch.log(iou + EPS)) * cfg.iou_weight
                          + INF * (1.0 - both * gvalid)
                          + INF_PAD * (1.0 - gvalid))
            iou_m[i, g] = iou
            vacc = torch.maximum(vacc, valid * gvalid)
        valid_m[i] = vacc

    arg_g = cost.argmin(dim=1).to(torch.float32)                  # first index wins
    arg_i = iou_m.gather(1, arg_g.to(torch.int64).unsqueeze(1)).squeeze(1)
    return cost, iou_m, ign_m, valid_m, arg_g, arg_i


# ===========================================================================
# Part 3: NPU helpers
# ===========================================================================

def _to_npu(case):
    def mv(x):
        return x.npu() if isinstance(x, torch.Tensor) else x

    def mv_inst(inst):
        return None if inst is None else {k: mv(v) for k, v in inst.items()}

    out = dict(case)
    out["cls_scores"] = [mv(t) for t in case["cls_scores"]]
    out["bbox_preds"] = [mv(t) for t in case["bbox_preds"]]
    out["objectnesses"] = [mv(t) for t in case["objectnesses"]]
    out["gt"] = [mv_inst(g) for g in case["gt"]]
    out["ignore"] = [mv_inst(g) for g in case["ignore"]]
    return out


# ===========================================================================
# Part 4: tests
# ===========================================================================

class TestLossByFeatV1(TestCase):

    # ---- helpers ----------------------------------------------------------
    def _case_custom(self, name, levels, boxes_per_image, num_ign=(), seed=2000,
                     use_l1=False):
        """Build a case from explicit GT boxes (labels forced to 0, C=1)."""
        batch = len(boxes_per_image)
        num_gt = tuple(len(b) for b in boxes_per_image)
        ign = tuple(num_ign) if len(num_ign) == batch else (0,) * batch
        case = make_case(name, batch=batch, num_classes=1, levels=levels,
                         num_gt=num_gt, num_ign=ign, use_l1=use_l1, seed=seed)
        for i, boxes in enumerate(boxes_per_image):
            box_t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            case["gt"][i] = {"bboxes": box_t,
                             "labels": torch.zeros(box_t.shape[0], dtype=torch.int64)}
        return case

    def _op_cfg(self, cfg, **over):
        kw = dict(
            num_classes=cfg.num_classes, strides=cfg.strides,
            center_radius=cfg.center_radius, candidate_topk=cfg.candidate_topk,
            iou_weight=cfg.iou_weight, cls_weight=cfg.cls_weight,
            inf_cost=INF, iou_eps=EPS, ignore_index=cfg.ignore_index,
            neg_roi_focus=cfg.neg_roi_focus, neg_roi_class_id=cfg.neg_roi_class_id,
            use_l1=cfg.use_l1)
        kw.update(over)
        return LossByFeatOpConfig(**kw)

    def _raw_args(self, npu_case, op_cfg):
        """The 12 float32 tensors of the vector-only operator."""
        cls_flat, bbox_flat, obj_flat = _flatten_flat(
            npu_case["cls_scores"], npu_case["bbox_preds"],
            npu_case["objectnesses"], op_cfg.num_classes)
        sizes = [tuple(int(v) for v in c.shape[2:]) for c in npu_case["cls_scores"]]
        px, py, sw, sh = _prior_grid(sizes, op_cfg.strides, "npu")
        gmax = max([1] + [int(g["bboxes"].shape[0]) for g in npu_case["gt"]])
        imax = max([1] + [int(g["bboxes"].shape[0])
                          for g in npu_case["ignore"] if g is not None])
        gt_const, _ = _pack_consts_all(npu_case["gt"], gmax, "npu")
        ign_const, _ = _pack_consts_all(npu_case["ignore"], imax, "npu")
        return (cls_flat.detach().squeeze(-1).contiguous(),
                obj_flat.detach().contiguous(),
                *[bbox_flat.detach()[..., k].contiguous() for k in range(4)],
                px, py, sw, sh, gt_const, ign_const)

    # ---- main check -------------------------------------------------------
    def _check_case(self, case):
        cfg = case["cfg"]
        op_cfg = self._op_cfg(cfg)
        losses_ref, targets_ref, priors = golden_loss_by_feat(
            case["cls_scores"], case["bbox_preds"], case["objectnesses"],
            case["gt"], cfg, case["ignore"])
        npu_case = _to_npu(case)
        b = len(targets_ref)

        self.assertTrue(is_supported(npu_case["cls_scores"], op_cfg,
                                     npu_case["gt"], npu_case["ignore"]),
                        f"{case['name']} should be supported")

        # ---- (1) wrapper output: the 7-tuple the head consumes
        pos_masks, cls_targets, obj_targets, bbox_targets, sub, l1s, num_fg = \
            build_targets_for_loss(npu_case["cls_scores"], npu_case["bbox_preds"],
                                   npu_case["objectnesses"], npu_case["gt"],
                                   op_cfg, npu_case["ignore"])
        self.assertEqual(sub, [None] * b, f"{case['name']} sub_class_targets")

        for i, ref in enumerate(targets_ref):
            self.assertEqual(int(num_fg[i]), int(ref["num_pos"]),
                             f"{case['name']} img{i} num_pos")
            self.assertTrue(torch.equal(pos_masks[i].cpu(), ref["fg_mask"]),
                            f"{case['name']} img{i} fg_mask")
            self.assertTrue(torch.allclose(obj_targets[i].cpu().reshape(-1),
                                           ref["obj_target"].reshape(-1), **TOL),
                            f"{case['name']} img{i} obj_target")
            if ref["num_pos"] > 0:
                self.assertTrue(torch.allclose(cls_targets[i].cpu(), ref["cls_target"], **TOL),
                                f"{case['name']} img{i} cls_target")
                self.assertTrue(torch.allclose(bbox_targets[i].cpu().float(),
                                               ref["bbox_target"].float(), **TOL),
                                f"{case['name']} img{i} bbox_target")
                if cfg.use_l1:
                    self.assertTrue(torch.allclose(l1s[i].cpu(), ref["l1_target"], **TOL),
                                    f"{case['name']} img{i} l1_target")
            else:
                self.assertEqual(tuple(cls_targets[i].shape), (0, cfg.num_classes))
                self.assertEqual(tuple(bbox_targets[i].shape), (0, 4))

        # ---- (2) raw operator: the 6 dense outputs vs an independent re-derivation
        raw = loss_by_feat(*self._raw_args(npu_case, op_cfg))
        self.assertEqual(len(raw), 6, f"{case['name']} raw output count")
        cost, iou, ign_mask, valid_mask, arg_gt, arg_iou = [t.cpu() for t in raw]
        e_cost, e_iou, e_ign, e_valid, e_ag, e_ai = expected_raw_outputs(case, priors)
        self.assertEqual(tuple(cost.shape), tuple(e_cost.shape), f"{case['name']} cost shape")
        self.assertTrue(torch.allclose(valid_mask, e_valid, **TOL),
                        f"{case['name']} raw valid_mask")
        self.assertTrue(torch.allclose(ign_mask, e_ign, **TOL),
                        f"{case['name']} raw ign_mask")
        self.assertTrue(torch.allclose(iou, e_iou, **TOL), f"{case['name']} raw iou")
        self.assertTrue(torch.allclose(cost, e_cost, rtol=2e-6, atol=1e-5),
                        f"{case['name']} raw cost")
        self.assertTrue(torch.equal(arg_gt, e_ag), f"{case['name']} raw argmin_gt")
        self.assertTrue(torch.allclose(arg_iou, e_ai, **TOL), f"{case['name']} raw argmin_iou")

        print(f"[PASS] {case['name']}: num_fg={[int(v) for v in num_fg]} "
              f"loss_cls={float(losses_ref[cfg.task_name + '_det2d_loss_cls']):.6f}")

    # ---- basic coverage ---------------------------------------------------
    def test_g_mix(self):
        self._check_case(make_case("c1_3lvl_gmix", batch=4, num_classes=1,
                                   num_gt=(0, 3, 8, 1), seed=1025))

    def test_ignore(self):
        self._check_case(make_case("c1_3lvl_ignore", batch=4, num_classes=1,
                                   num_gt=(2, 3, 8, 1), num_ign=(4, 0, 6, 2), seed=1026))

    def test_single_level(self):
        self._check_case(make_case("c1_1lvl", batch=2, num_classes=1,
                                   levels=((32, 32, 8),), num_gt=(3, 5), seed=1027))

    def test_four_levels(self):
        self._check_case(make_case("c1_4lvl", batch=2, num_classes=1,
                                   levels=((32, 32, 8), (16, 16, 16), (8, 8, 32), (4, 4, 64)),
                                   num_gt=(4, 7), seed=1028))

    def test_no_gt(self):
        self._check_case(make_case("c1_3lvl_g0", batch=4, num_classes=1,
                                   num_gt=(0, 0, 0, 0), seed=1024))

    def test_use_l1(self):
        self._check_case(make_case("c1_l1", batch=2, num_classes=1,
                                   num_gt=(3, 6), use_l1=True, seed=1029))

    def test_neg_roi_focus(self):
        # Real -2 labels: they must be split out of the ignore region, drive the
        # focused obj_target rule, and never reach the assigner.
        case = make_case("c1_negroi", batch=2, num_classes=1,
                         num_gt=(2, 1), num_ign=(4, 3), neg_roi_focus=True, seed=1031)
        case["ignore"][0]["labels"][:2] = -2
        case["ignore"][1]["labels"][:1] = -2
        self._check_case(case)

    # ---- operator-level regressions ---------------------------------------
    def test_valid_density_edges(self):
        # a corner box keeps only a few priors valid
        self._check_case(self._case_custom(
            "v1_sparse_nv", ((8, 8, 8),), [[[0.0, 0.0, 8.0, 8.0]]], seed=2101))
        # a box covering the whole map makes (nearly) every prior valid
        self._check_case(self._case_custom(
            "v2_dense_nv", ((8, 8, 8),), [[[-8.0, -8.0, 72.0, 72.0]]], seed=2102))

    def test_multi_chunk(self):
        # Np = 5440 spans several UB chunks and both chunk tails
        self._check_case(self._case_custom(
            "v3_np5440", ((64, 64, 8), (32, 32, 16), (16, 16, 32), (8, 8, 64)),
            [[[16.0, 16.0, 96.0, 96.0], [40.0, 40.0, 120.0, 90.0]]], seed=2103))

    def test_multi_match_rows(self):
        # two identical GTs put a prior in several top-k lists -> conflict path
        box = [8.0, 8.0, 120.0, 120.0]
        self._check_case(self._case_custom(
            "v4_multi_match", ((16, 16, 8),), [[box, box]], seed=2104))

    def test_gmax_boundary(self):
        op_cfg = LossByFeatOpConfig(num_classes=1, strides=(8,))
        ok = make_case("v5_g256", batch=1, levels=((8, 8, 8),), num_gt=(256,), seed=2105)
        self.assertTrue(is_supported([t.npu() for t in ok["cls_scores"]], op_cfg,
                                     [{"bboxes": ok["gt"][0]["bboxes"].npu(),
                                       "labels": ok["gt"][0]["labels"].npu()}]))
        big = make_case("v5_g257", batch=1, levels=((8, 8, 8),), num_gt=(257,), seed=2106)
        self.assertFalse(is_supported([t.npu() for t in big["cls_scores"]], op_cfg,
                                      [{"bboxes": big["gt"][0]["bboxes"].npu(),
                                        "labels": big["gt"][0]["labels"].npu()}]))

    # ---- analytic device probes (hand-computed constants) ----------------
    def test_analytic_probes(self):
        """Device probes with hand-computable answers (no golden involved).

        Grid: one level 2x4, stride 8 -> Np = 8 (the operator requires Np % 8 == 0).
        With dx = dy = 0.5 the decoded centre lands on the tile centre, so every
        decoded box is exactly [px, py, px+8, py+8]. Taking gt = [0,0,8,8] then
        gives IoU = [1, 0, 0, 0, 0, 0, 0, 0] and only that gt's tile pays no 1e5
        plateau.
        """
        dev = "npu"
        levels = [(2, 4)]
        px, py, sw, sh = _prior_grid(levels, (8,), dev)
        npr = int(px.numel())
        b = 1
        ln2 = 0.6931471805599453
        z = torch.zeros((b, npr), device=dev)
        half = torch.full((b, npr), 0.5, device=dev)
        cls = torch.zeros((b, npr), device=dev)      # sigmoid(0) = 0.5
        obj = torch.zeros((b, npr), device=dev)      # -> cls_cost = ln2

        def run(gt_box):
            gt = torch.tensor([[gt_box]], device=dev)
            gc, _ = _pack_consts_all([{"bboxes": gt[0].cpu(), "labels": torch.zeros(1)}], 1, dev)
            ic, _ = _pack_consts_all([None], 1, dev)
            return [t.cpu() for t in
                    loss_by_feat(cls, obj, half, half, z, z, px, py, sw, sh, gc, ic)]

        cost, iou, ign_m, valid_m, arg_gt, arg_iou = run([0.0, 0.0, 8.0, 8.0])

        exp_iou = [1.0] + [0.0] * (npr - 1)
        d = max(abs(float(a) - e) for a, e in zip(iou[0, 0].tolist(), exp_iou))
        self.assertLessEqual(d, 1e-5, f"analytic iou (max|d|={d:.3e})")

        # cost = ln2 + 3*(-ln(iou+1e-7)); tile 0 has both == 1, the rest sit on
        # the 1e5 plateau because only in_centre holds for them.
        exp_cost = [ln2 + 3.0 * (-math.log(v + EPS)) + (0.0 if k == 0 else INF)
                    for k, v in enumerate(exp_iou)]
        d = max(abs(float(a) - e) for a, e in zip(cost[0, 0].tolist(), exp_cost))
        self.assertLessEqual(d, 1e-2, f"analytic cost (max|d|={d:.3e}): {cost[0, 0].tolist()}")

        # The union is hand-derivable too: tile centres sit at x = 4/12/20/28 and
        # y = 4/12; the gt centre is (4,4) and the radius is 2.5*8 = 20, so the
        # right-most column (|28-4| = 24 > 20) falls outside -> indices 3 and 7.
        exp_valid = [1, 1, 1, 0, 1, 1, 1, 0]
        self.assertTrue(bool(((ign_m == 0) | (ign_m == 1)).all()), "analytic ign_mask range")
        self.assertEqual([int(v) for v in valid_m[0].tolist()], exp_valid, "analytic valid_mask")

        # With a single gt there is nothing to tie-break: argmin_gt must be 0 and
        # argmin_iou must be that tile's IoU.
        self.assertTrue(torch.equal(arg_gt, torch.zeros_like(arg_gt)), "analytic argmin_gt")
        self.assertTrue(torch.allclose(arg_iou, iou[0, 0].unsqueeze(0), atol=1e-6),
                        "analytic argmin_iou")

        # far-away gt -> nothing is both in_gt and in_centre -> full 1e5 plateau
        cost2, _, _, valid2, _, _ = run([1000.0, 1000.0, 1008.0, 1008.0])
        exp2 = ln2 + 3.0 * (-math.log(EPS)) + INF
        self.assertLessEqual(abs(float(cost2[0, 0, 0]) - exp2), 1e-2, "analytic plateau cost")
        self.assertEqual(float(valid2[0, 0]), 0.0, "analytic plateau valid")

    # ---- sub-class targets -----------------------------------------------
    def test_sub_class_targets(self):
        """v1 sub-class targets vs a direct transcription of the head's block.

        The golden has no sub-class support, so the reference is the head's own
        code replayed on the positives the wrapper produced. Covers attrs_aware
        on/off, a negative sub label and a no-GT image (which must yield one
        empty [0, nc] tensor per channel, not None).
        """
        nc = [3, 5]

        def head_sub_block(subs, pos_gt, pos_ious, ncs, attrs_aware):
            pos_sub_classes = [sc[pos_gt] for sc in subs.T]
            out = []
            for sub_class, n in zip(pos_sub_classes, ncs):
                sub_class = sub_class.clone()
                sub_ignore_idx = sub_class < 0
                sub_class[sub_ignore_idx] = 0
                sub_class = F.one_hot(sub_class, n)
                sub_class[sub_ignore_idx] *= 0
                if attrs_aware:
                    sub_class = sub_class * pos_ious.unsqueeze(-1)
                sub_class[sub_ignore_idx] += -1
                out.append(sub_class)
            return out

        def run(seed, num_gt, attrs_aware,
                levels=((32, 32, 8), (16, 16, 16), (8, 8, 32))):
            case = make_case(seed=seed, name="sub", batch=len(num_gt), num_classes=1,
                             levels=levels, num_gt=num_gt)
            g = torch.Generator().manual_seed(seed + 3)
            for inst in case["gt"]:
                n = int(inst["bboxes"].shape[0])
                inst["sub_classes"] = torch.stack(
                    [torch.randint(0, ch, (n,), generator=g, dtype=torch.int64)
                     for ch in nc], dim=1)

            npu = _to_npu(case)
            op_cfg = self._op_cfg(case["cfg"], sub_class_nc=tuple(nc),
                                  attrs_aware=attrs_aware)
            pm, _ct, _ot, bt, sub, _l1, _cnt = build_targets_for_loss(
                npu["cls_scores"], npu["bbox_preds"], npu["objectnesses"],
                npu["gt"], op_cfg, npu["ignore"])

            for i in range(len(num_gt)):
                n = int(pm[i].sum())
                if n == 0:
                    expect = [torch.zeros((0, ch)) for ch in nc]
                else:
                    boxes = case["gt"][i]["bboxes"]
                    pos_rows = bt[i].cpu()
                    pos_gt = torch.tensor(
                        [int((boxes == r).all(-1).nonzero()[0]) for r in pos_rows],
                        dtype=torch.int64)
                    pos_ious = _ct[i].cpu()[:, 0] if _ct[i].numel() else torch.zeros((0,))
                    # force a negative sub label on the first positive's GT
                    case["gt"][i]["sub_classes"][pos_gt[0], 0] = -1
                    subs = case["gt"][i]["sub_classes"]
                    expect = head_sub_block(subs, pos_gt, pos_ious, nc, attrs_aware)
                    npu2 = _to_npu(case)
                    op_cfg2 = self._op_cfg(case["cfg"], sub_class_nc=tuple(nc),
                                           attrs_aware=attrs_aware)
                    _, _c2, _o2, _b2, sub, _l2, _c3 = build_targets_for_loss(
                        npu2["cls_scores"], npu2["bbox_preds"], npu2["objectnesses"],
                        npu2["gt"], op_cfg2, npu2["ignore"])
                for ch, (got, exp) in enumerate(zip(sub[i], expect)):
                    got = got.cpu().float()
                    self.assertEqual(tuple(got.shape), tuple(exp.shape),
                                     f"sub img{i} ch{ch} shape")
                    self.assertTrue(torch.allclose(got, exp.float(), atol=1e-6),
                                    f"sub img{i} ch{ch} values")

        for seed, gt, aw in [(11, (0, 3, 8, 1), True), (12, (0, 3, 8, 1), False),
                             (13, (0, 0, 0, 0), True), (14, (1, 0), True),
                             (15, (5, 7), False)]:
            run(seed, gt, aw)

    # ---- guards -----------------------------------------------------------
    def test_unsupported_c4_falls_back(self):
        case = make_case("c4_3lvl", batch=2, num_classes=4, num_gt=(2, 2), seed=1030)
        op_cfg = LossByFeatOpConfig(num_classes=4, strides=(8, 16, 32))
        npu_case = _to_npu(case)
        self.assertFalse(is_supported(npu_case["cls_scores"], op_cfg,
                                      npu_case["gt"], npu_case["ignore"]))

    def test_knob_guard(self):
        # center_radius is baked into the kernel; a different value must be
        # refused (is_supported False + hard error), never silently mis-computed.
        case = make_case("v8_knob", batch=1, levels=((16, 16, 8),), num_gt=(2,), seed=2108)
        npu_case = _to_npu(case)
        bad = LossByFeatOpConfig(num_classes=1, strides=(8,), center_radius=3.0)
        self.assertFalse(is_supported(npu_case["cls_scores"], bad,
                                      npu_case["gt"], npu_case["ignore"]))
        with self.assertRaises(ValueError):
            build_targets_for_loss(npu_case["cls_scores"], npu_case["bbox_preds"],
                                   npu_case["objectnesses"], npu_case["gt"],
                                   bad, npu_case["ignore"])

    def test_label_guard_c1(self):
        # C=1 requires every GT label to be 0
        case = self._case_custom("v7_label", ((8, 8, 8),),
                                 [[[0.0, 0.0, 16.0, 16.0]]], seed=2109)
        case["gt"][0]["labels"] = torch.ones(1, dtype=torch.int64)
        npu_case = _to_npu(case)
        op_cfg = LossByFeatOpConfig(num_classes=1, strides=(8,))
        with self.assertRaises(ValueError):
            build_targets_for_loss(npu_case["cls_scores"], npu_case["bbox_preds"],
                                   npu_case["objectnesses"], npu_case["gt"],
                                   op_cfg, npu_case["ignore"])

    # ---- randomized neg-ROI sweep ----------------------------------------
    def test_random_neg_roi_sweep(self):
        """Randomized wrapper-vs-golden sweep, incl. real -2 neg-ROI labels.

        The fixed cases above rarely emit -2 labels, so the neg-ROI split/focus
        path needs randomization. Seeds are fixed for reproducibility.
        """
        level_sets = [
            ((32, 32, 8),),
            ((32, 32, 8), (16, 16, 16)),
            ((32, 32, 8), (16, 16, 16), (8, 8, 32)),
            ((32, 32, 8), (16, 16, 16), (8, 8, 32), (4, 4, 64)),
        ]
        gt_pool = [(0,), (0, 0), (1,), (3, 5), (0, 3, 8, 1), (2, 3, 8), (7, 7), (0, 1, 0, 2)]
        ign_pool = [(0,), (0, 0), (2,), (4, 0, 6, 2), (3, 2), (5, 5, 5)]

        def inject_neg_rois(case, rng, frac):
            for inst in case["ignore"]:
                if inst is None:
                    continue
                lab = inst["labels"]
                n = int(lab.shape[0])
                if n == 0:
                    continue
                k = max(1, int(round(n * frac)))
                idx = torch.tensor(rng.sample(range(n), min(k, n)), dtype=torch.int64)
                lab = lab.clone()
                lab[idx] = -2
                inst["labels"] = lab
            return case

        total = 30
        for idx in range(total):
            rng = random.Random(9000 + idx)
            levels = rng.choice(level_sets)
            batch = rng.randint(1, 3)
            use_l1 = rng.random() < 0.4
            focus = rng.random() < 0.6
            spec = dict(name=f"rand{idx}", batch=batch, num_classes=1, levels=levels,
                        num_gt=rng.choice(gt_pool), num_ign=rng.choice(ign_pool),
                        use_l1=use_l1, neg_roi_focus=focus)
            case = make_case(seed=7000 + idx, **spec)
            if focus:
                inject_neg_rois(case, rng, rng.choice([0.25, 0.5, 1.0]))

            np_ = sum(h * w for (h, w, _s) in levels)
            self.assertEqual(np_ % 8, 0, f"rand{idx} Np={np_} not a multiple of 8")

            npu = _to_npu(case)
            op_cfg = self._op_cfg(case["cfg"])
            pm, cls_t, obj_t, bbox_t, _sub, l1_t, counts = build_targets_for_loss(
                npu["cls_scores"], npu["bbox_preds"], npu["objectnesses"],
                npu["gt"], op_cfg, npu["ignore"])
            _losses, targets, priors = golden_loss_by_feat(
                case["cls_scores"], case["bbox_preds"], case["objectnesses"],
                case["gt"], case["cfg"], case["ignore"])
            ref = targets_to_op_outputs(targets, priors.shape[0])

            fg = torch.stack(pm).cpu()
            self.assertTrue(torch.equal(fg, ref["fg_mask"]),
                            f"rand{idx} fg ({int(fg.sum())} vs {int(ref['fg_mask'].sum())})")
            self.assertTrue(torch.equal(torch.stack(obj_t).cpu().squeeze(-1), ref["obj_target"]),
                            f"rand{idx} obj_target")
            self.assertEqual(counts, ref["pos_count"].tolist(), f"rand{idx} counts")
            ref_cls = torch.cat([t["cls_target"] for t in targets], 0)
            got_cls = torch.cat([t.cpu() for t in cls_t], 0) if cls_t else torch.zeros((0, 1))
            self.assertEqual(tuple(got_cls.shape), tuple(ref_cls.shape), f"rand{idx} cls shape")
            self.assertTrue(torch.allclose(got_cls, ref_cls, **TOL), f"rand{idx} cls_target")
            ref_box = torch.cat([t["bbox_target"] for t in targets], 0)
            got_box = torch.cat([t.cpu() for t in bbox_t], 0) if bbox_t else torch.zeros((0, 4))
            self.assertEqual(tuple(got_box.shape), tuple(ref_box.shape), f"rand{idx} bbox shape")
            self.assertTrue(torch.allclose(got_box, ref_box, **TOL), f"rand{idx} bbox_target")
            if case["cfg"].use_l1:
                ref_l1 = torch.cat([t["l1_target"] for t in targets], 0)
                got_l1 = torch.cat([t.cpu() for t in l1_t], 0) if l1_t else torch.zeros((0, 4))
                self.assertEqual(tuple(got_l1.shape), tuple(ref_l1.shape),
                                 f"rand{idx} l1 shape")
                self.assertTrue(torch.allclose(got_l1, ref_l1, **TOL), f"rand{idx} l1_target")
        print(f"[PASS] random neg-ROI sweep: {total}/{total} identical")

    # ---- determinism ------------------------------------------------------
    def test_repeat_is_deterministic(self):
        case = make_case("v6_repeat", batch=2,
                         levels=((16, 16, 8), (8, 8, 16)), num_gt=(3, 5), seed=2107)
        npu_case = _to_npu(case)
        op_cfg = LossByFeatOpConfig(num_classes=1, strides=(8, 16))
        outs = [loss_by_feat(*self._raw_args(npu_case, op_cfg)) for _ in range(3)]
        for k in range(1, len(outs)):
            for idx, (a, b) in enumerate(zip(outs[0], outs[k])):
                self.assertTrue(torch.equal(a.cpu(), b.cpu()),
                                f"v6 repeat call{k} output{idx}")


if __name__ == "__main__":
    run_tests()
