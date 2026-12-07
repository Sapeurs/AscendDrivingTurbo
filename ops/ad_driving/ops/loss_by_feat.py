# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
"""loss_by_feat v1 wrapper: vector-only kernel + framework-side selection.

Split of work (by design, see kernels/loss_by_feat/README.md):

  kernel : SimOTA geometry + cost matrix + ignore mask + dense all-GT argmin
           (100% SIMD: no GetValue/SetValue/Duplicate/PipeBarrier)
  here   : top-k (k=10) per GT, dynamic-k, threshold/tie handling, conflict
           finalisation, and the 7-tuple target rebuild for the loss math.

Contract (v1):
  - num_classes == 1, 1..4 levels, fp32 predictions on NPU
  - Np must be a multiple of 8 (32B row alignment of the cost/iou matrices)
  - gt/ignore instances are padded by this wrapper to Gmax/Imax with valid=0
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import ad_driving._C

MAX_LEVELS = 4
MAX_GT = 256
MAX_IGN = 256
TOPK = 10
CONSTS_PER_ROW = 512         # 8 constants x 64 lanes (Brcb fills one 32B block per
                             # source element, so each constant needs 64 copies)

# Constant knobs baked into the kernel's instruction stream. Changing any of
# them on the Python side silently changes the semantics, so they are gated.
KERNEL_CENTER_RADIUS = 2.5
KERNEL_IOU_EPS = 1e-7
KERNEL_INF_COST = 1e5
KERNEL_CLS_WEIGHT = 1.0
KERNEL_IOU_WEIGHT = 3.0

# Must match npu_loss_by_feat_contract() in the compiled extension.
#   3 = const rows are [B, K, 512]; a mismatch here used to surface as a device
#   "VEC access UB out of bounds" crash, so the check is now hard.
CONTRACT_VERSION = 3

_PRIOR_CACHE = {}


@dataclass
class LossByFeatOpConfig:
    num_classes: int = 1
    strides: Sequence = (8, 16, 32)
    center_radius: float = 2.5
    candidate_topk: int = 10
    iou_weight: float = 3.0
    cls_weight: float = 1.0
    inf_cost: float = 1e5
    iou_eps: float = 1e-7
    ignore_index: int = -100
    neg_roi_focus: bool = False
    neg_roi_class_id: int = -2
    use_l1: bool = False
    sub_class_nc: Sequence[int] = ()
    attrs_aware: bool = True


def _boxes(inst) -> torch.Tensor:
    if inst is None:
        return torch.zeros((0, 4))
    if isinstance(inst, dict):
        return inst["bboxes"]
    return inst.bboxes


def _labels(inst) -> torch.Tensor:
    # 兼容只带 bboxes、没有 labels 的 ignore 实例（neg_roi 场景常见）：返回空 labels，
    # 使 _split_neg_rois 走 "labels.numel() != #bboxes -> 视为普通 ignore、不做 neg_roi"。
    if inst is None:
        return torch.zeros((0,), dtype=torch.long)
    if isinstance(inst, dict):
        return inst.get("labels", torch.zeros((0,), dtype=torch.long))
    return getattr(inst, "labels", torch.zeros((0,), dtype=torch.long))


def _stride_pair(s) -> Tuple[float, float]:
    return (float(s), float(s)) if isinstance(s, int) else (float(s[0]), float(s[1]))


def _split_neg_rois(ignore, cfg: LossByFeatOpConfig):
    """Separate -2 (forced-negative ROI) boxes from true ignore boxes.

    Mirrors the head's ``_split_neg_rois``: only the -2 boxes take part in the
    focused objectness rule, everything else still feeds the assigner as an
    ignore region.
    """
    if (not bool(getattr(cfg, "neg_roi_focus", False)) or ignore is None
            or int(_boxes(ignore).shape[0]) == 0):
        return ignore, None
    labels = _labels(ignore)
    bboxes = _boxes(ignore)
    if labels.numel() != int(bboxes.shape[0]):
        return ignore, None
    is_neg = labels == int(getattr(cfg, "neg_roi_class_id", -2))
    if not bool(is_neg.any()):
        return ignore, None
    return {"bboxes": bboxes[~is_neg], "labels": labels[~is_neg]}, bboxes[is_neg]


def _apply_neg_roi_focus(px, py, sw, sh, obj_t, neg_rois, cfg: LossByFeatOpConfig):
    """Focused forced-negative supervision.

    Cells whose centre falls inside a neg ROI become active negatives (0); every
    other non-positive cell is pushed to ``ignore_index`` so the objectness
    gradient concentrates on the ROI list. Positives are never touched.
    """
    if neg_rois is None:
        return obj_t
    zero = torch.zeros((), dtype=obj_t.dtype, device=obj_t.device)
    has_ignore = cfg.ignore_index is not None
    ign = (torch.full((), float(cfg.ignore_index), dtype=obj_t.dtype, device=obj_t.device)
           if has_ignore else None)
    out = obj_t.clone()
    # grid centres use the same offset convention as the reference (px + 0.5*sw)
    cx = (px + sw * 0.5).view(-1)
    cy = (py + sh * 0.5).view(-1)
    for i, boxes in enumerate(neg_rois):
        if boxes is None or int(boxes.shape[0]) == 0:
            continue
        b = boxes.to(device=out.device, dtype=torch.float32)
        inside = ((cx.unsqueeze(-1) >= b[:, 0]) & (cx.unsqueeze(-1) <= b[:, 2])
                  & (cy.unsqueeze(-1) >= b[:, 1]) & (cy.unsqueeze(-1) <= b[:, 3])
                  ).any(dim=-1).view(-1)
        is_pos = out[i] == 1
        out[i] = torch.where(inside & ~is_pos, zero, out[i])
        if has_ignore:
            out[i] = torch.where(~inside & ~is_pos, ign, out[i])
    return out


def _prior_grid(featmap_sizes, strides, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(px, py, sw, sh) per prior, cached per (sizes, strides, device).

    px/py are the UNOFFSET grid origins (offset=0, matching the reference),
    sw/sh are the level strides. Kept on device as plain tensors.
    """
    key = (tuple(tuple(int(v) for v in hw) for hw in featmap_sizes),
           tuple(tuple(_stride_pair(s)) for s in strides), str(device))
    hit = _PRIOR_CACHE.get(key)
    if hit is not None:
        return hit
    px_l, py_l, sw_l, sh_l = [], [], [], []
    for (h, w), s in zip(featmap_sizes, strides):
        sw, sh = _stride_pair(s)
        yy = torch.arange(h, dtype=torch.float32, device=device).view(-1, 1)
        xx = torch.arange(w, dtype=torch.float32, device=device).view(1, -1)
        px_l.append((xx * sw).expand(h, w).reshape(-1))
        py_l.append((yy * sh).expand(h, w).reshape(-1))
        sw_l.append(torch.full((h * w,), sw, dtype=torch.float32, device=device))
        sh_l.append(torch.full((h * w,), sh, dtype=torch.float32, device=device))
    out = (torch.cat(px_l), torch.cat(py_l), torch.cat(sw_l), torch.cat(sh_l))
    _PRIOR_CACHE[key] = out
    return out


def _pack_consts(boxes: torch.Tensor, valid: torch.Tensor, device) -> torch.Tensor:
    """Pack [N,4] tlbr boxes into [1,N,64]: 8 constants, each replicated 8x.

    slots: 0 x1, 1 y1, 2 x2, 3 y2, 4 gcx, 5 gcy, 6 valid, 7 gidx
    """
    n = boxes.shape[0]
    if n == 0:
        return torch.zeros((1, 0, CONSTS_PER_ROW), dtype=torch.float32, device=device)
    b = boxes.to(device=device, dtype=torch.float32)
    gcx = (b[:, 0] + b[:, 2]) * 0.5
    gcy = (b[:, 1] + b[:, 3]) * 0.5
    gidx = torch.arange(n, dtype=torch.float32, device=device)
    vals = [b[:, 0], b[:, 1], b[:, 2], b[:, 3], gcx, gcy,
            valid.to(device=device, dtype=torch.float32), gidx]
    # each constant occupies CONSTS_PER_ROW/8 identical lanes -> one Brcb fills
    # a whole 32B block from a single source element
    lanes = CONSTS_PER_ROW // 8
    cols = [v.unsqueeze(1).expand(n, lanes) for v in vals]  # [N,lanes] x 8
    packed = torch.cat(cols, dim=1)                         # [N, CONSTS_PER_ROW]
    return packed.unsqueeze(0)



def _knobs_supported(cfg: LossByFeatOpConfig) -> bool:
    """The kernel bakes these constants in; anything else must take the slow path."""
    return (abs(float(cfg.center_radius) - KERNEL_CENTER_RADIUS) < 1e-9
            and abs(float(cfg.iou_eps) - KERNEL_IOU_EPS) < 1e-12
            and abs(float(cfg.inf_cost) - KERNEL_INF_COST) < 1e-3
            and abs(float(cfg.cls_weight) - KERNEL_CLS_WEIGHT) < 1e-9
            and abs(float(cfg.iou_weight) - KERNEL_IOU_WEIGHT) < 1e-9
            and 1 <= int(cfg.candidate_topk) <= TOPK)


def is_supported(cls_scores: Sequence[torch.Tensor], cfg: LossByFeatOpConfig,
                 gt_instances: Sequence, gt_instances_ignore: Optional[Sequence] = None) -> bool:
    if cfg.num_classes != 1:
        return False
    if not (1 <= len(cls_scores) <= MAX_LEVELS):
        return False
    if len(cfg.strides) != len(cls_scores):
        return False
    if not _knobs_supported(cfg):
        return False
    for t in cls_scores:
        if t.dtype != torch.float32 or t.device.type != "npu":
            return False
    np_total = sum(int(t.shape[2]) * int(t.shape[3]) for t in cls_scores)
    if np_total % 8 != 0:
        return False
    gmax = max([0] + [int(_boxes(x).shape[0]) for x in gt_instances if x is not None])
    imax = max([0] + [int(_boxes(x).shape[0]) for x in (gt_instances_ignore or []) if x is not None])
    return gmax <= MAX_GT and imax <= MAX_IGN


def _require_fresh_extension():
    """A stale ad_driving._C reports confusing shape errors; say it plainly."""
    probe = getattr(ad_driving._C, "npu_loss_by_feat_contract", None)
    if probe is None or int(probe()) < CONTRACT_VERSION:
        raise RuntimeError(
            "ad_driving is a mixed install: extension contract %s, wrapper "
            "expects %d (const rows are [B, K, %d]). Running this pair corrupts "
            "the device (VEC UB out of bounds). Rebuild and reinstall the whole "
            "wheel: rm -rf build dist ad_driving/packages && "
            "bash ci/build.sh --python=<ver> --a5 && "
            "pip3 install --force-reinstall --no-deps dist/ad_driving-*.whl"
            % (probe() if probe is not None else "<missing>", CONTRACT_VERSION,
               CONSTS_PER_ROW))


def loss_by_feat(cls, obj, dx, dy, dw, dh, px, py, sw, sh, gt_const, ign_const):
    """Raw operator call -> (cost, iou, ign_mask, argmin_gt, argmin_iou)."""
    return ad_driving._C.npu_loss_by_feat(
        cls.contiguous(), obj.contiguous(),
        dx.contiguous(), dy.contiguous(), dw.contiguous(), dh.contiguous(),
        px.contiguous(), py.contiguous(), sw.contiguous(), sh.contiguous(),
        gt_const.contiguous(), ign_const.contiguous())


def _select_targets(cost, iou, ign_mask, valid_mask, arg_gt, arg_iou, gidx, gt_valid,
                    cfg: LossByFeatOpConfig):
    """Framework-side top-k / dynk / conflict finalisation.

    Selection reuses torch.topk's own indices (truncated to dynk), so the chosen
    set is *identical* to the reference `dynamic_k_matching` by construction --
    no threshold reconstruction, no tie rule to re-derive.
    """
    b, g, np_ = cost.shape
    dev = cost.device
    k = min(TOPK, int(cfg.candidate_topk), np_)

    # dynamic-k: floor(sum of top-k IoU) clamped to >= 1, disabled for padded gts.
    # The reference ranks IoU only over the rows inside the union of all gts'
    # (in_gt | in_centre) regions -- its assigner compacts the tensors to those
    # rows first -- so IoU elsewhere must not inflate the sum. Non-union rows are
    # zeroed (their IoU is discarded by the reference anyway), which also stands
    # in for "fewer than k union rows" because candidate IoU is >= 0.
    iou_union = torch.where(valid_mask.unsqueeze(1) > 0.5, iou, torch.zeros((), dtype=iou.dtype, device=dev))
    iou_top = torch.topk(iou_union, k, dim=2).values                   # [B,G,k]
    dynk = (iou_top.sum(-1).floor().clamp(min=1.0) * gt_valid).to(torch.int64)

    # Selection key: the saturated (non-both, cost >= inf_cost) plateau is full
    # of exact ties; the reference breaks them by *row order* (first valid row
    # wins), while torch.topk's tie order is unspecified. Adding row*1e-7 keeps
    # every distinct cost distinct (fp32 step at 1e5 is ~7.8e-3 >> 1e-7*Np) and
    # makes the plateau deterministic in the reference's order.
    np_ = cost.shape[2]
    # The reference runs topk on a COMPACTED [Nv, G] matrix (valid rows only,
    # ascending prior order). To reproduce its plateau order we key on the
    # position inside that compacted list, not the raw prior index.
    valid_rank = (torch.cumsum((valid_mask > 0.5).to(torch.int64), dim=1) - 1).to(torch.float32)
    row_key = valid_rank.unsqueeze(1)
    plateau = cost >= cfg.inf_cost
    sel_key = torch.where(plateau, cost + row_key * 1e-7, cost)
    _, cost_idx = torch.topk(sel_key, k, dim=2, largest=False)       # [B,G,k]
    rank = torch.arange(k, device=dev, dtype=torch.int64)
    keep = rank.view(1, 1, k) < dynk.unsqueeze(-1)                   # [B,G,k]

    # scatter the kept rows into a mask of width Np+1 (padded slot absorbs the
    # non-kept indices, so their writes can never touch a real row)
    safe_idx = torch.where(keep, cost_idx, torch.full_like(cost_idx, np_))
    sel_pad = torch.zeros((b, g, np_ + 1), dtype=torch.bool, device=dev)
    sel_pad.scatter_(2, safe_idx, keep)
    sel = sel_pad[:, :, :np_] & (valid_mask > 0.5).unsqueeze(1)       # [B,G,Np]
    # ^ reference candidates are exactly the union rows; the mask guard also
    #   protects the case "dynk > #valid rows of this gt" (masked cost would
    #   otherwise win a top-k slot).

    cnt = sel.sum(1)                                                 # [B,Np]
    big = torch.full((), 1e30, device=dev)
    sel_g = torch.where(sel, gidx.view(1, g, 1), big).min(1).values   # [B,Np]
    sel_iou = torch.where(sel, iou, torch.full((), -1.0, device=dev)).max(1).values

    multi = cnt > 1
    assigned = torch.where(multi, arg_gt, sel_g)
    assigned_iou = torch.where(multi, arg_iou, sel_iou)
    fg = cnt > 0

    # An image without any valid GT takes the reference's early return: the
    # assigner is never run, so obj_target stays all-zero and the ignore region
    # must NOT be stamped onto it.
    img_has_gt = gt_valid.any(dim=1, keepdim=True)
    ign = (ign_mask > 0.5) & img_has_gt
    gt_inds = torch.where(fg, assigned + 1.0, torch.zeros((), device=dev))
    # ignore_index=None 表示“不打 ignore”（与模型参考实现一致），不能用 float(None)。
    if cfg.ignore_index is not None:
        gt_inds = torch.where(ign & (~fg), torch.full((), float(cfg.ignore_index), device=dev), gt_inds)
    max_ov = torch.where(fg, assigned_iou, torch.full((), -1e5, device=dev))
    obj_t = torch.where(fg, torch.ones((), device=dev), torch.zeros((), device=dev))
    # reference order: fg wins over ignore (gt_inds -100 is overwritten by gt+1)
    if cfg.ignore_index is not None:
        obj_t = torch.where(ign & (~fg), torch.full((), float(cfg.ignore_index), device=dev), obj_t)
    return fg, gt_inds, max_ov, obj_t


def _check_flat_inputs(cls_scores, bbox_preds, objectnesses, num_imgs):
    """The kernel reads f32 / ND / matching feature maps; anything else must fail loudly."""
    lv = len(cls_scores)
    if not (1 <= lv <= MAX_LEVELS):
        raise ValueError(f"loss_by_feat v1 supports 1..{MAX_LEVELS} levels, got {lv}")
    if len(bbox_preds) != lv or len(objectnesses) != lv:
        raise ValueError("cls_scores / bbox_preds / objectnesses level counts differ")
    np_total = 0
    for lvl, (c, b, o) in enumerate(zip(cls_scores, bbox_preds, objectnesses)):
        for name, t, ch in (("cls", c, 1), ("bbox", b, 4), ("obj", o, 1)):
            if t.dtype != torch.float32:
                raise ValueError(f"level {lvl} {name}: dtype {t.dtype}, expected float32")
            if t.device != cls_scores[0].device:
                raise ValueError(f"level {lvl} {name}: device mismatch")
            if t.dim() != 4 or int(t.shape[0]) != num_imgs or int(t.shape[1]) != ch:
                raise ValueError(f"level {lvl} {name}: shape {tuple(t.shape)}, "
                                 f"expected ({num_imgs}, {ch}, H, W)")
        if tuple(c.shape[2:]) != tuple(b.shape[2:]) or tuple(c.shape[2:]) != tuple(o.shape[2:]):
            raise ValueError(f"level {lvl}: feature map sizes differ "
                             f"{tuple(c.shape[2:])} / {tuple(b.shape[2:])} / {tuple(o.shape[2:])}")
        np_total += int(c.shape[2]) * int(c.shape[3])
    if np_total % 8 != 0:
        raise ValueError(f"total priors {np_total} must be a multiple of 8")
    if np_total > (1 << 22):
        raise ValueError(f"total priors {np_total} exceeds 2^22")


def build_targets_for_loss(cls_scores: Sequence[torch.Tensor],
                           bbox_preds: Sequence[torch.Tensor],
                           objectnesses: Sequence[torch.Tensor],
                           gt_instances: Sequence,
                           cfg: LossByFeatOpConfig,
                           gt_instances_ignore: Optional[Sequence] = None):
    """Drop-in replacement for ``multi_apply(_get_targets_single, ...)``.

    Returns the same per-image lists as the reference path:
      (pos_masks, cls_targets, obj_targets, bbox_targets,
       sub_class_targets, l1_targets, num_fg_imgs)
    """
    if not isinstance(gt_instances_ignore, (list, tuple)):
        gt_instances_ignore = [None] * len(gt_instances)
    if len(gt_instances_ignore) != len(gt_instances):
        raise ValueError("gt_instances_ignore length mismatch")

    num_imgs = len(gt_instances)
    dev = cls_scores[0].device
    num_classes = int(cfg.num_classes)
    if num_classes != 1:
        raise ValueError("loss_by_feat v1 supports num_classes == 1 only")
    if not _knobs_supported(cfg):
        raise ValueError(
            "loss_by_feat v1 bakes center_radius=2.5 / iou_eps=1e-7 / inf_cost=1e5 / "
            "cls_weight=1 / iou_weight=3 / candidate_topk<=10 into the kernel; "
            "this cfg needs the reference path")
    _check_flat_inputs(cls_scores, bbox_preds, objectnesses, num_imgs)
    _require_fresh_extension()
    for g in gt_instances:
        lab = _labels(g)
        if lab.numel() > 0 and int(lab.max().item()) != 0:
            raise ValueError("num_classes==1 requires all gt labels to be 0")

    # -2 (forced-negative ROI) boxes are pulled out of the ignore region first,
    # exactly like the reference; they are re-applied to obj_target afterwards.
    ign_rois = None
    if gt_instances_ignore is not None:
        split_ign, neg_per_img = [], []
        for ign in gt_instances_ignore:
            keep_ign, neg = _split_neg_rois(ign, cfg)
            split_ign.append(keep_ign)
            neg_per_img.append(neg)
        if any(neg is not None for neg in neg_per_img):
            gt_instances_ignore, ign_rois = split_ign, neg_per_img

    # flatten NCHW -> [B, Np] per level, concatenated
    def flat(t, ch):
        if ch > 0:
            return torch.cat([x.permute(0, 2, 3, 1).reshape(num_imgs, -1, ch) for x in t], dim=1)
        return torch.cat([x.permute(0, 2, 3, 1).reshape(num_imgs, -1) for x in t], dim=1)

    cls_flat = flat(cls_scores, 1).squeeze(-1).contiguous()          # [B,Np]
    obj_flat = flat(objectnesses, 0).contiguous()                    # [B,Np]
    bbox_flat = flat(bbox_preds, 4)                                  # [B,Np,4]
    dx, dy, dw, dh = (bbox_flat[..., i].contiguous() for i in range(4))

    featmap_sizes = [tuple(int(v) for v in c.shape[2:]) for c in cls_scores]
    px, py, sw, sh = _prior_grid(featmap_sizes, cfg.strides, dev)

    # pack GT / ignore instances (capacity padded; valid=0 for padding).
    # Never truncate: silently dropping instances would change the loss.
    gmax = max([1] + [int(_boxes(x).shape[0]) for x in gt_instances])
    imax = max([1] + [int(_boxes(x).shape[0]) for x in gt_instances_ignore])
    if gmax > MAX_GT or imax > MAX_IGN:
        raise ValueError(f"gt/ignore instance count {gmax}/{imax} exceeds "
                         f"capacity {MAX_GT}/{MAX_IGN}; use the reference path")
    gt_const, gt_valid = _pack_all(gt_instances, gmax, dev)
    ign_const, _ = _pack_all(gt_instances_ignore, imax, dev)

    cost, iou, ign_mask, valid_mask, arg_gt, arg_iou = loss_by_feat(
        cls_flat, obj_flat, dx, dy, dw, dh, px, py, sw, sh, gt_const, ign_const)
    # rows outside the union (in_gt | in_centre of any gt) are not candidates
    # in the reference; park them above any attainable cost.
    cost = cost.masked_fill((valid_mask <= 0.5).unsqueeze(1), 2.0e9)

    gidx = torch.arange(gmax, dtype=torch.float32, device=dev)
    fg, gt_inds, max_ov, obj_t = _select_targets(
        cost, iou, ign_mask, valid_mask, arg_gt, arg_iou, gidx, gt_valid, cfg)
    if ign_rois is not None:
        obj_t = _apply_neg_roi_focus(px, py, sw, sh, obj_t, ign_rois, cfg)

    counts = [int(v) for v in fg.sum(1).tolist()]
    gt_boxes_orig = [_boxes(x).to(dev) for x in gt_instances]
    has_sub = len(cfg.sub_class_nc) > 0

    pos_masks, cls_targets, obj_targets, bbox_targets, l1_targets = [], [], [], [], []
    sub_targets = []
    for i in range(num_imgs):
        n = counts[i]
        pos_masks.append(fg[i])
        obj_targets.append(obj_t[i].reshape(-1, 1))
        l1_targets.append(torch.zeros((n, 4), dtype=torch.float32, device=dev))
        if n == 0:
            cls_targets.append(torch.zeros((0, num_classes), dtype=torch.float32, device=dev))
            bbox_targets.append(torch.zeros((0, 4), dtype=torch.float32, device=dev))
            if has_sub:
                sub_targets.append([torch.zeros((0, nc), dtype=torch.float32, device=dev)
                                    for nc in cfg.sub_class_nc])
            continue
        pos_idx = torch.nonzero(fg[i], as_tuple=False).squeeze(1)
        pos_gt = gt_inds[i][pos_idx].to(torch.int64) - 1
        pos_iou = max_ov[i][pos_idx]
        labels_i = _labels(gt_instances[i]).to(torch.int64)[pos_gt]
        cls_targets.append(F.one_hot(labels_i, num_classes).to(torch.float32) * pos_iou.unsqueeze(-1))
        bbox_target = gt_boxes_orig[i][pos_gt]
        bbox_targets.append(bbox_target)
        if cfg.use_l1:
            l1_targets[-1] = _get_l1_target(l1_targets[-1], bbox_target,
                                            px[pos_idx], py[pos_idx], sw[pos_idx], sh[pos_idx])
        if has_sub:
            sub_targets.append(_sub_class_targets(gt_instances[i], pos_gt, pos_iou, cfg))

    if not has_sub:
        sub_targets = [None] * num_imgs
    return (pos_masks, cls_targets, obj_targets, bbox_targets,
            sub_targets, l1_targets, counts)


def _get_l1_target(l1, gt_boxes, px, py, sw, sh, eps: float = 1e-8):
    """gt boxes -> (centre offset / stride, log(w/stride), log(h/stride)).

    Mirrors the head's ``_get_l1_target``, which regresses against the UNOFFSET
    grid priors (``priors[pos_inds]``), not the 0.5-offset assignment priors.
    """
    gcx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
    gcy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
    gw = gt_boxes[:, 2] - gt_boxes[:, 0]
    gh = gt_boxes[:, 3] - gt_boxes[:, 1]
    l1[:, 0] = (gcx - px) / sw
    l1[:, 1] = (gcy - py) / sh
    l1[:, 2] = torch.log(gw / sw + eps)
    l1[:, 3] = torch.log(gh / sh + eps)
    return l1


def _sub_class_targets(inst, pos_gt, pos_ious, cfg: LossByFeatOpConfig):
    """Per-channel one-hot sub-class targets, mirroring ``_get_targets_single``.

    Rows whose sub-label is negative are zeroed, then optionally scaled by the
    assigned IoU, and finally stamped with -1 so the loss can ignore them.
    """
    subs = inst["sub_classes"] if isinstance(inst, dict) else inst.sub_classes
    if subs is None:
        raise ValueError("cfg.sub_class_nc is set but gt_instances carry no sub_classes")
    out = []
    for ch, nc in enumerate(cfg.sub_class_nc):
        lab = subs.to(torch.int64)[pos_gt, ch].clone()      # clone: never mutate the caller's GT
        ignore = lab < 0
        lab[ignore] = 0
        oh = F.one_hot(lab, int(nc))
        oh[ignore] *= 0
        if cfg.attrs_aware:
            oh = oh * pos_ious.unsqueeze(-1)
        oh[ignore] += -1
        out.append(oh)
    return out


def _pack_all(instances: Sequence, cap: int, dev):
    """Per-image constant blocks [B, cap, 64] + valid mask [B, cap].

    The kernel addresses gt_const as [(img*Gmax + g) * 64], so every image owns
    its own padded block; padding rows carry valid=0 and are inert.
    """
    b = len(instances)
    packed = torch.zeros((b, cap, CONSTS_PER_ROW), dtype=torch.float32, device=dev)
    valid = torch.zeros((b, cap), dtype=torch.float32, device=dev)
    for i, inst in enumerate(instances):
        if inst is None:
            continue
        bb = _boxes(inst)
        if bb.numel() == 0:
            continue
        k = int(bb.shape[0])
        if k > cap:
            raise ValueError(f"instance count {k} exceeds capacity {cap}")
        row = _pack_consts(bb.to(device=dev, dtype=torch.float32),
                           torch.ones((k,), device=dev), dev)   # [1, k, 64]
        packed[i, :k] = row[0]
        valid[i, :k] = 1.0
    return packed, valid
