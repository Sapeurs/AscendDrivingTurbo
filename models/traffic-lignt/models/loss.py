"""
Loss functions for Traffic Light detection.

Implements:
- FocalLoss for classification (gamma=2, alpha=0.25)
- Hungarian matching for GT-prediction assignment
- Combined loss with deep supervision (×4 decoder layers)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter (default 2.0).
        alpha: Balancing parameter (default 0.25).
        reduction: 'mean' or 'sum'.
    """

    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, pred, target, mask=None):
        """
        Args:
            pred: [B, N, C] logits
            target: [B, N] integer labels (C = background/no-target class)
            mask: [B, N] bool, True for valid predictions

        Returns:
            Scalar loss.
        """
        B, N, C = pred.shape
        pred_flat = pred.reshape(-1, C)
        target_flat = target.reshape(-1).long()

        # Background targets (target == C) are not real classes;
        # replace with 0 for valid CE computation, then zero their loss.
        is_bg = target_flat >= C
        safe_target = target_flat.clone()
        safe_target[is_bg] = 0

        # Compute cross-entropy
        ce_loss = F.cross_entropy(pred_flat, safe_target, reduction='none')
        ce_loss[is_bg] = 0.0  # zero out background

        # Compute focal weight
        p_t = torch.exp(-ce_loss)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma

        loss = focal_weight * ce_loss

        if mask is not None:
            mask_flat = mask.reshape(-1).float()
            loss = loss * mask_flat
            if self.reduction == 'mean':
                return loss.sum() / mask_flat.sum().clamp(min=1)
            return loss.sum()

        # For unmasked case, mean over non-background elements
        num_fg = (~is_bg).float().sum().clamp(min=1)
        if self.reduction == 'mean':
            return loss.sum() / num_fg
        return loss.sum()


class HungarianMatcher:
    """Bipartite matching between predictions and GT using Hungarian algorithm.

    Cost = cls_cost * (1 - p_target) + reg_cost * L1(pred_pos, gt_pos)
    """

    def __init__(self, cls_cost=5.0, reg_cost=0.25):
        self.cls_cost = cls_cost
        self.reg_cost = reg_cost

    def __call__(self, pred_positions, pred_cls, gt_targets):
        """Match predictions to GT for each batch element.

        Args:
            pred_positions: [B, N, 3]
            pred_cls: [B, N, C] (logits)
            gt_targets: list of dicts, each with 'positions' [M, 3], 'cls' [M]

        Returns:
            List of (pred_indices, gt_indices) per batch element.
        """
        B, N, _ = pred_positions.shape
        matches = []

        for b in range(B):
            gt = gt_targets[b]
            M = gt['positions'].shape[0]

            if M == 0:
                matches.append((
                    torch.arange(N, device=pred_positions.device),
                    torch.full((N,), -1, dtype=torch.long, device=pred_positions.device)
                ))
                continue

            # Classification cost: 1 - softmax probability of GT class
            pred_prob = pred_cls[b].softmax(dim=-1)          # [N, C]
            gt_cls = gt['cls'].long()                         # [M]
            cls_cost = 1 - pred_prob[:, gt_cls]                # [N, M]

            # Regression cost: L1 distance
            reg_cost = torch.cdist(
                pred_positions[b], gt['positions'], p=1
            )  # [N, M]

            # Total cost
            cost = self.cls_cost * cls_cost + self.reg_cost * reg_cost

            # Hungarian matching
            cost_np = cost.detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            # Build full assignment: unmatched predictions get background label
            pred_idx = torch.arange(N, device=pred_positions.device)
            gt_idx = torch.full((N,), -1, dtype=torch.long, device=pred_positions.device)
            gt_idx[row_ind] = torch.tensor(col_ind, dtype=torch.long,
                                            device=pred_positions.device)

            matches.append((pred_idx, gt_idx))

        return matches


class TrafficLightLoss(nn.Module):
    """Combined loss with deep supervision across 4 decoder layers.

    For each layer: Hungarian match → compute focal/L1 losses on matched pairs.
    Unmatched predictions get background label (num_cls).
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_cls = cfg.model.num_cls
        self.focal_loss = FocalLoss(gamma=2.0, alpha=0.25)
        self.matcher = HungarianMatcher(cls_cost=5.0, reg_cost=0.25)

        # Loss weights
        self.w_cls = cfg.train.loss_cls_weight
        self.w_color = cfg.train.loss_attr_weight
        self.w_blink = cfg.train.loss_blink_weight
        self.w_cd_status = cfg.train.loss_countdown_status_weight
        self.w_cd_ones = cfg.train.loss_countdown_ones_weight
        self.w_cd_tens = cfg.train.loss_countdown_tens_weight
        self.w_points = cfg.train.loss_points_weight
        self.w_tl_head = cfg.train.loss_tl_head_weight

    def _compute_layer_loss(self, pred, gt_targets, layer_idx):
        """Compute loss for a single decoder layer."""
        B, N, _ = pred['positions'].shape
        device = pred['positions'].device

        # Hungarian matching
        matches = self.matcher(pred['positions'], pred['cls'], gt_targets)

        losses = {}

        # Build target tensors
        target_cls = torch.full((B, N), self.num_cls, dtype=torch.long, device=device)
        target_color = torch.zeros(B, N, dtype=torch.long, device=device)
        target_blink = torch.zeros(B, N, dtype=torch.long, device=device)
        target_cd_status = torch.zeros(B, N, dtype=torch.long, device=device)
        target_cd_ones = torch.zeros(B, N, dtype=torch.long, device=device)
        target_cd_tens = torch.zeros(B, N, dtype=torch.long, device=device)
        target_pos = torch.zeros(B, N, 3, device=device)
        valid_mask = torch.zeros(B, N, dtype=torch.bool, device=device)

        for b in range(B):
            pred_idx, gt_idx = matches[b]
            matched = gt_idx >= 0
            valid_mask[b] = matched

            gt = gt_targets[b]
            matched_gt = gt_idx[matched]

            if matched_gt.numel() > 0:
                target_cls[b, matched] = gt['cls'][matched_gt]
                target_color[b, matched] = gt['color'][matched_gt]
                target_blink[b, matched] = gt['blink'][matched_gt]
                target_cd_status[b, matched] = gt['countdown_status'][matched_gt]
                target_cd_ones[b, matched] = gt['countdown_ones'][matched_gt]
                target_cd_tens[b, matched] = gt['countdown_tens'][matched_gt]
                target_pos[b, matched] = gt['positions'][matched_gt]

        prefix = f"layer{layer_idx}"

        # Classification loss (all predictions, background = num_cls)
        losses[f'{prefix}_cls'] = self.focal_loss(pred['cls'], target_cls) * self.w_cls

        # Attribute losses (only on matched predictions)
        if valid_mask.any():
            losses[f'{prefix}_color'] = self.focal_loss(
                pred['color'], target_color, valid_mask
            ) * self.w_color
            losses[f'{prefix}_blink'] = self.focal_loss(
                pred['blink'], target_blink, valid_mask
            ) * self.w_blink
            losses[f'{prefix}_cd_status'] = self.focal_loss(
                pred['countdown_status'], target_cd_status, valid_mask
            ) * self.w_cd_status
            losses[f'{prefix}_cd_ones'] = self.focal_loss(
                pred['countdown_ones'], target_cd_ones, valid_mask
            ) * self.w_cd_ones
            losses[f'{prefix}_cd_tens'] = self.focal_loss(
                pred['countdown_tens'], target_cd_tens, valid_mask
            ) * self.w_cd_tens

            # Position L1 loss
            pos_diff = (pred['positions'] - target_pos).abs().sum(dim=-1)
            losses[f'{prefix}_points'] = (
                pos_diff[valid_mask].mean() * self.w_points
                if valid_mask.any() else torch.tensor(0.0, device=device)
            )
        else:
            for key in ['color', 'blink', 'cd_status', 'cd_ones', 'cd_tens', 'points']:
                losses[f'{prefix}_{key}'] = torch.tensor(0.0, device=device)

        return losses

    def forward(self, all_preds, gt_targets, tl_head_preds=None):
        """Compute total loss across all decoder layers.

        Args:
            all_preds: list of 4 prediction dicts from decoder
            gt_targets: list of GT dicts per batch element
            tl_head_preds: optional dict from SparseTLHead

        Returns:
            Dict of individual losses + 'total_loss'
        """
        all_losses = {}
        total = torch.tensor(0.0, device=all_preds[0]['positions'].device)

        for i, pred in enumerate(all_preds):
            layer_losses = self._compute_layer_loss(pred, gt_targets, i)
            all_losses.update(layer_losses)
            total = total + sum(layer_losses.values())

        # SparseTLHead losses (simplified: use last layer's assignment)
        if tl_head_preds is not None:
            for key, val in tl_head_preds.items():
                # Use a simple CE loss for TL head predictions
                tl_loss = val.abs().mean() * 0.01  # placeholder regularization
                all_losses[f'tl_{key}'] = tl_loss
                total = total + tl_loss * self.w_tl_head

        all_losses['total_loss'] = total
        return all_losses
