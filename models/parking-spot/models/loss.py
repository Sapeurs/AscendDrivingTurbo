"""
Loss functions for query-based parking spot detection.

4 层 Decoder 输出辅助损失 (Deep Supervision)。
损失项:
  - loss_cls: 分类 Focal Loss (平行/垂直/倾斜)
  - loss_coord: 坐标 L1 Loss (4角点)
  - loss_occupancy: 占用状态 Loss (占用/空闲)
  - loss_fuzzy: 模糊状态 Loss (清晰/模糊)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """
        Args:
            pred: [B, N, C] logits
            target: [B, N] class indices
        """
        B, N, C = pred.shape
        pred_softmax = pred.softmax(dim=-1)
        target_onehot = torch.zeros_like(pred_softmax)
        target_onehot.scatter_(-1, target.unsqueeze(-1), 1)

        pt = (pred_softmax * target_onehot).sum(dim=-1)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        ce_loss = F.cross_entropy(pred.permute(0, 2, 1), target, reduction='none')

        return (focal_weight * ce_loss).sum() / max(target_onehot.sum(), 1)


class ParkingSpotLoss(nn.Module):
    """Query-based parking spot detection loss."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        self.l1_loss = nn.SmoothL1Loss(reduction='none')

    def forward(self, outputs, gt_targets):
        """
        Args:
            outputs: Dict with stacked tensors:
                cls_logits: [4, B, 64, 3]
                occ_logits: [4, B, 64, 2]
                fuzzy_logits: [4, B, 64, 2]
                coords: [4, B, 64, 8]
            gt_targets: List of GT dicts per batch element.

        Returns:
            Dict of losses.
        """
        num_layers = outputs['cls_logits'].shape[0]
        device = outputs['cls_logits'].device

        total_losses = {
            'total_loss': torch.tensor(0.0, device=device),
            'loss_cls': torch.tensor(0.0, device=device),
            'loss_coord': torch.tensor(0.0, device=device),
            'loss_occupancy': torch.tensor(0.0, device=device),
            'loss_fuzzy': torch.tensor(0.0, device=device),
        }

        for i in range(num_layers):
            # 权重递减
            layer_weight = self.cfg.train.aux_loss_decay ** (num_layers - 1 - i)
            if i == num_layers - 1:
                layer_weight = 1.0

            layer_losses = self._compute_layer_loss(
                outputs['cls_logits'][i],
                outputs['occ_logits'][i],
                outputs['fuzzy_logits'][i],
                outputs['coords'][i],
                gt_targets,
            )

            for key in total_losses:
                if key in layer_losses:
                    total_losses[key] = total_losses[key] + layer_weight * layer_losses[key]

        return total_losses

    def _compute_layer_loss(self, cls_logits, occ_logits, fuzzy_logits, coords, gt_targets):
        """Compute loss for a single decoder layer."""
        B, N = cls_logits.shape[:2]
        device = cls_logits.device

        loss_cls = torch.tensor(0.0, device=device)
        loss_coord = torch.tensor(0.0, device=device)
        loss_occupancy = torch.tensor(0.0, device=device)
        loss_fuzzy = torch.tensor(0.0, device=device)

        total_pos = 0
        for b in range(B):
            gt = gt_targets[b]
            gt_corners = gt['corners'].to(device)  # [N_gt, 4, 2]
            gt_types = gt['types'].to(device)
            gt_occupied = gt['occupied'].to(device)
            gt_fuzzy = gt.get('fuzzy', None)
            if gt_fuzzy is None:
                gt_fuzzy = torch.zeros(len(gt_types), dtype=torch.long, device=device)
            else:
                gt_fuzzy = gt_fuzzy.to(device)

            N_gt = len(gt_corners)
            if N_gt == 0:
                continue

            # GT 中心
            gt_centers = gt_corners.mean(dim=1)  # [N_gt, 2]

            # 预测锚点中心 (从 coords 解码)
            # coords: [N, 8] -> [N, 4, 2]
            pred_corners = coords[b].reshape(N, 4, 2)
            pred_centers = pred_corners.mean(dim=1)  # [N, 2]

            # 最近邻匹配
            dist = torch.cdist(pred_centers, gt_centers)
            min_dist, matched_idx = dist.min(dim=0)

            # 正样本
            pos_mask = min_dist < 5.0
            pos_gt_idx = matched_idx[pos_mask]
            pos_pred_idx = torch.where(pos_mask)[0]

            if len(pos_pred_idx) == 0:
                continue

            total_pos += len(pos_pred_idx)

            # 分类损失
            target_cls = torch.zeros(N, dtype=torch.long, device=device)
            target_cls[pos_pred_idx] = gt_types[pos_gt_idx]
            loss_cls = loss_cls + self.focal_loss(cls_logits[b:b+1], target_cls.unsqueeze(0))

            # 坐标损失 (正样本)
            matched_gt_corners = gt_corners[pos_gt_idx]  # [N_pos, 4, 2]
            # 归一化 GT 坐标到 [0, 1]
            gt_coords_norm = self._normalize_corners(matched_gt_corners)  # [N_pos, 4, 2]
            gt_coords_flat = gt_coords_norm.reshape(-1, 8)  # [N_pos, 8]
            pred_coords_pos = coords[b, pos_pred_idx]  # [N_pos, 8]
            loss_coord = loss_coord + self.l1_loss(pred_coords_pos, gt_coords_flat).sum()

            # 占用损失
            target_occ = gt_occupied[pos_gt_idx]
            loss_occupancy = loss_occupancy + F.cross_entropy(
                occ_logits[b, pos_pred_idx], target_occ
            )

            # 模糊损失
            target_fuzzy = gt_fuzzy[pos_gt_idx]
            loss_fuzzy = loss_fuzzy + F.cross_entropy(
                fuzzy_logits[b, pos_pred_idx], target_fuzzy
            )

        total_pos = max(total_pos, 1)
        losses = {
            'loss_cls': loss_cls / B,
            'loss_coord': loss_coord / total_pos,
            'loss_occupancy': loss_occupancy / total_pos,
            'loss_fuzzy': loss_fuzzy / total_pos,
        }

        tc = self.cfg.train
        losses['total_loss'] = (
            tc.loss_cls_weight * losses['loss_cls'] +
            tc.loss_coord_weight * losses['loss_coord'] +
            tc.loss_occupancy_weight * losses['loss_occupancy'] +
            tc.loss_fuzzy_weight * losses['loss_fuzzy']
        )

        return losses

    def _normalize_corners(self, corners):
        """归一化角点坐标到 [0, 1]。

        Args:
            corners: [N, 4, 2] in meters
        Returns:
            [N, 4, 2] normalized
        """
        x_range = (-30.0, 30.0)
        y_range = (-15.0, 15.0)

        x = (corners[..., 0] - x_range[0]) / (x_range[1] - x_range[0])
        y = (corners[..., 1] - y_range[0]) / (y_range[1] - y_range[0])

        return torch.stack([x, y], dim=-1).clamp(0, 1)
