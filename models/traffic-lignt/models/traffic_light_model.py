"""
TrafficLightModel — End-to-end traffic light detection model.

Architecture:
  imgs [B,3,3,512,1024]
    → HENet Backbone → 4 stage features
    → FPN_LSS Neck → [B*3, 512, 128, 256]
    → DimReduce → [B, 3, 128, 128, 256]
    → Sparse4DKeyPointsHead (Instance Bank + Decoder + QIM)
    → SparseTLHead (board-level attributes)
"""

import torch
import torch.nn as nn

from .backbone import HENet
from .neck import FPN_LSS
from .dim_reduce import DimReduce
from .anchor_encoder import Sparse4d3DKeyPointsEncoder
from .instance_bank import KeyPointsInstanceBank
from .deformable import DeformableFeatureAggregation
from .refine import RefinementModule
from .decoder import KeyPointsDecoder
from .qim import QueryInteractionModule
from .sparse_tl_head import SparseTLHead
from .loss import TrafficLightLoss


class TimeEmbedding(nn.Module):
    """Encode time interval into a feature vector."""

    def __init__(self, embed_dims=128):
        super().__init__()
        self.fc1 = nn.Linear(1, embed_dims)
        self.fc2 = nn.Linear(embed_dims * 2, embed_dims)

    def forward(self, time_interval, num_queries):
        """
        Args:
            time_interval: [B]
            num_queries: int
        Returns:
            time_embed: [B, num_queries, embed_dims]
        """
        t = time_interval.unsqueeze(-1)              # [B, 1]
        t_embed = self.fc1(t)                         # [B, 128]
        t_embed = t_embed.unsqueeze(1).expand(-1, num_queries, -1)  # [B, N, 128]
        return t_embed


class TrafficLightModel(nn.Module):
    """End-to-end Traffic Light detection model.

    Modes:
      forward_train: returns loss dict
      inference: returns detection results
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        mc = cfg.model

        # Backbone
        self.backbone = HENet(
            in_channels=mc.backbone_in_channels,
            block_nums=mc.block_nums,
            embed_dims=mc.embed_dims,
            mlp_ratios=mc.mlp_ratios,
            block_cls_names=mc.block_cls,
        )

        # Neck
        self.neck = FPN_LSS(
            in_channels=mc.neck_in_channels,
            out_channels=mc.neck_out_channels,
            scale_factor=mc.neck_scale_factor,
        )

        # Dimension reduction
        self.dim_reduce = DimReduce(
            in_channels=mc.neck_out_channels,
            out_channels=mc.fvp_embed_dims,
        )

        # Detection head components
        self.anchor_encoder = Sparse4d3DKeyPointsEncoder(mc.embed_dims_head)
        self.instance_bank = KeyPointsInstanceBank(mc.num_anchor, mc.embed_dims_head)
        self.deformable = DeformableFeatureAggregation(
            embed_dims=mc.embed_dims_head,
            num_groups=mc.num_groups,
            num_cams=mc.num_cams,
            num_pts=mc.num_pts,
            img_h=mc.img_h,
            img_w=mc.img_w,
        )
        self.refine = RefinementModule(
            embed_dims=mc.embed_dims_head,
            num_cls=mc.num_cls,
            num_color=mc.num_color,
            num_blink=mc.num_blink,
            num_countdown_status=mc.num_countdown_status,
            num_countdown_ones=mc.num_countdown_ones,
            num_countdown_tens=mc.num_countdown_tens,
        )

        # Decoder
        self.decoder = KeyPointsDecoder(
            embed_dims=mc.embed_dims_head,
            num_decoder=mc.num_decoder,
            num_single_frame_decoder=mc.num_single_frame_decoder,
            num_groups=mc.num_groups,
            num_anchor=mc.num_anchor,
            deformable=self.deformable,
            refine=self.refine,
            anchor_encoder=self.anchor_encoder,
        )

        # QIM
        self.qim = QueryInteractionModule(mc.num_temp_instances, mc.embed_dims_head)

        # Time embedding
        self.time_embed = TimeEmbedding(mc.embed_dims_head)

        # SparseTLHead
        self.tl_head = SparseTLHead(mc.embed_dims_head, mc.tl_decoder_layers)

        # Loss function
        self.loss_fn = TrafficLightLoss(cfg)

        self.num_anchor = mc.num_anchor
        self.score_threshold = mc.score_threshold

    def extract_features(self, imgs):
        """Extract image features through backbone + neck + dim_reduce.

        Args:
            imgs: [B, num_cams, 3, H, W]

        Returns:
            feature_maps: [B*num_cams, 128, H_feat, W_feat]
        """
        B, C, _, H, W = imgs.shape
        x = imgs.reshape(B * C, 3, H, W)           # [B*3, 3, 512, 1024]

        stages = self.backbone(x)                    # list of 4 features
        neck_out = self.neck(stages)                 # [B*3, 512, 128, 256]
        feat = self.dim_reduce(neck_out, C)           # [B, 3, 128, 128, 256]

        # Flatten for decoder: [B*3, 128, 128, 256]
        feat_flat = feat.reshape(B * C, *feat.shape[2:])
        return feat_flat

    def forward_train(self, imgs, projection_mat, time_interval, gt_targets):
        """Training forward pass.

        Returns:
            Dict of losses including 'total_loss'.
        """
        B = imgs.shape[0]
        feature_maps = self.extract_features(imgs)

        # Initialize queries
        det_anchor, det_feature = self.instance_bank(B)

        # Get track queries
        track_anchor, track_feature = self.qim.get_track_queries(B)

        # Time embedding
        t_embed = self.time_embed(time_interval, self.num_anchor)
        det_feature = det_feature + t_embed  # simple additive fusion

        # Run decoder
        all_preds, final_feature = self.decoder(
            det_feature, det_anchor, track_anchor, track_feature,
            feature_maps, projection_mat
        )

        # Run SparseTLHead on final decoder feature
        tl_preds = self.tl_head(final_feature)

        # Compute losses
        losses = self.loss_fn(all_preds, gt_targets, tl_preds)

        # Update QIM with last layer predictions
        last_pred = all_preds[-1]
        self.qim.update(last_pred['positions'], final_feature, last_pred['cls'])

        return losses

    @torch.no_grad()
    def inference(self, imgs, projection_mat, time_interval):
        """Inference forward pass.

        Returns:
            List of detection dicts, one per batch element.
        """
        B = imgs.shape[0]
        feature_maps = self.extract_features(imgs)

        det_anchor, det_feature = self.instance_bank(B)
        track_anchor, track_feature = self.qim.get_track_queries(B)

        t_embed = self.time_embed(time_interval, self.num_anchor)
        det_feature = det_feature + t_embed

        all_preds, final_feature = self.decoder(
            det_feature, det_anchor, track_anchor, track_feature,
            feature_maps, projection_mat
        )

        # Use last layer output
        last_pred = all_preds[-1]

        # Update QIM
        self.qim.update(last_pred['positions'], final_feature, last_pred['cls'])

        # Post-process: filter by score
        results = []
        cls_probs = last_pred['cls'].softmax(dim=-1)  # [B, N, 17]
        scores, classes = cls_probs.max(dim=-1)        # [B, N]

        for b in range(B):
            mask = scores[b] > self.score_threshold
            result = {
                'positions': last_pred['positions'][b][mask],
                'scores': scores[b][mask],
                'classes': classes[b][mask],
                'colors': last_pred['color'][b][mask].argmax(dim=-1),
                'blinks': last_pred['blink'][b][mask].argmax(dim=-1),
                'countdown_status': last_pred['countdown_status'][b][mask].argmax(dim=-1),
                'countdown_ones': last_pred['countdown_ones'][b][mask].argmax(dim=-1),
                'countdown_tens': last_pred['countdown_tens'][b][mask].argmax(dim=-1),
            }
            results.append(result)

        return results

    def reset_tracking(self):
        """Reset temporal tracking state (for new sequences)."""
        self.qim.reset()

    def forward(self, imgs, projection_mat, time_interval, gt_targets=None):
        if gt_targets is not None:
            return self.forward_train(imgs, projection_mat, time_interval, gt_targets)
        return self.inference(imgs, projection_mat, time_interval)
