"""
ParkingSpotModel — End-to-end parking spot detection model.

Architecture: Image Feature Extraction → BEV → Query-based Detection Decoder

  imgs [B, 4, 3, 480, 640]
    → ResNet34 Backbone → multi-scale features
    → FPN Neck → fused features
    → BEV Encoder → BEV feature map
    → Instance Bank → 64 learnable queries + anchors
    → Detection Decoder (4 layers)
        → Self-Attention + Cross-Attention + FFN + Refinement
        → iterative prediction per layer
    → 输出 (堆叠后):
        cls_logits: [4, B, 64, 3] 分类 (平行/垂直/倾斜)
        occ_logits: [4, B, 64, 2] 占用 (占用/空闲)
        fuzzy_logits: [4, B, 64, 2] 模糊 (清晰/模糊)
        coords: [4, B, 64, 8] sigmoid归一化坐标 (4角点×2)
"""

import torch
import torch.nn as nn

from .backbone import ResNetBackbone
from .neck import FPNNeck
from .bev_encoder import BEVEncoder
from .instance_bank import InstanceBank
from .decoder import DetectionDecoder
from .loss import ParkingSpotLoss


class ParkingSpotModel(nn.Module):
    """End-to-end parking spot detection model."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        mc = cfg.model

        # 1. Image Feature Extraction
        self.backbone = ResNetBackbone(
            in_channels=mc.backbone_in_channels,
            layers=mc.backbone_layers,
            channels=mc.backbone_channels,
        )

        # 2. FPN Neck
        self.neck = FPNNeck(
            in_channels_list=mc.backbone_channels,
            out_channels=mc.neck_out_channels,
        )

        # 3. BEV Encoder
        self.bev_encoder = BEVEncoder(
            bev_h=mc.bev_h,
            bev_w=mc.bev_w,
            embed_dims=mc.bev_embed_dims,
            num_heads=mc.num_heads,
            num_layers=2,
            num_cams=mc.num_cams,
        )

        self.feat_proj = nn.Sequential(
            nn.Linear(mc.neck_out_channels, mc.bev_embed_dims),
            nn.ReLU(inplace=True),
        )

        self.bev_proj = nn.Sequential(
            nn.Linear(mc.bev_embed_dims, mc.embed_dims),
            nn.ReLU(inplace=True),
        )

        # 4. Instance Bank
        self.instance_bank = InstanceBank(
            num_query=mc.num_query,
            embed_dims=mc.embed_dims,
            anchor_dim=mc.anchor_dim,
        )

        # 5. Detection Decoder
        self.decoder = DetectionDecoder(
            embed_dims=mc.embed_dims,
            num_layers=mc.num_decoder_layers,
            num_heads=mc.num_heads,
            num_points=mc.num_points,
            anchor_dim=mc.anchor_dim,
            num_cls=mc.num_cls,
            num_occupancy=mc.num_occupancy,
            num_fuzzy=mc.num_fuzzy,
            coord_dim=mc.coord_dim,
            num_reg_fcs=mc.num_reg_fcs,
        )

        # 6. Loss
        self.loss_fn = ParkingSpotLoss(cfg)

        # Inference
        self.score_threshold = mc.score_threshold
        self.num_output = mc.num_output
        self.bev_range = mc.bev_range

    def extract_features(self, imgs):
        """Extract BEV features from surround-view images.

        Args:
            imgs: [B, num_cams, 3, H, W]

        Returns:
            bev_feat: [B, bev_h*bev_w, embed_dims]
        """
        B, C, _, H, W = imgs.shape

        x = imgs.reshape(B * C, 3, H, W)
        mlvl_feats = self.backbone(x)

        fpn_feat = self.neck(mlvl_feats)

        _, C_feat, H_f, W_f = fpn_feat.shape
        fpn_flat = fpn_feat.flatten(2).permute(0, 2, 1)
        fpn_proj = self.feat_proj(fpn_flat)

        fpn_proj = fpn_proj.reshape(B, C, H_f * W_f, -1)
        fpn_proj = fpn_proj.mean(dim=1)

        bev_queries = self.bev_encoder.bev_embedding.weight.unsqueeze(0).expand(B, -1, -1)
        reference_points = self._generate_bev_reference_points(
            B, self.bev_encoder.bev_h, self.bev_encoder.bev_w, imgs.device
        )

        bev_feat = self.bev_encoder([fpn_proj], bev_queries, reference_points)

        bev_flat = bev_feat.flatten(2).permute(0, 2, 1)
        bev_flat = self.bev_proj(bev_flat)

        return bev_flat

    def _generate_bev_reference_points(self, B, bev_h, bev_w, device):
        y_coords = torch.linspace(0.5 / bev_h, 1 - 0.5 / bev_h, bev_h, device=device)
        x_coords = torch.linspace(0.5 / bev_w, 1 - 0.5 / bev_w, bev_w, device=device)
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
        ref_points = torch.stack([x_grid, y_grid], dim=-1).reshape(-1, 2)
        return ref_points.unsqueeze(0).expand(B, -1, -1)

    def forward_train(self, imgs, intrinsic, extrinsic, gt_targets):
        """Training forward pass.

        Returns:
            Dict of losses.
        """
        B = imgs.shape[0]

        bev_feat = self.extract_features(imgs)
        query, anchor = self.instance_bank(B)
        query = query.to(imgs.device)
        anchor = anchor.to(imgs.device)

        bev_shape = (self.cfg.model.bev_h, self.cfg.model.bev_w)
        outputs, final_query = self.decoder(query, anchor, bev_feat, bev_shape)

        losses = self.loss_fn(outputs, gt_targets)
        return losses

    @torch.no_grad()
    def inference(self, imgs, intrinsic, extrinsic):
        """Inference forward pass.

        Returns:
            Dict with stacked outputs:
                cls_logits: [4, B, 64, 3]
                occ_logits: [4, B, 64, 2]
                fuzzy_logits: [4, B, 64, 2]
                coords: [4, B, 64, 8]
        """
        B = imgs.shape[0]
        device = imgs.device

        bev_feat = self.extract_features(imgs)
        query, anchor = self.instance_bank(B)
        query = query.to(device)
        anchor = anchor.to(device)

        bev_shape = (self.cfg.model.bev_h, self.cfg.model.bev_w)
        outputs, final_query = self.decoder(query, anchor, bev_feat, bev_shape)

        return outputs

    def forward(self, imgs, intrinsic, extrinsic, gt_targets=None):
        if gt_targets is not None:
            return self.forward_train(imgs, intrinsic, extrinsic, gt_targets)
        return self.inference(imgs, intrinsic, extrinsic)
