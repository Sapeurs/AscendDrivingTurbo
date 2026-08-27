"""
Deformable Feature Aggregation for 3D KeyPoints.

Projects 3D anchor keypoints to 2D camera image planes, samples features
via grid_sample, and fuses multi-camera information with learned attention weights.

Output: [B, N, embed_dims*2] (with cat residual) for subsequent FFN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeformableFeatureAggregation(nn.Module):
    """Multi-camera deformable feature aggregation.

    Steps:
    1. Generate 3D keypoints from anchors (num_pts=1: just the anchor itself)
    2. Project 3D → 2D on each camera via projection matrix
    3. Encode camera intrinsics via camera_encoder
    4. Compute per-camera attention weights
    5. grid_sample features from each camera
    6. Weighted fusion across cameras and keypoints
    7. Output projection + cat residual

    Args:
        embed_dims: Feature dimension (128).
        num_groups: Number of attention groups (8).
        num_cams: Number of cameras (3).
        num_pts: Number of keypoints per anchor (1).
        img_h: Input image height (512).
        img_w: Input image width (1024).
    """

    def __init__(self, embed_dims=128, num_groups=8, num_cams=3, num_pts=1,
                 img_h=512, img_w=1024):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.num_cams = num_cams
        self.num_pts = num_pts
        self.group_dims = embed_dims // num_groups  # 128 / 8 = 16
        self.img_h = img_h
        self.img_w = img_w

        # Keypoint generator: learned offset from anchor based on feature
        self.kps_fc = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, 3 * num_pts),
        )

        # Camera encoder: encodes projection matrix into camera embedding
        self.camera_encoder = nn.Sequential(
            nn.Linear(12, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
        )

        # Attention weight FC: produces per-camera, per-group weights
        self.weights_fc = nn.Linear(embed_dims, num_groups * 1 * num_pts)

        # Output projection
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, instance_feature, anchor, anchor_embed, feature_maps,
                projection_mat):
        """Aggregate features from multi-camera images.

        Args:
            instance_feature: [B, N, 128]
            anchor: [B, N, 3]
            anchor_embed: [B, N, 128]
            feature_maps: [B*num_cams, 128, H_feat, W_feat]
            projection_mat: [B, num_cams, 3, 4]

        Returns:
            output: [B, N, 256] (embed_dims * 2 due to cat residual)
        """
        B, N, _ = anchor.shape
        num_cams = self.num_cams
        H_feat, W_feat = feature_maps.shape[2], feature_maps.shape[3]

        # Step 1: Generate 3D keypoints
        offset = self.kps_fc(instance_feature)          # [B, N, 3*num_pts]
        offset = offset.reshape(B, N, self.num_pts, 3)  # [B, N, P, 3]
        key_points = anchor.unsqueeze(2) + offset        # [B, N, P, 3]

        # Step 2: 3D → 2D projection
        pts_h = torch.cat([
            key_points,
            torch.ones(B, N, self.num_pts, 1, device=anchor.device)
        ], dim=-1)                                        # [B, N, P, 4]

        # proj_mat: [B, num_cams, 3, 4]
        # Reshape for matmul: [B, C, 1, 1, 3, 4] × [B, 1, N, P, 4, 1]
        pts_h_exp = pts_h.unsqueeze(1).unsqueeze(-1)      # [B, 1, N, P, 4, 1]
        proj_exp = projection_mat.unsqueeze(2).unsqueeze(3)  # [B, C, 1, 1, 3, 4]
        pts_2d_h = torch.matmul(proj_exp, pts_h_exp)      # [B, C, N, P, 3, 1]
        pts_2d_h = pts_2d_h.squeeze(-1)                    # [B, C, N, P, 3]

        # Normalize by z
        z = pts_2d_h[..., 2:3].clamp(min=1e-5)
        pts_2d = pts_2d_h[..., :2] / z                    # [B, C, N, P, 2]

        # Normalize to [-1, 1] for grid_sample
        pts_2d[..., 0] = pts_2d[..., 0] / (self.img_w - 1) * 2 - 1
        pts_2d[..., 1] = pts_2d[..., 1] / (self.img_h - 1) * 2 - 1
        pts_2d = pts_2d.clamp(-1, 1)                       # [B, C, N, P, 2]

        # Step 3: Camera encoder
        cam_flat = projection_mat[:, :, :3].reshape(B, num_cams, 12)
        camera_embed = self.camera_encoder(cam_flat)       # [B, C, 128]

        # Step 4: Attention weights
        feat = instance_feature + anchor_embed              # [B, N, 128]
        feat_cam = feat.unsqueeze(2) + camera_embed.unsqueeze(1)  # [B, N, C, 128]
        weights = self.weights_fc(feat_cam)                 # [B, N, C, G*L*P]
        weights = weights.reshape(B, N, num_cams, 1, self.num_pts, self.num_groups)
        weights = weights.softmax(dim=4)                    # softmax over pts dim

        # Step 5: Grid sample from each camera
        # Reshape pts_2d for grid_sample: [B*C, N, P, 2]
        pts_2d_gs = pts_2d.permute(0, 1, 2, 3, 4)          # [B, C, N, P, 2]
        pts_2d_gs = pts_2d_gs.reshape(B * num_cams, N, self.num_pts, 2)

        # grid_sample: feature_maps [B*C, 128, H_feat, W_feat]
        sampled = F.grid_sample(
            feature_maps, pts_2d_gs, mode='bilinear',
            padding_mode='zeros', align_corners=True
        )  # [B*C, 128, N, P]

        # Reshape: [B, C, 128, N, P]
        sampled = sampled.reshape(B, num_cams, self.embed_dims, N, self.num_pts)

        # Reshape into groups: [B, C, G, group_dims, N, P]
        sampled = sampled.reshape(
            B, num_cams, self.num_groups, self.group_dims, N, self.num_pts
        )

        # Step 6: Weighted fusion
        # weights: [B, N, C, 1, P, G] → [B, C, G, 1, P, N] for broadcasting
        weights = weights.permute(0, 2, 5, 3, 4, 1)        # [B, C, G, 1, P, N]

        # Multiply and sum over camera and pts dimensions
        fused = (sampled * weights).sum(dim=1).sum(dim=4)  # [B, G, group_dims, N]
        fused = fused.permute(0, 3, 1, 2)                   # [B, N, G, group_dims]
        fused = fused.reshape(B, N, self.embed_dims)         # [B, N, 128]

        # Step 7: Output projection + cat residual
        output = self.output_proj(fused)                     # [B, N, 128]
        output = torch.cat([output, instance_feature], dim=-1)  # [B, N, 256]

        return output
