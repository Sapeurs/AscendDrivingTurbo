"""
KeyPoints Decoder for Traffic Light detection.

Implements 4-layer sparse decoding:
  Layer 0 (single-frame): deformable → norm → FFN → norm → refine
  Layers 1-3 (temporal): temp_gnn → gnn → norm → deformable → FFN → norm → refine

After Layer 0, track queries are concatenated (B,64,*) for temporal layers.
Each layer produces a set of predictions (deep supervision).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AsymmetricFFN(nn.Module):
    """Asymmetric Feed-Forward Network.

    Input dim = 2*embed_dims (from cat residual in deformable).
    Output dim = embed_dims.

    pre_norm → FC1(expand) → Act → Dropout → FC2(shrink) → Dropout
    + identity_fc(input)  [skip connection with dim alignment]
    """

    def __init__(self, in_channels=256, hidden_channels=512, embed_dims=128,
                 dropout=0.1):
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_channels)
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_channels, embed_dims)
        self.dropout2 = nn.Dropout(dropout)
        self.identity_fc = nn.Linear(in_channels, embed_dims)

    def forward(self, x):
        identity = self.identity_fc(x)
        out = self.pre_norm(x)
        out = self.act(self.fc1(out))
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.dropout2(out)
        return identity + out


class DecoupledAttention(nn.Module):
    """Multi-head attention with decoupled content and position.

    Q = cat([query, query_pos], dim=-1)  → [B, N, 2*embed_dims]
    K = cat([key, key_pos], dim=-1)      → [B, N, 2*embed_dims]
    V = fc_before(value)                 → [B, N, 2*embed_dims]
    MHA(Q, K, V) → fc_after → residual + query
    """

    def __init__(self, embed_dims=128, num_heads=8):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dim = (2 * embed_dims) // num_heads  # 256 / 8 = 32

        self.attn = nn.MultiheadAttention(
            embed_dim=2 * embed_dims,
            num_heads=num_heads,
            batch_first=True,
        )
        self.fc_before = nn.Linear(embed_dims, 2 * embed_dims)
        self.fc_after = nn.Linear(2 * embed_dims, embed_dims)

    def forward(self, query, key, value, query_pos, key_pos):
        """
        Args:
            query: [B, N_q, 128]  (det_feature)
            key:   [B, N_k, 128]  (det_feature or track_feature)
            value: [B, N_k, 128]
            query_pos: [B, N_q, 128] (anchor_embed for query)
            key_pos:   [B, N_k, 128]
        """
        Q = torch.cat([query, query_pos], dim=-1)      # [B, N_q, 256]
        K = torch.cat([key, key_pos], dim=-1)           # [B, N_k, 256]
        V = self.fc_before(value)                        # [B, N_k, 256]

        out, _ = self.attn(Q, K, V)                      # [B, N_q, 256]
        out = self.fc_after(out)                          # [B, N_q, 128]
        return query + out  # residual


class KeyPointsDecoder(nn.Module):
    """4-layer sparse decoder for traffic light detection.

    Layer 0 (single-frame): deformable → norm → FFN → norm → refine
    Layers 1-3 (temporal): temp_gnn → gnn → norm → deformable → FFN → norm → refine

    Args:
        embed_dims: Feature dimension (128).
        num_decoder: Total decoder layers (4).
        num_single_frame_decoder: Single-frame layers (1).
        num_groups: Attention heads (8).
        num_anchor: Number of queries (32).
    """

    def __init__(self, embed_dims=128, num_decoder=4, num_single_frame_decoder=1,
                 num_groups=8, num_anchor=32, deformable=None, refine=None,
                 anchor_encoder=None):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_decoder = num_decoder
        self.num_single = num_single_frame_decoder

        self.deformable = deformable
        self.refine = refine
        self.anchor_encoder = anchor_encoder

        # Create per-layer modules
        # Layer 0 (single frame): deformable, norm, ffn, norm
        self.norms_0 = nn.ModuleList([
            nn.LayerNorm(embed_dims * 2),  # after deformable (256)
            nn.LayerNorm(embed_dims),       # after ffn (128)
        ])
        self.ffn_0 = AsymmetricFFN(embed_dims * 2, 512, embed_dims)

        # Layers 1-3 (temporal): temp_gnn, gnn, norm, deformable, ffn, norm
        self.temp_gnns = nn.ModuleList()
        self.gnns = nn.ModuleList()
        self.norms_t = nn.ModuleList()
        self.ffns_t = nn.ModuleList()

        for _ in range(num_decoder - num_single_frame_decoder):
            self.temp_gnns.append(DecoupledAttention(embed_dims, num_groups))
            self.gnns.append(DecoupledAttention(embed_dims, num_groups))
            self.norms_t.append(nn.ModuleList([
                nn.LayerNorm(embed_dims),       # after gnn
                nn.LayerNorm(embed_dims * 2),   # after deformable
                nn.LayerNorm(embed_dims),        # after ffn
            ]))
            self.ffns_t.append(AsymmetricFFN(embed_dims * 2, 512, embed_dims))

    def forward(self, instance_feature, anchor, track_anchor, track_feature,
                feature_maps, projection_mat):
        """Run the full decoder.

        Args:
            instance_feature: [B, N, 128]
            anchor: [B, N, 3]
            track_anchor: [B, N, 3]
            track_feature: [B, N, 128]
            feature_maps: [B*C, 128, H, W]
            projection_mat: [B, C, 3, 4]

        Returns:
            all_preds: list of dicts, one per decoder layer
            final_feature: [B, N, 128] (for SparseTLHead)
        """
        N = instance_feature.shape[1]  # num_anchor = 32
        all_preds = []
        feat = instance_feature       # [B, N, 128]
        anc = anchor                   # [B, N, 3]

        for layer_idx in range(self.num_decoder):
            anchor_embed = self.anchor_encoder(anc)

            if layer_idx < self.num_single:
                # ---- Single-frame decoder (only det queries, N=32) ----
                feat = self.deformable(
                    feat, anc, anchor_embed, feature_maps, projection_mat
                )  # [B, N, 256]
                feat = self.norms_0[0](feat)
                feat = self.ffn_0(feat)              # [B, N, 128]
                feat = self.norms_0[1](feat)
            else:
                # ---- Temporal decoder (feat is [B, 2N, 128]) ----
                t_idx = layer_idx - self.num_single
                t_norms = self.norms_t[t_idx]

                # Split det and track queries
                det_feat = feat[:, :N, :]             # [B, N, 128]
                trk_feat = feat[:, N:, :]             # [B, N, 128]
                det_anc = anc[:, :N, :]               # [B, N, 3]
                det_embed = self.anchor_encoder(det_anc)  # [B, N, 128]
                trk_embed = self.anchor_encoder(track_anchor)  # [B, N, 128]

                # Temporal cross-attention: det queries attend to track queries
                det_feat = self.temp_gnns[t_idx](
                    det_feat, trk_feat, trk_feat,
                    det_embed, trk_embed
                )  # [B, N, 128]

                # Self-attention among det queries only
                det_feat = self.gnns[t_idx](
                    det_feat, det_feat, det_feat,
                    det_embed, det_embed
                )  # [B, N, 128]
                det_feat = t_norms[0](det_feat)

                # Recombine: det_feat updated, trk_feat unchanged
                feat = torch.cat([det_feat, trk_feat], dim=1)  # [B, 2N, 128]

                # Deformable + FFN on all queries (both det and track)
                feat = self.deformable(
                    feat, anc, anchor_embed, feature_maps, projection_mat
                )  # [B, 2N, 256]
                feat = t_norms[1](feat)
                feat = self.ffns_t[t_idx](feat)      # [B, 2N, 128]
                feat = t_norms[2](feat)

            # ---- Refine (all queries) ----
            anchor_embed_refine = self.anchor_encoder(anc)
            anc, cls, color, blink, cd_status, cd_ones, cd_tens = \
                self.refine(feat, anc, anchor_embed_refine)

            # Only save det query predictions (first N)
            all_preds.append({
                'positions': anc[:, :N, :],
                'cls': cls[:, :N, :],
                'color': color[:, :N, :],
                'blink': blink[:, :N, :],
                'countdown_status': cd_status[:, :N, :],
                'countdown_ones': cd_ones[:, :N, :],
                'countdown_tens': cd_tens[:, :N, :],
            })

            # After layer 0: concat track queries for temporal layers
            if layer_idx == self.num_single - 1:
                feat = torch.cat([feat, track_feature], dim=1)  # [B, 2N, 128]
                anc = torch.cat([anc, track_anchor], dim=1)     # [B, 2N, 3]

        # Extract only det query features for SparseTLHead
        final_feature = feat[:, :N, :]

        return all_preds, final_feature
