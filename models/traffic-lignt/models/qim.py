"""
Query Interaction Module (QIM) for temporal tracking.

Caches current-frame detection results and provides them as track queries
for the next frame, enabling temporal consistency across frames.
"""

import torch
import torch.nn as nn


class QueryInteractionModule(nn.Module):
    """Manages temporal track queries for cross-frame tracking.

    After each frame's detection, the top-K results (by classification score)
    are cached. In the next frame, these cached results serve as track queries
    that provide spatial and semantic priors.

    Args:
        num_temp_instances: Number of track queries to maintain (32).
        embed_dims: Feature dimension (128).
    """

    def __init__(self, num_temp_instances=32, embed_dims=128):
        super().__init__()
        self.num_temp = num_temp_instances
        self.embed_dims = embed_dims

        # Buffers for track queries (initialized to zeros)
        self.register_buffer(
            "track_anchor", torch.zeros(1, num_temp_instances, 3)
        )
        self.register_buffer(
            "track_feature", torch.zeros(1, num_temp_instances, embed_dims)
        )
        self._initialized = False

    def update(self, det_anchor, det_feature, cls_scores):
        """Cache top-K detection results for next frame.

        Args:
            det_anchor:  [B, N, 3]  — refined anchor positions
            det_feature: [B, N, 128] — instance features
            cls_scores:  [B, N, C]  — classification logits
        """
        # Score = max class probability
        scores = cls_scores.softmax(dim=-1).max(dim=-1).values  # [B, N]

        # Select top-K by score
        K = min(self.num_temp, scores.shape[1])
        _, topk_idx = scores.topk(K, dim=1)  # [B, K]

        # Gather top-K anchors and features
        topk_anchor = torch.gather(
            det_anchor, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 3)
        )
        topk_feature = torch.gather(
            det_feature, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.embed_dims)
        )

        # Pad if K < num_temp
        if K < self.num_temp:
            pad_a = torch.zeros(
                det_anchor.shape[0], self.num_temp - K, 3,
                device=det_anchor.device
            )
            pad_f = torch.zeros(
                det_anchor.shape[0], self.num_temp - K, self.embed_dims,
                device=det_anchor.device
            )
            topk_anchor = torch.cat([topk_anchor, pad_a], dim=1)
            topk_feature = torch.cat([topk_feature, pad_f], dim=1)

        self.track_anchor = topk_anchor.detach()
        self.track_feature = topk_feature.detach()
        self._initialized = True

    def get_track_queries(self, batch_size):
        """Return track queries for the current frame.

        Returns:
            track_anchor:  [B, 32, 3]
            track_feature: [B, 32, 128]
            Returns zeros if no prior frame exists.
        """
        ta = self.track_anchor.expand(batch_size, -1, -1)
        tf = self.track_feature.expand(batch_size, -1, -1)
        return ta.clone(), tf.clone()

    def reset(self):
        """Reset track queries to zeros (for new video sequences)."""
        self.track_anchor.zero_()
        self.track_feature.zero_()
        self._initialized = False
