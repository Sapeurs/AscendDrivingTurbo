"""Rule-based reward / scoring for trajectory selection and evaluation."""

from .config import deep_merge, load_spec
from .context import SceneContext
from .geometry import point_to_obb_dist, point_to_polyline_dist, point_to_segment_dist
from .reward import RewardScorer
from .terms import TERM_REGISTRY, RewardTerm, register

__all__ = [
    "RewardScorer",
    "SceneContext",
    "TERM_REGISTRY",
    "RewardTerm",
    "register",
    "load_spec",
    "deep_merge",
    "point_to_obb_dist",
    "point_to_polyline_dist",
    "point_to_segment_dist",
]
