"""Calibrate layer: metrics, strata, sampling, and calibration pipeline."""

from .calibration import (
    CALIBRATORS,
    LinearModel,
    MultiplicativeModel,
    apply_calibration,
    fit_calibration,
    load_calibration,
    save_calibration,
)
from .metrics import kendall, mape, spearman
from .sampler import stratified_sample
from .strata import assign_stratum, frame_bucket, res_bucket

__all__ = [
    "CALIBRATORS",
    "LinearModel",
    "MultiplicativeModel",
    "apply_calibration",
    "assign_stratum",
    "fit_calibration",
    "frame_bucket",
    "kendall",
    "load_calibration",
    "mape",
    "res_bucket",
    "save_calibration",
    "spearman",
    "stratified_sample",
]
