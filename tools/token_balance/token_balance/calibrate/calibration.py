"""Calibration models and fit/apply pipeline."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CalibrationConfig, SamplingConfig
from ..errors import ConfigError
from ..models import EstimateRecord
from ..registry import Registry, is_custom, load_object
from .metrics import mape, spearman, kendall


class MultiplicativeModel:
    """real ≈ k * proxy, least squares through origin."""

    def fit(self, pairs: Sequence[Tuple[float, float]]) -> Dict[str, float]:
        """Fit k = sum(x*y) / sum(x^2) for x=proxy>0, y=real>0."""
        xs = np.array([p[0] for p in pairs], dtype=np.float64)
        ys = np.array([p[1] for p in pairs], dtype=np.float64)
        denom = np.sum(xs ** 2)
        if denom == 0.0:
            raise ConfigError("multiplicative fit: zero denominator (all proxy<=0)")
        k = float(np.sum(xs * ys) / denom)
        return {"k": k}

    def apply(self, x: float, params: Dict[str, float]) -> float:
        return float(params["k"] * x)


class LinearModel:
    """real ≈ a * proxy + b via polyfit degree 1."""

    def fit(self, pairs: Sequence[Tuple[float, float]]) -> Dict[str, float]:
        xs = np.array([p[0] for p in pairs], dtype=np.float64)
        ys = np.array([p[1] for p in pairs], dtype=np.float64)
        if len(xs) < 2 or np.std(xs) == 0.0:
            return {"a": 0.0, "b": float(np.mean(ys))}
        coeffs = np.polyfit(xs, ys, 1)
        return {"a": float(coeffs[0]), "b": float(coeffs[1])}

    def apply(self, x: float, params: Dict[str, float]) -> float:
        return float(params["a"] * x + params["b"])


CALIBRATORS: Registry = Registry("calibration_model")
CALIBRATORS.add("multiplicative", MultiplicativeModel)
CALIBRATORS.add("linear", LinearModel)


def _resolve_model(cfg: CalibrationConfig) -> Any:
    """Resolve model from config: built-in name or custom:module:fn."""
    if is_custom(cfg.model):
        factory = load_object(cfg.model)
        return factory(cfg)
    cls = CALIBRATORS.get(cfg.model)
    return cls()


def _compute_metrics(
    proxy_vals: Sequence[float],
    real_vals: Sequence[float],
    pred_vals: Sequence[float],
) -> Dict[str, Any]:
    before_spearman = spearman(proxy_vals, real_vals)
    before_kendall = kendall(proxy_vals, real_vals)
    before_mape = mape(real_vals, proxy_vals)
    after_spearman = spearman(pred_vals, real_vals)
    after_kendall = kendall(pred_vals, real_vals)
    after_mape = mape(real_vals, pred_vals)
    return {
        "before": {
            "spearman": before_spearman,
            "kendall": before_kendall,
            "mape": before_mape,
        },
        "after": {
            "spearman": after_spearman,
            "kendall": after_kendall,
            "mape": after_mape,
        },
    }


def fit_calibration(
    records: List[EstimateRecord],
    cfg: CalibrationConfig,
    sampling_cfg: SamplingConfig,
) -> Dict[str, Any]:
    """Fit calibration model and return JSON-serializable payload."""
    usable = [r for r in records if r.tokens_proxy > 0 and r.tokens_real is not None and r.tokens_real > 0]
    if not usable:
        raise ConfigError("fit_calibration: no usable records (proxy>0 and real>0)")

    model = _resolve_model(cfg)

    global_pairs = [(float(r.tokens_proxy), float(r.tokens_real)) for r in usable]
    global_params = model.fit(global_pairs)

    strata_groups: Dict[str, List[EstimateRecord]] = {}
    for r in usable:
        strata_groups.setdefault(r.stratum, []).append(r)

    strata_params: Dict[str, Dict[str, float]] = {}
    per_stratum_counts: Dict[str, int] = {}
    for stratum, group in strata_groups.items():
        per_stratum_counts[stratum] = len(group)
        if len(group) >= sampling_cfg.min_samples_per_stratum:
            pairs = [(float(r.tokens_proxy), float(r.tokens_real)) for r in group]
            strata_params[stratum] = model.fit(pairs)

    proxy_vals = [float(r.tokens_proxy) for r in usable]
    real_vals = [float(r.tokens_real) for r in usable]
    pred_vals_before = [float(r.tokens_proxy) for r in usable]

    pred_vals_after = []
    for r in usable:
        params = strata_params.get(r.stratum, global_params)
        val = model.apply(float(r.tokens_proxy), params)
        pred_vals_after.append(max(0.0, val))

    metrics = _compute_metrics(proxy_vals, real_vals, pred_vals_after)

    payload = {
        "version": 1,
        "model": cfg.model,
        "global": global_params,
        "strata": strata_params,
        "metrics": metrics,
        "counts": {
            "total": len(usable),
            "global": len(usable),
            "per_stratum": per_stratum_counts,
        },
        "fallback_global": cfg.fallback_global,
    }
    return payload


def apply_calibration(
    records: List[EstimateRecord],
    payload: Dict[str, Any],
) -> List[EstimateRecord]:
    """Apply calibration to records, returning NEW records with tokens_calibrated set."""
    model_name = payload["model"]
    model = _resolve_model_from_payload(model_name)
    global_params = payload.get("global", {})
    strata_params = payload.get("strata", {})
    fallback_global = payload.get("fallback_global", True)

    result: List[EstimateRecord] = []
    for r in records:
        if r.tokens_proxy <= 0:
            new_r = dataclasses.replace(r, tokens_calibrated=None)
        else:
            params = strata_params.get(r.stratum)
            if params is None:
                if fallback_global and global_params:
                    params = global_params
                else:
                    new_r = dataclasses.replace(r, tokens_calibrated=None)
                    result.append(new_r)
                    continue
            val = model.apply(float(r.tokens_proxy), params)
            new_r = dataclasses.replace(r, tokens_calibrated=max(0.0, val))
        result.append(new_r)
    return result


def _resolve_model_from_payload(model_name: str) -> Any:
    """Resolve model from payload model name."""
    if is_custom(model_name):
        factory = load_object(model_name)
        return factory(CalibrationConfig(model=model_name))
    cls = CALIBRATORS.get(model_name)
    return cls()


def save_calibration(payload: Dict[str, Any], path: str) -> None:
    """Save calibration payload to JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)


def load_calibration(path: str) -> Dict[str, Any]:
    """Load calibration payload from JSON file."""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"calibration file not found: {path}")
    try:
        with open(p) as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise ConfigError(f"invalid calibration file: {e}") from e
    if not isinstance(payload, dict):
        raise ConfigError("calibration file must contain a JSON object")
    if payload.get("version") != 1:
        raise ConfigError(f"unsupported calibration version: {payload.get('version')}")
    return payload
