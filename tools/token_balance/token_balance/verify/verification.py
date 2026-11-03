"""Plan completeness checks and before/after metrics for the verify mode."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..balance.baseline import random_plan
from ..balance.stats import compare_plans, plan_stats, verify_plan_integrity
from ..calibrate.metrics import kendall, mape, spearman
from ..models import BalancePlan, EstimateRecord

REFERENCE_COV = 0.05


def truth_metrics(records: Sequence[EstimateRecord]) -> Dict[str, Any]:
    with_truth = [r for r in records if r.tokens_real is not None]
    result: Dict[str, Any] = {"num_with_truth": len(with_truth)}
    if not with_truth:
        result.update({"proxy": None, "calibrated": None})
        return result
    real = [float(r.tokens_real) for r in with_truth]
    proxy = [float(r.tokens_proxy) for r in with_truth]
    result["proxy"] = {
        "spearman": spearman(proxy, real),
        "kendall": kendall(proxy, real),
        "mape": mape(real, proxy),
    }
    calibrated = [
        float(r.tokens_calibrated)
        for r in with_truth
        if r.tokens_calibrated is not None
    ]
    if len(calibrated) == len(with_truth):
        result["calibrated"] = {
            "spearman": spearman(calibrated, real),
            "kendall": kendall(calibrated, real),
            "mape": mape(real, calibrated),
        }
    else:
        result["calibrated"] = None
    return result


def evaluate(
    records: Sequence[EstimateRecord],
    plan: BalancePlan,
    calibration: Optional[Dict[str, Any]] = None,
    baseline_seeds: int = 3,
    baseline_seed: int = 0,
) -> Dict[str, Any]:
    integrity = verify_plan_integrity(records, plan)
    stats_plan = plan_stats(plan)
    baselines: List[Dict[str, Any]] = []
    baseline_plans: List[BalancePlan] = []
    for offset in range(max(1, baseline_seeds)):
        candidate = random_plan(
            records, plan.world_size, plan.accum_steps, baseline_seed + offset
        )
        baseline_plans.append(candidate)
        baselines.append(plan_stats(candidate))
    best_index = min(
        range(len(baselines)), key=lambda i: baselines[i].get("cov", 0.0)
    )
    best_baseline = baselines[best_index]
    comparison = compare_plans(plan, baseline_plans[best_index])
    truth = truth_metrics(records)
    mean_cov = sum(item["cov"] for item in baselines) / len(baselines)
    mean_ratio = (
        sum(item["max_mean_ratio"] for item in baselines) / len(baselines)
    )
    baseline_mean = {
        "mean": sum(item["mean"] for item in baselines) / len(baselines),
        "max": sum(item["max"] for item in baselines) / len(baselines),
        "variance": sum(item["variance"] for item in baselines) / len(baselines),
        "cov": mean_cov,
        "max_mean_ratio": mean_ratio,
        "cov_reduction_ratio": (
            0.0 if mean_cov == 0 else 1.0 - stats_plan["cov"] / mean_cov
        ),
    }

    cov_ok = stats_plan["cov"] <= mean_cov + 1e-12
    ratio_ok = stats_plan["max_mean_ratio"] <= mean_ratio + 1e-12
    passed = bool(integrity["ok"] and cov_ok and ratio_ok)
    warnings: List[str] = []
    if not integrity["ok"]:
        warnings.append("plan integrity check failed")
    if not cov_ok:
        warnings.append("plan CoV is worse than the mean random baseline")
    if not ratio_ok:
        warnings.append("plan max/mean ratio is worse than the mean random baseline")
    if stats_plan["cov"] > REFERENCE_COV:
        warnings.append(
            f"plan CoV {stats_plan['cov']:.4f} exceeds reference {REFERENCE_COV} "
            "(reference only, dataset dependent)"
        )

    total_cost = sum(float(r.cost) for r in records)
    bad_records = [r for r in records if r.is_bad]
    bad_modalities: Dict[str, int] = {}
    for record in bad_records:
        bad_modalities[record.modality] = bad_modalities.get(record.modality, 0) + 1
    bad_cost = sum(float(r.cost) for r in bad_records)
    bad_group = {
        "count": len(bad_records),
        "token_share": (bad_cost / total_cost) if total_cost > 0 else 0.0,
        "total_tokens": bad_cost,
        "modalities": bad_modalities,
    }

    return {
        "passed": passed,
        "bad_samples": bad_group,
        "warnings": warnings,
        "integrity": integrity,
        "plan": stats_plan,
        "baselines": baselines,
        "best_baseline": best_baseline,
        "baseline_mean": baseline_mean,
        "comparison": comparison,
        "truth": truth,
        "calibration_model": (calibration or {}).get("model"),
        "calibration_global": (calibration or {}).get("global"),
    }


__all__ = ["evaluate", "truth_metrics", "REFERENCE_COV"]