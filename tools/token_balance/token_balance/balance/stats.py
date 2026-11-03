"""Statistics, integrity checks and plan comparison."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple, Union

from ..models import BalancePlan, EstimateRecord


def plan_stats(plan: BalancePlan) -> dict:
    """Compute comprehensive statistics for a balance plan."""
    ws = plan.world_size
    as_ = plan.accum_steps
    total_slots = ws * as_
    num_samples = len(plan.rows)

    rank_totals = [0.0] * ws
    rank_counts = [0] * ws
    slot_totals = [[0.0] * as_ for _ in range(ws)]
    slot_counts = [[0] * as_ for _ in range(ws)]

    for row in plan.rows:
        rank_totals[row.dp_rank] += row.tokens
        rank_counts[row.dp_rank] += 1
        slot_totals[row.dp_rank][row.accum_step] += row.tokens
        slot_counts[row.dp_rank][row.accum_step] += 1

    all_totals = [float(t) for t in rank_totals]
    mean = sum(all_totals) / ws if ws > 0 else 0.0
    variance = sum((t - mean) ** 2 for t in all_totals) / ws if ws > 0 else 0.0
    std = math.sqrt(variance)
    cov = std / mean if mean != 0 else 0.0
    max_val = max(all_totals) if all_totals else 0.0
    min_val = min(all_totals) if all_totals else 0.0
    max_mean_ratio = max_val / mean if mean != 0 else 0.0

    per_rank = []
    for r in range(ws):
        per_rank.append({
            "dp_rank": r,
            "total": rank_totals[r],
            "num_samples": rank_counts[r],
            "steps": [slot_totals[r][s] for s in range(as_)],
        })

    per_slot = []
    for r in range(ws):
        for s in range(as_):
            slot_id = r * as_ + s
            per_slot.append({
                "slot": slot_id,
                "dp_rank": r,
                "accum_step": s,
                "total": slot_totals[r][s],
                "num_samples": slot_counts[r][s],
            })

    return {
        "world_size": ws,
        "accum_steps": as_,
        "mode": plan.mode,
        "num_samples": num_samples,
        "mean": mean,
        "max": max_val,
        "min": min_val,
        "variance": variance,
        "std": std,
        "cov": cov,
        "max_mean_ratio": max_mean_ratio,
        "per_rank": per_rank,
        "per_slot": per_slot,
    }


def assignment_map(plan: BalancePlan) -> Dict[str, Tuple[int, int]]:
    """Map sample_id -> (dp_rank, accum_step)."""
    return {row.sample_id: (row.dp_rank, row.accum_step) for row in plan.rows}


def verify_plan_integrity(
    records_or_ids: Union[Iterable[str], Iterable[EstimateRecord]],
    plan: BalancePlan,
) -> dict:
    """Verify plan completeness and validity."""
    expected_ids: list[str] = []
    for item in records_or_ids:
        if isinstance(item, str):
            expected_ids.append(item)
        else:
            expected_ids.append(item.sample_id)

    expected_set = set(expected_ids)
    num_expected = len(expected_ids)

    plan_ids = [row.sample_id for row in plan.rows]
    num_in_plan = len(plan_ids)
    plan_set = set(plan_ids)

    seen: dict[str, int] = {}
    duplicates: list[str] = []
    for sid in plan_ids:
        if sid in seen:
            if seen[sid] == 1:
                duplicates.append(sid)
            seen[sid] += 1
        else:
            seen[sid] = 1

    missing = sorted(expected_set - plan_set)
    unknown = sorted(plan_set - expected_set)

    ws = plan.world_size
    as_ = plan.accum_steps
    out_of_range: list[str] = []
    for row in plan.rows:
        expected_slot = row.dp_rank * as_ + row.accum_step
        if (row.dp_rank < 0 or row.dp_rank >= ws
                or row.accum_step < 0 or row.accum_step >= as_
                or row.slot != expected_slot):
            out_of_range.append(row.sample_id)

    ok = (
        num_expected == num_in_plan
        and len(missing) == 0
        and len(duplicates) == 0
        and len(unknown) == 0
        and len(out_of_range) == 0
    )

    return {
        "num_samples_expected": num_expected,
        "num_samples_in_plan": num_in_plan,
        "missing": missing,
        "duplicate": duplicates,
        "unknown": unknown,
        "out_of_range": out_of_range,
        "ok": ok,
    }


def compare_plans(candidate: BalancePlan, baseline: BalancePlan) -> dict:
    """Compare candidate plan against baseline on cov and max_mean_ratio."""
    c_stats = plan_stats(candidate)
    b_stats = plan_stats(baseline)

    cov_c = c_stats["cov"]
    cov_b = b_stats["cov"]
    mmr_c = c_stats["max_mean_ratio"]
    mmr_b = b_stats["max_mean_ratio"]

    if cov_b == 0:
        reduction = 0.0
    else:
        reduction = 1.0 - cov_c / cov_b

    return {
        "cov_candidate": cov_c,
        "cov_baseline": cov_b,
        "max_mean_ratio_candidate": mmr_c,
        "max_mean_ratio_baseline": mmr_b,
        "cov_reduction_ratio": reduction,
        "improved": cov_c < cov_b,
    }
