"""Markdown rendering for the verify mode."""

from __future__ import annotations

from typing import Any, Dict, List


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(result: Dict[str, Any], meta: Dict[str, Any]) -> str:
    plan = result["plan"]
    best = result.get("baseline_mean", result["best_baseline"])
    comparison = {
        "cov_reduction_ratio": result["baseline_mean"]["cov_reduction_ratio"]
    }
    integrity = result["integrity"]
    truth = result["truth"]
    lines: List[str] = []
    lines.append("# Offline token balance report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| item | value |")
    lines.append("| --- | --- |")
    lines.append(f"| dataset | {meta.get('dataset', '-')} |")
    lines.append(f"| num_samples | {plan['num_samples']} |")
    lines.append(f"| world_size (DP) | {plan['world_size']} |")
    lines.append(f"| accum_steps | {plan['accum_steps']} |")
    lines.append(f"| balance mode | {plan['mode']} |")
    lines.append(f"| verification | {'PASS' if result['passed'] else 'FAIL'} |")
    lines.append("")
    lines.append("## Balance quality")
    lines.append("")
    lines.append("| metric | LPT plan | random baseline (mean) |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| mean rank tokens | {_fmt(plan['mean'], 2)} | {_fmt(best['mean'], 2)} |")
    lines.append(f"| max rank tokens | {_fmt(plan['max'], 2)} | {_fmt(best['max'], 2)} |")
    lines.append(f"| variance | {_fmt(plan['variance'], 2)} | {_fmt(best['variance'], 2)} |")
    lines.append(f"| CoV | {_fmt(plan['cov'])} | {_fmt(best['cov'])} |")
    lines.append(
        f"| max/mean | {_fmt(plan['max_mean_ratio'])} | {_fmt(best['max_mean_ratio'])} |"
    )
    lines.append(
        f"| CoV reduction vs random | {_fmt(comparison['cov_reduction_ratio'])} | - |"
    )
    lines.append("")
    lines.append("### Per-rank totals")
    lines.append("")
    header = "| dp_rank | total tokens | samples | " + " | ".join(
        f"step {i}" for i in range(plan["accum_steps"])
    ) + " |"
    lines.append(header)
    lines.append("|" + " --- |" * (3 + plan["accum_steps"]))
    for entry in plan["per_rank"]:
        steps = " | ".join(_fmt(v, 2) for v in entry["steps"])
        lines.append(
            f"| {entry['dp_rank']} | {_fmt(entry['total'], 2)} | "
            f"{entry['num_samples']} | {steps} |"
        )
    lines.append("")
    lines.append("### Per-slot totals")
    lines.append("")
    lines.append("| slot | dp_rank | accum_step | total tokens | samples |")
    lines.append("| --- | --- | --- | --- | --- |")
    for entry in plan["per_slot"]:
        lines.append(
            f"| {entry['slot']} | {entry['dp_rank']} | {entry['accum_step']} | "
            f"{_fmt(entry['total'], 2)} | {entry['num_samples']} |"
        )
    lines.append("")
    bad = result.get("bad_samples") or {}
    if bad:
        lines.append("## Bad sample group")
        lines.append("")
        lines.append("| item | value |")
        lines.append("| --- | --- |")
        lines.append(f"| bad samples | {bad.get('count', 0)} |")
        lines.append(f"| bad token share | {_fmt(bad.get('token_share', 0.0))} |")
        lines.append(
            f"| bad tokens | {_fmt(bad.get('total_tokens', 0.0), 2)} |"
        )
        lines.append(f"| modalities | {bad.get('modalities', {})} |")
        lines.append("")
        lines.append(
            "Bad samples use configured default tokens, stay in the plan, and are "
            "reported separately so their impact is visible."
        )
        lines.append("")
    lines.append("## Plan integrity")
    lines.append("")
    lines.append("| check | value |")
    lines.append("| --- | --- |")
    lines.append(f"| expected samples | {integrity['num_samples_expected']} |")
    lines.append(f"| samples in plan | {integrity['num_samples_in_plan']} |")
    lines.append(f"| missing | {len(integrity['missing'])} |")
    lines.append(f"| duplicate | {len(integrity['duplicate'])} |")
    lines.append(f"| unknown | {len(integrity['unknown'])} |")
    lines.append(f"| out of range slot | {len(integrity['out_of_range'])} |")
    lines.append(f"| ok | {integrity['ok']} |")
    lines.append("")
    lines.append("## Cost ranking quality (proxy vs truth)")
    lines.append("")
    if truth.get("num_with_truth"):
        lines.append("| stage | Spearman | Kendall | MAPE |")
        lines.append("| --- | --- | --- | --- |")
        for stage in ("proxy", "calibrated"):
            payload = truth.get(stage)
            if payload is None:
                lines.append(f"| {stage} | - | - | - |")
            else:
                lines.append(
                    f"| {stage} | {_fmt(payload['spearman'])} | "
                    f"{_fmt(payload['kendall'])} | {_fmt(payload['mape'])} |"
                )
        lines.append("")
        lines.append(f"Samples with ground truth: {truth['num_with_truth']}")
    else:
        lines.append("No ground-truth token counts available for this dataset.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "CoV = std(rank_total)/mean(rank_total); max/mean = max(rank_total)/mean(rank_total). "
        "Rank total is the sum over all accum_step slots of a dp_rank."
    )
    lines.append(
        "Reference thresholds (dataset dependent, not hard pass criteria): "
        "CoV < 0.05 and CoV reduction >= 80% versus random shuffling."
    )
    if result.get("calibration_model"):
        lines.append(
            f"Calibration applied: model={result['calibration_model']} "
            f"global={result.get('calibration_global')}"
        )
    if result["warnings"]:
        lines.append("")
        lines.append("### Warnings")
        lines.append("")
        for warning in result["warnings"]:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


__all__ = ["render_report"]