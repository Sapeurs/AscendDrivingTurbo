"""Command line entry point: diagnose / estimate / calibrate / plan / verify."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .balance.baseline import random_plan
from .balance.lpt import allocate, allocate_streaming
from .balance.stats import compare_plans, plan_stats
from .calibrate.calibration import (
    apply_calibration,
    fit_calibration,
    load_calibration,
    save_calibration,
)
from .calibrate.sampler import stratified_sample
from .calibrate.strata import assign_stratum
from .config import Config, load_config
from .data.diagnose import diagnose_dataset, render_diagnose_text
from .data.reader import load_samples
from .errors import ConfigError, TokenBalanceError, VerifyError
from .estimate.proxy import estimate_sample, get_estimator
from .estimate.truth import extract_truth, get_truth_extractor
from .io_utils import (
    read_estimates,
    read_json,
    read_plan,
    write_estimates,
    write_json,
    write_plan,
)
from .media.loader import probe_samples
from .models import BalancePlan, EstimateRecord, PlanRow
from .registry import is_custom, load_object
from .verify.report import render_report
from .verify.verification import evaluate

LOGGER = logging.getLogger("token_balance")

PER_SAMPLE_FILE = "per_sample.parquet"
PLAN_FILE = "balance_plan.parquet"
STATS_FILE = "balance_stats.json"
DIAGNOSE_FILE = "diagnose_report.json"
DEFAULT_CALIBRATION_FILE = "calibration.json"
DEFAULT_REPORT_FILE = "report.md"


def _out_dir(args: argparse.Namespace) -> Path:
    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _calibration_path(cfg: Config, args: argparse.Namespace, out_dir: Path) -> Path:
    if args.calibration:
        return Path(args.calibration)
    configured = Path(cfg.calibration.output)
    if configured.is_absolute():
        return configured
    return out_dir / configured


def _report_path(cfg: Config, out_dir: Path) -> Path:
    configured = Path(cfg.report.output)
    if configured.is_absolute():
        return configured
    return out_dir / configured


def estimate_records(cfg: Config, strict_media: bool = False) -> List[EstimateRecord]:
    samples = load_samples(cfg)
    failures = probe_samples(samples, cfg.data.media, strict=strict_media)
    if failures:
        LOGGER.warning(
            "media probe failed for %d media item(s); default tokens and is_bad=True used",
            failures,
        )
    estimator = get_estimator(cfg.proxy)
    extractor = get_truth_extractor("metadata", cfg.processor)
    builder = None
    if is_custom(cfg.sampling.builder):
        builder = load_object(cfg.sampling.builder)
    records: List[EstimateRecord] = []
    for sample in samples:
        stratum = (
            builder(sample, cfg.sampling)
            if builder is not None
            else assign_stratum(sample, cfg.sampling)
        )
        record = estimate_sample(sample, cfg.proxy, stratum)
        if record.is_bad:
            LOGGER.debug("bad sample %s: %s", record.sample_id, record.error)
        truth = extract_truth(sample, extractor)
        if truth is not None:
            record.tokens_real = truth
        records.append(record)
    return records


def _apply_calibration_if_present(
    records: Sequence[EstimateRecord], cfg: Config, args: argparse.Namespace, out_dir: Path
) -> Tuple[List[EstimateRecord], Optional[Dict[str, Any]]]:
    path = _calibration_path(cfg, args, out_dir)
    if not path.is_file():
        return list(records), None
    payload = load_calibration(path)
    LOGGER.info("applying calibration from %s", path)
    return apply_calibration(records, payload), payload


def run_diagnose(cfg: Config, args: argparse.Namespace) -> int:
    out_dir = _out_dir(args)
    result = diagnose_dataset(cfg)
    write_json(out_dir / DIAGNOSE_FILE, result)
    print(render_diagnose_text(result))
    LOGGER.info("diagnose report written to %s", out_dir / DIAGNOSE_FILE)
    return 0


def run_estimate(cfg: Config, args: argparse.Namespace) -> List[EstimateRecord]:
    out_dir = _out_dir(args)
    records = estimate_records(cfg, strict_media=args.strict_media)
    records, _ = _apply_calibration_if_present(records, cfg, args, out_dir)
    write_estimates(records, out_dir / PER_SAMPLE_FILE)
    LOGGER.info(
        "estimated %d samples -> %s", len(records), out_dir / PER_SAMPLE_FILE
    )
    return records


def run_calibrate(cfg: Config, args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = _out_dir(args)
    sample_path = out_dir / PER_SAMPLE_FILE
    if sample_path.is_file():
        records = read_estimates(sample_path)
    else:
        records = estimate_records(cfg, strict_media=args.strict_media)
    sampling = cfg.sampling
    selected = stratified_sample(records, sampling, require_real=True)
    if not selected:
        raise ConfigError(
            "calibration needs ground-truth token counts (tokens_real); "
            "none found in the dataset. Provide truth via the dataset field or "
            "a custom truth extractor."
        )
    payload = fit_calibration(selected, cfg.calibration, sampling)
    path = _calibration_path(cfg, args, out_dir)
    save_calibration(payload, path)
    logger_metrics = payload.get("metrics", {})
    LOGGER.info(
        "calibration written to %s (samples=%d, before=%s, after=%s)",
        path,
        len(selected),
        logger_metrics.get("before"),
        logger_metrics.get("after"),
    )
    return payload


def _build_plan(cfg: Config, records: Sequence[EstimateRecord]) -> BalancePlan:
    world_size = cfg.balance.world_size
    accum_steps = cfg.balance.accum_steps
    if is_custom(cfg.balance.algorithm):
        factory = load_object(cfg.balance.algorithm)
        balancer = factory(cfg.balance)
        result = balancer.allocate(records, world_size, accum_steps)
        if isinstance(result, BalancePlan):
            return result
        rows = [
            PlanRow(**row) if isinstance(row, dict) else row for row in result
        ]
        return BalancePlan(
            world_size=world_size,
            accum_steps=accum_steps,
            mode=cfg.balance.mode,
            rows=rows,
        )
    if cfg.balance.mode == "streaming":
        return allocate_streaming(records, world_size, accum_steps)
    return allocate(records, world_size, accum_steps)


def run_plan(cfg: Config, args: argparse.Namespace) -> BalancePlan:
    out_dir = _out_dir(args)
    records = estimate_records(cfg, strict_media=args.strict_media)
    records, _ = _apply_calibration_if_present(records, cfg, args, out_dir)
    write_estimates(records, out_dir / PER_SAMPLE_FILE)
    plan = _build_plan(cfg, records)
    write_plan(plan, out_dir / PLAN_FILE)
    stats = plan_stats(plan)
    baselines = [
        plan_stats(
            random_plan(
                records,
                cfg.balance.world_size,
                cfg.balance.accum_steps,
                cfg.balance.seed + offset,
            )
        )
        for offset in range(cfg.balance.baseline_random_plans)
    ]
    best_index = min(range(len(baselines)), key=lambda i: baselines[i]["cov"])
    payload = {
        "plan": stats,
        "baselines": baselines,
        "comparison": compare_plans(
            plan,
            random_plan(
                records,
                cfg.balance.world_size,
                cfg.balance.accum_steps,
                cfg.balance.seed + best_index,
            ),
        ),
    }
    write_json(out_dir / STATS_FILE, payload)
    LOGGER.info(
        "plan written to %s (CoV=%.4f, max/mean=%.4f, random CoV=%.4f)",
        out_dir / PLAN_FILE,
        stats["cov"],
        stats["max_mean_ratio"],
        baselines[best_index]["cov"],
    )
    return plan


def run_verify(cfg: Config, args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = _out_dir(args)
    sample_path = out_dir / PER_SAMPLE_FILE
    plan_path = out_dir / PLAN_FILE
    if not sample_path.is_file():
        raise ConfigError(f"missing {sample_path}; run --mode estimate first")
    if not plan_path.is_file():
        raise ConfigError(f"missing {plan_path}; run --mode plan first")
    records = read_estimates(sample_path)
    plan = read_plan(plan_path, cfg.balance.world_size, cfg.balance.accum_steps)
    stats_path = out_dir / STATS_FILE
    if stats_path.is_file():
        stored = read_json(stats_path)
        plan.mode = stored.get("plan", {}).get("mode", plan.mode)
    calibration = None
    cal_path = _calibration_path(cfg, args, out_dir)
    if cal_path.is_file():
        calibration = load_calibration(cal_path)
    result = evaluate(
        records,
        plan,
        calibration=calibration,
        baseline_seeds=cfg.balance.baseline_random_plans,
        baseline_seed=cfg.balance.seed,
    )
    meta = {
        "dataset": cfg.data.path,
        "world_size": plan.world_size,
        "accum_steps": plan.accum_steps,
        "mode": plan.mode,
    }
    report = render_report(result, meta)
    report_path = _report_path(cfg, out_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    LOGGER.info("verification report written to %s", report_path)
    if not result["passed"]:
        raise VerifyError(
            "verification failed: " + "; ".join(result["warnings"] or ["unknown"])
        )
    return result


def run_all(cfg: Config, args: argparse.Namespace) -> int:
    run_diagnose(cfg, args)
    records = run_estimate(cfg, args)
    if any(record.tokens_real is not None for record in records):
        run_calibrate(cfg, args)
    else:
        LOGGER.warning("no ground truth found; skipping calibration")
    run_plan(cfg, args)
    run_verify(cfg, args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="token_balance",
        description="Offline multimodal token cost estimation and LPT balancing.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["diagnose", "estimate", "calibrate", "plan", "verify", "all"],
    )
    parser.add_argument(
        "--out",
        default=".",
        help="output directory for generated artifacts (default: current directory)",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="explicit calibration.json path (default: config calibration.output)",
    )
    parser.add_argument(
        "--strict-media",
        action="store_true",
        help="escalate media read failures to exit code 2 instead of defaults",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = load_config(args.config)
        if args.mode == "diagnose":
            return run_diagnose(cfg, args)
        if args.mode == "estimate":
            run_estimate(cfg, args)
            return 0
        if args.mode == "calibrate":
            run_calibrate(cfg, args)
            return 0
        if args.mode == "plan":
            run_plan(cfg, args)
            return 0
        if args.mode == "verify":
            run_verify(cfg, args)
            return 0
        return run_all(cfg, args)
    except TokenBalanceError as exc:
        LOGGER.error("%s", exc.message)
        return exc.exit_code
    except KeyboardInterrupt:
        LOGGER.error("interrupted")
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        LOGGER.exception("unexpected failure: %s", exc)
        return 1


__all__ = [
    "build_parser",
    "main",
    "estimate_records",
    "run_all",
    "run_calibrate",
    "run_diagnose",
    "run_estimate",
    "run_plan",
    "run_verify",
]