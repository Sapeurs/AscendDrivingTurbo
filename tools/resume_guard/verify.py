from __future__ import annotations

import json
import shutil
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from resume_guard import __version__
from resume_guard.adapters.base import LoadResult, StepRecord
from resume_guard.config import ResumeGuardConfig
from resume_guard.identity import Identity
from resume_guard.manifest import (
    CATEGORIES,
    FileEntry,
    ResumeManifest,
    build_file_entries,
)
from resume_guard.platform_profile import (
    VerifyPlatform,
    choose_verify_platform,
    deterministic_context,
)
from resume_guard.policy import (
    Decision,
    Issue,
    evaluate_verify,
    level_satisfies,
)
from resume_guard.report import ReportBuilder, md_table, render_decision

EPS = 1e-12
L0_REL_THRESHOLD = 0.001
L1_RTOL = 1e-3
L1_ATOL = 1e-4


@dataclass
class ComparisonRow:
    step: int
    hash_a: str
    hash_b: str
    hash_equal: bool
    loss_a: float
    loss_b: float
    abs_err: float
    rel_err: float
    loss_bits_equal: bool
    within_l0: bool
    within_l1: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "hash_a": self.hash_a,
            "hash_b": self.hash_b,
            "hash_equal": self.hash_equal,
            "loss_a": self.loss_a,
            "loss_b": self.loss_b,
            "abs_err": self.abs_err,
            "rel_err": self.rel_err,
            "loss_bits_equal": self.loss_bits_equal,
            "within_l0": self.within_l0,
            "within_l1": self.within_l1,
        }


@dataclass
class VerifyResult:
    achieved_level: Optional[str]
    decision: Decision
    baseline: List[StepRecord]
    replay: List[StepRecord]
    comparisons: List[ComparisonRow]
    attribution: List[str]
    issues: List[Issue]
    platform: VerifyPlatform
    ckpt_path: str
    report_path: str
    artifacts: Dict[str, str]
    manifest: Optional[ResumeManifest]
    backend_name: str = ""


def _check_l0(hash_equal: bool, rel_err: float) -> bool:
    return hash_equal and rel_err < L0_REL_THRESHOLD


def _check_l1(abs_err: float, loss_a: float) -> bool:
    return abs_err <= L1_ATOL + L1_RTOL * abs(loss_a)


def _check_l2_bits(bits_a: str, bits_b: str) -> bool:
    if not bits_a or not bits_b:
        return False
    return bits_a == bits_b


def compare_steps(
    baseline: Sequence[StepRecord],
    replay: Sequence[StepRecord],
    target_level: str = "L0",
) -> Tuple[Optional[str], List[ComparisonRow], List[Issue], List[str]]:
    replay_list = list(replay)
    baseline_list = list(baseline)
    issues: List[Issue] = []
    attribution: List[str] = []
    rows: List[ComparisonRow] = []

    count_a = len(baseline_list)
    count_b = len(replay_list)
    compare_count = min(count_a, count_b)
    count_mismatch = count_a != count_b

    if count_mismatch:
        issues.append(
            Issue(
                code="step_count_mismatch",
                message=f"baseline has {count_a} steps, replay has {count_b}",
                severity="error",
                category="replay",
            )
        )

    alignment_warned = False
    any_hash_diff = False
    any_l0_fail_with_l1_pass = False
    any_l1_pass = False
    any_l1_fail = False
    all_bits_present = True
    all_bits_equal = True

    for i in range(compare_count):
        rec_a = baseline_list[i]
        rec_b = replay_list[i]

        if rec_a.step != rec_b.step and not alignment_warned:
            issues.append(
                Issue(
                    code="step_alignment",
                    message=f"step numbers differ at position {i}: baseline={rec_a.step} replay={rec_b.step}",
                    severity="warn",
                    category="replay",
                )
            )
            alignment_warned = True

        hash_equal = rec_a.batch_hash == rec_b.batch_hash
        abs_err = abs(rec_b.loss - rec_a.loss)
        rel_err = abs_err / abs(rec_a.loss + EPS)
        bits_equal = _check_l2_bits(rec_a.loss_bits, rec_b.loss_bits)

        if not rec_a.loss_bits or not rec_b.loss_bits:
            all_bits_present = False
        if not bits_equal:
            all_bits_equal = False

        within_l0 = _check_l0(hash_equal, rel_err)
        within_l1 = _check_l1(abs_err, rec_a.loss)

        if not hash_equal:
            any_hash_diff = True
        if within_l1:
            any_l1_pass = True
        else:
            any_l1_fail = True
        if not within_l0 and within_l1:
            any_l0_fail_with_l1_pass = True

        rows.append(
            ComparisonRow(
                step=rec_a.step,
                hash_a=rec_a.batch_hash,
                hash_b=rec_b.batch_hash,
                hash_equal=hash_equal,
                loss_a=rec_a.loss,
                loss_b=rec_b.loss,
                abs_err=abs_err,
                rel_err=rel_err,
                loss_bits_equal=bits_equal,
                within_l0=within_l0,
                within_l1=within_l1,
            )
        )

    all_l0 = all(r.within_l0 for r in rows) if rows else False
    all_l1 = all(r.within_l1 for r in rows) if rows else False
    all_l2 = all_l0 and all_bits_present and all_bits_equal if rows else False

    achieved: Optional[str]
    if count_mismatch:
        achieved = None
    elif rows and all_l2:
        achieved = "L2"
    elif rows and all_l0:
        achieved = "L0"
    elif rows and all_l1:
        achieved = "L1"
    else:
        achieved = None

    if any_hash_diff:
        attribution.append(
            "batch content differs after resume: data position or per-worker RNG was not restored"
        )
        issues.append(
            Issue(
                code="data_position_mismatch",
                message="batch hashes diverge between baseline and replay",
                severity="error" if achieved is None or not level_satisfies(achieved, target_level) else "warn",
                category="dataloader",
            )
        )
    elif any_l0_fail_with_l1_pass or (not all_l0 and all_l1):
        attribution.append(
            "losses diverge beyond L0 while batches match: optimizer / LR scheduler / scalar state is not fully restored"
        )
        issues.append(
            Issue(
                code="optimizer_or_scheduler_mismatch",
                message="loss divergence with matching batch hashes points to optimizer/scheduler state",
                severity="error" if achieved is None or not level_satisfies(achieved, target_level) else "warn",
                category="optimizer",
            )
        )

    if any_l1_pass and not all_l0 and not any_hash_diff:
        attribution.append(
            "residual numeric difference attributable to non-deterministic kernels (CUDNN/TF32) or reduced-precision matmul"
        )
        issues.append(
            Issue(
                code="nondeterministic_kernel",
                message="losses within L1 but not L0 with matching hashes",
                severity="warn",
                category="compute",
            )
        )

    if not any_l1_pass and rows:
        attribution.append(
            "replay is not reproducible; inspect model/optimizer/RNG and data position together"
        )
        issues.append(
            Issue(
                code="replay_not_reproducible",
                message="no step passes L1 threshold",
                severity="error",
                category="replay",
            )
        )

    return achieved, rows, issues, attribution


def verify(
    config: ResumeGuardConfig,
    steps: Optional[int] = None,
    ckpt_dir: Optional[str | Path] = None,
    report_path: Optional[str | Path] = None,
    backend_factory: Optional[Callable[[], Any]] = None,
) -> VerifyResult:
    resolved_steps = steps if steps is not None else config.verify.steps
    resolved_ckpt_dir = ckpt_dir or config.run.ckpt_dir
    if not resolved_ckpt_dir:
        raise ValueError("ckpt_dir is required for verify")

    resolved_report = report_path or config.verify.report
    report_file = Path(resolved_report)
    report_dir = report_file.parent
    report_dir.mkdir(parents=True, exist_ok=True)

    factory: Callable[..., Any]
    if backend_factory is not None:
        factory = backend_factory  # type: ignore[assignment]
    else:
        from resume_guard.adapters import make_backend

        def factory(cfg: Any) -> Any:
            return make_backend(cfg)

    with deterministic_context(strict=True) as det_info:
        platform = choose_verify_platform(
            config.platform,
            config.identity.micro_batch_size,
            config.identity.num_workers,
        )

        warmup = max(1, min(config.run.save_interval, resolved_steps))

        run_dir = Path(resolved_ckpt_dir) / "resume_guard_verify"
        shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        verify_config = replace(
            config, run=replace(config.run, ckpt_dir=str(run_dir))
        )

        baseline_backend = factory(verify_config)
        backend_name = getattr(baseline_backend, "name", "unknown")
        baseline_backend.reset(1234 + config.identity.seed_offset)
        baseline_backend.train_steps(warmup, save_at_step=warmup)
        ckpt = baseline_backend.find_latest(run_dir)
        if ckpt is None:
            raise RuntimeError(
                f"no checkpoint found in {run_dir} after warmup training"
            )
        position_at_ckpt = baseline_backend.data_position()
        baseline_A = baseline_backend.train_steps(resolved_steps)
        if len(baseline_A) != resolved_steps:
            raise RuntimeError(
                f"baseline produced {len(baseline_A)} records, expected {resolved_steps}"
            )

        manifest: Optional[ResumeManifest] = None
        manifest_issues: List[Issue] = []
        try:
            files_by_cat = baseline_backend.state_files(ckpt)
            ckpt_path_resolved = Path(ckpt)
            all_files_inside = True
            for paths in files_by_cat.values():
                for p in paths:
                    try:
                        Path(p).resolve().relative_to(ckpt_path_resolved.resolve())
                    except ValueError:
                        all_files_inside = False
                        break

            if all_files_inside:
                ckpt_root = ckpt_path_resolved.parent
            else:
                ckpt_root = ckpt_path_resolved

            entries: List[FileEntry] = []
            for cat in CATEGORIES:
                cat_paths = files_by_cat.get(cat, [])
                if cat_paths:
                    try:
                        entries.extend(
                            build_file_entries(ckpt_root, cat, cat_paths)
                        )
                    except Exception:
                        entries.extend(
                            build_file_entries(ckpt_path_resolved, cat, cat_paths)
                        )

            if entries:
                identity_obj = Identity.from_config(config.identity)
                manifest = ResumeManifest(
                    identity=identity_obj.to_dict(),
                    identity_fingerprint=identity_obj.fingerprint(),
                    data_position=position_at_ckpt,
                    files=entries,
                    ckpt_format=config.run.ckpt_format,
                    tool_version=__version__,
                )
                manifest.finalize()
                manifest.write(str(report_dir))
        except Exception as exc:
            manifest_issues.append(
                Issue(
                    code="manifest_build_failed",
                    message=f"could not build manifest: {exc}",
                    severity="warn",
                    category="manifest",
                )
            )

        replay_backend = factory(verify_config)
        load_result: LoadResult = replay_backend.load(ckpt)

        missing_issues: List[Issue] = []
        for cat in load_result.missing_categories:
            missing_issues.append(
                Issue(
                    code=f"{cat}_missing",
                    message="category state not restored on resume",
                    severity="error",
                    category=cat,
                    evidence=str(ckpt),
                )
            )

        replay_B = replay_backend.train_steps(resolved_steps)

    achieved, rows, compare_issues, attribution = compare_steps(
        baseline_A, replay_B, config.policy.target_level
    )

    missing_state = [
        cat for cat in load_result.missing_categories if cat in CATEGORIES
    ]
    if missing_state and achieved in ("L0", "L2"):
        achieved = "L1"
        attribution.append(
            "state not restored ("
            + ", ".join(missing_state)
            + "): resume cannot be judged lossless even if this short replay window matches"
        )

    all_issues = manifest_issues + missing_issues + compare_issues
    decision = evaluate_verify(achieved, config.policy, all_issues)

    baseline_dicts = [r.to_dict() for r in baseline_A]
    replay_dicts = [r.to_dict() for r in replay_B]
    hash_table_dicts = [r.to_dict() for r in rows]

    (report_dir / "baseline.json").write_text(
        json.dumps(baseline_dicts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (report_dir / "replay.json").write_text(
        json.dumps(replay_dicts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (report_dir / "hash_table.json").write_text(
        json.dumps(hash_table_dicts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    hash_md_headers = ["step", "hash_equal", "loss_a", "loss_b", "rel_err", "within_L0", "within_L1"]
    hash_md_rows = [
        [r.step, r.hash_equal, f"{r.loss_a:.6f}", f"{r.loss_b:.6f}", f"{r.rel_err:.2e}", r.within_l0, r.within_l1]
        for r in rows
    ]
    (report_dir / "hash_table.md").write_text(
        md_table(hash_md_headers, hash_md_rows) + "\n", encoding="utf-8"
    )

    artifacts: Dict[str, str] = {
        "baseline": str(report_dir / "baseline.json"),
        "replay": str(report_dir / "replay.json"),
        "hash_table_json": str(report_dir / "hash_table.json"),
        "hash_table_md": str(report_dir / "hash_table.md"),
    }
    if manifest is not None:
        artifacts["manifest"] = str(report_dir / "manifest.json")
        artifacts["manifest_digest"] = str(report_dir / "manifest.sha256")

    cpu_fallback = platform.used_fallback
    cpu_reason = platform.reason

    state_complete = not missing_state
    l0_pass = state_complete and all(r.within_l0 for r in rows) if rows else False
    l1_pass = all(r.within_l1 for r in rows) if rows else False
    l2_pass = l0_pass and all(r.loss_bits_equal for r in rows) and all(
        baseline_A[i].loss_bits for i in range(min(len(rows), len(baseline_A)))
    ) if rows else False

    target = config.policy.target_level
    verdict_rows = [
        ["L0", "pass" if l0_pass else "fail"],
        ["L1", "pass" if l1_pass else "fail"],
        ["L2", "pass" if l2_pass else "fail"],
    ]

    builder = ReportBuilder(
        title="Resume Lossless Verification Report",
    )
    builder.key_values(
        {
            "checkpoint": str(ckpt),
            "steps": resolved_steps,
            "target_level": target,
            "achieved_level": achieved or "none",
            "decision": f"{decision.status} (exit {decision.exit_code})",
            "determinism_forced": "yes",
            "backend": backend_name,
            "CPU fallback": f"{'yes' if cpu_fallback else 'no'} -- {cpu_reason}",
        }
    )
    builder.heading("Verdict")
    builder.table(["level", "result"], verdict_rows)
    builder.heading("Per-step comparison")
    builder.table(hash_md_headers, hash_md_rows)
    if attribution:
        builder.heading("Attribution")
        builder.bullets(attribution)
    if missing_issues:
        builder.heading("Missing state")
        builder.bullets(issue.describe() for issue in missing_issues)
    builder.heading("Artifacts")
    builder.bullets(f"{k}: {v}" for k, v in artifacts.items())
    builder.heading("Verification boundary")
    builder.paragraph(
        "L2 requires identical hardware and CUDA version. "
        "Real Megatron end-to-end replay is an enhancement that is contract-tested via the backend protocol."
    )

    builder.write(report_file)
    artifacts["report"] = str(report_file)

    return VerifyResult(
        achieved_level=achieved,
        decision=decision,
        baseline=baseline_A,
        replay=replay_B,
        comparisons=rows,
        attribution=attribution,
        issues=all_issues,
        platform=platform,
        ckpt_path=str(ckpt),
        report_path=str(report_file),
        artifacts=artifacts,
        manifest=manifest,
        backend_name=backend_name,
    )
