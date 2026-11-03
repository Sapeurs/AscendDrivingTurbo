from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ResumeGuardConfig
from .format_guard import FormatReport, inspect_checkpoint, shard_summary
from .identity import Identity, compare_identity
from .manifest import (
    CATEGORIES,
    CATEGORY_LABELS,
    ManifestError,
    ResumeManifest,
    missing_categories,
    validate_data_position,
    verify_manifest_files,
)
from .policy import Decision, Issue, evaluate_issues, evaluate_identity
from .report import ReportBuilder, render_decision


@dataclass
class StateCheck:
    name: str
    label: str
    status: str
    evidence: str
    detail: str = ""
    remedy: str = ""


@dataclass
class DiagnoseResult:
    ckpt_path: str
    format: Optional[FormatReport]
    checks: List[StateCheck]
    issues: List[Issue]
    suggestions: List[str]
    decision: Decision

    @property
    def ok(self) -> bool:
        return all(c.status == "OK" for c in self.checks)

    @property
    def failed(self) -> List[str]:
        return [c.name for c in self.checks if c.status == "FAIL"]


_STATE_LABELS: Dict[str, str] = {
    "model": "model weights",
    "optimizer": "optimizer state",
    "scheduler": "scheduler / scalars",
    "rng": "randomness state",
    "dataloader": "data position",
}

_COLD_START_FLAGS = frozenset({
    "--no-load-optim",
    "--no-load-rng",
    "--no-save-optim",
    "--no-save-rng",
    "--no-save",
    "--finetune",
})


def diagnose(
    config: ResumeGuardConfig,
    ckpt_dir: Optional[str | Path] = None,
) -> DiagnoseResult:
    path_str = ckpt_dir or config.run.ckpt_dir
    path = Path(path_str) if path_str else None

    checks: List[StateCheck] = []
    issues: List[Issue] = []
    suggestions: List[str] = []

    if not path_str or not path or not path.exists():
        reason = "no checkpoint directory configured" if not path_str else "directory not found"
        evidence = path_str or "(empty)"
        for name in ("model", "optimizer", "scheduler", "rng", "dataloader"):
            checks.append(StateCheck(
                name=name,
                label=_STATE_LABELS[name],
                status="FAIL",
                evidence=evidence,
                detail=reason,
                remedy="set run.ckpt_dir to an existing checkpoint path",
            ))
            issues.append(Issue(
                code=f"{name}_missing",
                message=f"{name} state unavailable: {reason}",
                severity="error",
                category=name,
                evidence=evidence,
                remedy="set run.ckpt_dir to an existing checkpoint path",
            ))
        suggestions.append("set run.ckpt_dir to the checkpoint output directory")
        suggestions.append("run training until the first checkpoint is written")
        decision = evaluate_issues(issues, config.policy)
        return DiagnoseResult(
            ckpt_path=path_str or "",
            format=None,
            checks=checks,
            issues=issues,
            suggestions=_dedup(suggestions),
            decision=decision,
        )

    report = inspect_checkpoint(path, expected_topology=config.identity)
    fmt = report.format
    damaged = report.damaged

    manifest: Optional[ResumeManifest] = None
    manifest_error: Optional[str] = None
    manifest_search_paths = [
        path / "manifest.json",
        path.parent / "manifest.json",
    ]
    if path.parent.parent != path.parent:
        manifest_search_paths.append(path.parent.parent / "manifest.json")
    for candidate in manifest_search_paths:
        if candidate.is_file():
            try:
                manifest = ResumeManifest.load(candidate, verify_digest=False)
            except ManifestError as exc:
                manifest_error = f"{candidate}: {exc}"
            break

    state_files_map: Dict[str, List[str]] = {}
    load_missing: Dict[str, str] = {}
    backend_error: Optional[str] = None
    resolved_ckpt_path = path
    try:
        from .adapters import make_backend
        backend = make_backend(config)
        latest = backend.find_latest(path)
        if latest is not None:
            resolved_ckpt_path = latest
            report = inspect_checkpoint(resolved_ckpt_path, expected_topology=config.identity)
            fmt = report.format
            damaged = report.damaged
        raw = backend.state_files(resolved_ckpt_path)
        for cat, paths in raw.items():
            state_files_map[cat] = [str(p) for p in paths]
        probe_load = (
            getattr(backend, "name", "") == "mini"
            or config.run.framework == "mini"
            or config.adapters.backend.startswith("custom:")
        )
        if probe_load:
            try:
                load_result = backend.load(resolved_ckpt_path)
                for cat in load_result.missing_categories:
                    load_missing[cat] = (
                        f"backend load did not restore {cat} @ {resolved_ckpt_path}"
                    )
            except Exception as exc:
                backend_error = f"backend load probe failed: {exc}"
    except Exception as exc:
        backend_error = f"backend load unavailable: {exc}"

    manifest_cats: set = set()
    if manifest is not None:
        manifest_cats = set(c.category for c in manifest.files)

    ckpt_path = resolved_ckpt_path

    def _has_file_keyword(*keywords: str) -> bool:
        for cat_files in state_files_map.values():
            for f in cat_files:
                low = f.lower()
                for kw in keywords:
                    if kw in low:
                        return True
        for p in ckpt_path.iterdir() if ckpt_path.exists() else []:
            low = p.name.lower()
            for kw in keywords:
                if kw in low:
                    return True
        return False

    error_codes = {fi.code for fi in report.issues if fi.severity == "error"}

    def _model_check() -> StateCheck:
        has_manifest = "model" in manifest_cats
        has_state = "model" in state_files_map
        has_format = fmt in ("torch_dist", "legacy", "mini") and not damaged
        has_model_error = "model_missing" in error_codes or "ckpt_missing" in error_codes or "ckpt_empty" in error_codes
        if has_manifest or has_state:
            evidence = _first_evidence("model", manifest, state_files_map, ckpt_path)
            if not evidence:
                evidence = f"format={fmt} @ {ckpt_path}" if fmt != "unknown" else str(ckpt_path)
            return StateCheck(name="model", label=_STATE_LABELS["model"], status="OK", evidence=evidence)
        if has_format and not has_model_error:
            evidence = f"format={fmt} @ {ckpt_path}"
            return StateCheck(name="model", label=_STATE_LABELS["model"], status="OK", evidence=evidence)
        if damaged:
            ev = "; ".join(f"{fi.code} @ {fi.evidence}" for fi in report.issues if fi.severity == "error")
            return StateCheck(name="model", label=_STATE_LABELS["model"], status="FAIL", evidence=ev or str(ckpt_path), detail="format report damaged", remedy="inspect checkpoint integrity")
        ev = f"no model state found @ {ckpt_path}"
        if manifest is not None and not has_manifest:
            ev = f"manifest.json: missing category model"
        return StateCheck(name="model", label=_STATE_LABELS["model"], status="FAIL", evidence=ev, remedy="ensure model weights are saved")

    def _optimizer_check() -> StateCheck:
        has_manifest = "optimizer" in manifest_cats
        has_state = "optimizer" in state_files_map
        if has_manifest or has_state:
            evidence = _first_evidence("optimizer", manifest, state_files_map, ckpt_path)
            if not evidence:
                evidence = f"format={fmt} @ {ckpt_path}" if fmt != "unknown" else str(ckpt_path)
            return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="OK", evidence=evidence)
        if damaged:
            ev = "; ".join(f"{fi.code} @ {fi.evidence}" for fi in report.issues if fi.severity == "error")
            return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="FAIL", evidence=ev or str(ckpt_path), detail="format damaged", remedy="re-save checkpoint")
        if fmt in ("torch_dist", "legacy") and not damaged:
            sharding_known = bool(report.sharding_type)
            if sharding_known or fmt == "legacy":
                evidence = f"format={fmt} sharding={report.sharding_type or 'n/a'} @ {ckpt_path}"
                return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="OK", evidence=evidence)
        if manifest is not None and not has_manifest:
            return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="FAIL", evidence=f"manifest.json: missing category optimizer", remedy="save optimizer state or remove --no-load-optim")
        if not state_files_map and manifest is None:
            return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="UNKNOWN", evidence=f"no metadata for optimizer @ {ckpt_path}", remedy="verify optimizer state manually")
        return StateCheck(name="optimizer", label=_STATE_LABELS["optimizer"], status="FAIL", evidence=f"no optimizer state found @ {ckpt_path}", remedy="save optimizer state or remove --no-load-optim")

    def _scheduler_check() -> StateCheck:
        has_manifest = "scheduler" in manifest_cats
        has_state = "scheduler" in state_files_map or _has_file_keyword("scheduler", "scalars")
        has_common = (ckpt_path / "common.pt").is_file() or (ckpt_path / "metadata.json").is_file()
        if has_manifest or has_state or has_common:
            evidence = _first_evidence("scheduler", manifest, state_files_map, ckpt_path)
            if not evidence:
                evidence = f"common.pt or metadata.json @ {ckpt_path}" if has_common else str(ckpt_path)
            return StateCheck(name="scheduler", label=_STATE_LABELS["scheduler"], status="OK", evidence=evidence)
        if manifest is not None and not has_manifest:
            return StateCheck(name="scheduler", label=_STATE_LABELS["scheduler"], status="FAIL", evidence=f"manifest.json: missing category scheduler", remedy="save scheduler state")
        return StateCheck(name="scheduler", label=_STATE_LABELS["scheduler"], status="UNKNOWN", evidence=f"no scheduler evidence @ {ckpt_path}", remedy="verify scheduler state manually")

    def _rng_check() -> StateCheck:
        has_manifest = "rng" in manifest_cats
        has_state = "rng" in state_files_map
        has_legacy = (ckpt_path / "model_optim_rng.pt").is_file()
        has_common = (ckpt_path / "common.pt").is_file()
        if has_manifest or has_state or has_legacy or has_common:
            evidence = _first_evidence("rng", manifest, state_files_map, ckpt_path)
            if not evidence:
                evidence = f"common.pt @ {ckpt_path}" if has_common else (f"model_optim_rng.pt @ {ckpt_path}" if has_legacy else str(ckpt_path))
            return StateCheck(name="rng", label=_STATE_LABELS["rng"], status="OK", evidence=evidence)
        num_workers = config.identity.num_workers
        rng_backend = config.platform.rng_backend
        if num_workers > 0 or rng_backend == "cuda":
            remedy = "use --no-load-rng or ensure CudaRNGStatesTracker and worker seeds are captured"
            return StateCheck(name="rng", label=_STATE_LABELS["rng"], status="FAIL", evidence=f"no rng state found @ {ckpt_path} (num_workers={num_workers}, rng_backend={rng_backend})", remedy=remedy)
        return StateCheck(name="rng", label=_STATE_LABELS["rng"], status="UNKNOWN", evidence=f"no rng evidence @ {ckpt_path}", remedy="verify rng state manually or use --no-load-rng")

    def _dataloader_check() -> StateCheck:
        has_manifest = "dataloader" in manifest_cats
        has_state = "dataloader" in state_files_map or _has_file_keyword("dataloader", "data_iterator")
        data_pos_ok = False
        if manifest is not None and manifest.data_position:
            problems = validate_data_position(manifest.data_position)
            data_pos_ok = len(problems) == 0
        if has_manifest or has_state or data_pos_ok:
            evidence = _first_evidence("dataloader", manifest, state_files_map, ckpt_path)
            if not evidence and data_pos_ok:
                evidence = f"manifest data_position valid @ {ckpt_path}"
            if not evidence:
                evidence = str(ckpt_path)
            return StateCheck(name="dataloader", label=_STATE_LABELS["dataloader"], status="OK", evidence=evidence)
        if manifest is not None and not has_manifest and not data_pos_ok:
            return StateCheck(name="dataloader", label=_STATE_LABELS["dataloader"], status="FAIL", evidence=f"manifest.json: missing category dataloader and no valid data_position @ {ckpt_path}", remedy="save dataloader state with data position")
        if fmt in ("torch_dist", "legacy", "mini") and not damaged and not manifest:
            return StateCheck(name="dataloader", label=_STATE_LABELS["dataloader"], status="UNKNOWN", evidence=f"no manifest and no dataloader state file @ {ckpt_path}", remedy="save dataloader state for lossless resume")
        return StateCheck(name="dataloader", label=_STATE_LABELS["dataloader"], status="FAIL", evidence=f"ckpt dir has no dataloader state file @ {ckpt_path}", remedy="save dataloader state for lossless resume")

    for fn in (_model_check, _optimizer_check, _scheduler_check, _rng_check, _dataloader_check):
        checks.append(fn())

    for cat, evidence in load_missing.items():
        existing = next((c for c in checks if c.name == cat), None)
        if existing is None:
            continue
        idx = checks.index(existing)
        checks[idx] = StateCheck(
            name=cat,
            label=_STATE_LABELS[cat],
            status="FAIL",
            evidence=evidence,
            detail="backend load reported missing state",
            remedy=f"ensure {cat} is saved and loaded on resume",
        )

    if manifest is not None:
        mcats = missing_categories(manifest)
        for cat in mcats:
            existing = next((c for c in checks if c.name == cat), None)
            if existing and existing.status != "FAIL":
                idx = checks.index(existing)
                checks[idx] = StateCheck(
                    name=cat,
                    label=_STATE_LABELS[cat],
                    status="FAIL",
                    evidence=f"manifest.json: missing category {cat}",
                    remedy=f"ensure {cat} is saved",
                )
        file_issues = verify_manifest_files(manifest, ckpt_path, check_hashes=True)
        for fi in file_issues:
            sev = "error" if fi.kind in ("hash", "missing", "content_hash") else "warn"
            issues.append(Issue(
                code=f"manifest_{fi.kind}",
                message=fi.detail,
                severity=sev,
                category="manifest",
                evidence=f"{fi.path}: {fi.detail}",
            ))

    for fi in report.issues:
        issues.append(fi.to_issue())

    if backend_error:
        issues.append(Issue(
            code="backend_unavailable",
            message=backend_error,
            severity="warn",
            category="backend",
            evidence=backend_error,
        ))

    if manifest is not None and manifest.identity:
        try:
            saved_identity = Identity.from_dict(manifest.identity)
            current_identity = Identity.from_config(config.identity)
            mismatches = compare_identity(saved_identity, current_identity)
            if mismatches:
                for m in mismatches:
                    issues.append(Issue(
                        code="identity_mismatch",
                        message=m.describe(),
                        severity="error" if m.severity == "critical" else "warn",
                        category="identity",
                        evidence=m.describe(),
                        remedy=f"align {m.field} with saved checkpoint",
                    ))
        except Exception:
            pass

    for check in checks:
        if check.status == "FAIL":
            issues.append(Issue(
                code=f"{check.name}_missing",
                message=f"{check.name} state check failed",
                severity="error",
                category=check.name,
                evidence=check.evidence,
                remedy=check.remedy,
            ))
        elif check.status == "UNKNOWN":
            issues.append(Issue(
                code=f"{check.name}_unverified",
                message=f"{check.name} state could not be verified",
                severity="warn",
                category=check.name,
                evidence=check.evidence,
                remedy=check.remedy,
            ))

    seen_codes: set = set()
    deduped: List[Issue] = []
    for iss in issues:
        key = (iss.code, iss.evidence)
        if key not in seen_codes:
            seen_codes.add(key)
            deduped.append(iss)
    issues = deduped

    decision = evaluate_issues(issues, config.policy)

    remedy_map: Dict[str, str] = {
        "model_missing": "ensure model weights are saved",
        "optimizer_missing": "save optimizer state or remove --no-load-optim",
        "scheduler_missing": "save scheduler state",
        "rng_missing": "use --no-load-rng or capture CudaRNGStatesTracker state",
        "dataloader_missing": "save dataloader state with data position for lossless resume",
        "ckpt_missing": "set run.ckpt_dir to an existing checkpoint path",
        "ckpt_empty": "run training until the first checkpoint is written",
        "shard_incomplete": "ensure all ranks write their shards before resume",
        "tracker_only": "copy full checkpoint, not just latest_checkpointed_iteration.txt",
        "async_save": "wait for async save to flush or disable async_save",
        "topology_incompatible": "use matching parallel topology or reshared checkpoint",
        "optimizer_not_reshardable": "use fully_reshardable sharding or match original topology",
        "reshard_required": "reshard checkpoint before resume with new topology",
        "identity_mismatch": "align identity fields with saved checkpoint",
    }
    for check in checks:
        if check.status == "FAIL" and check.remedy:
            suggestions.append(check.remedy)
    for iss in issues:
        if iss.remedy:
            suggestions.append(iss.remedy)
        elif iss.code in remedy_map:
            suggestions.append(remedy_map[iss.code])

    return DiagnoseResult(
        ckpt_path=str(path),
        format=report,
        checks=checks,
        issues=issues,
        suggestions=_dedup(suggestions),
        decision=decision,
    )


def write_diagnose_report(result: DiagnoseResult, path: str | Path) -> Path:
    builder = ReportBuilder(title="Resume Diagnose Report")
    kv: Dict[str, Any] = {"checkpoint": result.ckpt_path}
    if result.format is not None:
        kv["format"] = result.format.format
        kv["sharding"] = result.format.sharding_type or "unknown"
        kv["ranks"] = f"{result.format.found_ranks}/{result.format.expected_ranks}"
        kv["damaged"] = str(result.format.damaged)
    builder.key_values(kv)
    builder.heading("Decision")
    builder.paragraph(render_decision(result.decision))
    builder.heading("State Checks")
    builder.table(
        ["state", "status", "evidence", "detail"],
        [[c.name, c.status, c.evidence, c.detail] for c in result.checks],
    )
    if result.issues:
        builder.heading("Issues")
        builder.bullets(iss.describe() for iss in result.issues)
    if result.suggestions:
        builder.heading("Suggestions")
        builder.bullets(result.suggestions)
    if result.format is not None:
        builder.heading("Shard Summary")
        builder.code(shard_summary(result.format))
    return builder.write(path)


def _first_evidence(
    category: str,
    manifest: Optional[ResumeManifest],
    state_files: Dict[str, List[str]],
    ckpt_path: Path,
) -> str:
    if manifest is not None:
        for entry in manifest.files:
            if entry.category == category:
                return f"manifest.json: {entry.path}"
    if category in state_files and state_files[category]:
        return state_files[category][0]
    return ""


def _dedup(items: List[str]) -> List[str]:
    seen: set = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
