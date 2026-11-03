from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ResumeGuardConfig
from .diagnose import diagnose
from .format_guard import inspect_checkpoint
from .manifest import (
    ManifestError,
    ResumeManifest,
    validate_data_position,
)
from .policy import Decision, Issue, evaluate_issues
from .report import ReportBuilder, render_decision


@dataclass
class AuditItem:
    category: str
    label: str
    status: str
    evidence: str
    detail: str = ""
    remedy: str = ""


STATUSES = ("满足", "部分满足", "不满足", "待确认", "不适用")

_CATEGORY_LABELS: Dict[str, str] = {
    "save_content": "保存内容",
    "save_path": "保存路径",
    "restart_autoload": "重启自动加载",
    "distributed_write": "分布式写入",
    "data_resume": "数据续接",
    "fallback": "兜底",
}

_CATEGORY_ORDER = (
    "save_content",
    "save_path",
    "restart_autoload",
    "distributed_write",
    "data_resume",
    "fallback",
)

_COLD_START_FLAGS = frozenset({
    "--no-load-optim",
    "--no-load-rng",
    "--no-save-optim",
    "--no-save-rng",
    "--no-save",
    "--finetune",
})


@dataclass
class AuditResult:
    items: List[AuditItem]
    issues: List[Issue]
    decision: Decision
    output_path: str = ""

    @property
    def score(self) -> tuple:
        satisfied = sum(1 for item in self.items if item.status == "满足")
        applicable = sum(1 for item in self.items if item.status != "不适用")
        return (satisfied, applicable)


def audit(
    config: ResumeGuardConfig,
    ckpt_dir: Optional[str | Path] = None,
) -> AuditResult:
    path_str = ckpt_dir or config.run.ckpt_dir
    path = Path(path_str) if path_str else None
    items: List[AuditItem] = []
    issues: List[Issue] = []

    diag = None
    try:
        diag = diagnose(config, ckpt_dir)
    except Exception:
        pass

    resolved_path = path
    backend = None
    if path and path.exists():
        try:
            from .adapters import make_backend
            backend = make_backend(config)
            latest = backend.find_latest(path)
            if latest is not None:
                resolved_path = latest
        except Exception:
            backend = None

    report = None
    if resolved_path and resolved_path.exists():
        try:
            report = inspect_checkpoint(
                resolved_path, expected_topology=config.identity
            )
        except Exception:
            pass

    manifest = None
    if path and path.exists():
        for candidate in (path / "manifest.json", path.parent / "manifest.json"):
            if candidate.is_file():
                try:
                    manifest = ResumeManifest.load(candidate, verify_digest=False)
                except ManifestError:
                    pass
                break

    state_files_map: Dict[str, List[str]] = {}
    if backend is not None and resolved_path is not None and resolved_path.exists():
        try:
            raw = backend.state_files(resolved_path)
            for cat, paths in raw.items():
                state_files_map[cat] = [str(p) for p in paths]
        except Exception:
            pass

    items.append(_audit_save_content(path, path_str, diag, manifest, state_files_map, report))
    items.append(_audit_save_path(path, path_str, report))
    items.append(_audit_restart_autoload(config, path_str))
    items.append(_audit_distributed_write(resolved_path, path_str, report))
    items.append(_audit_data_resume(config, path, manifest, state_files_map))
    items.append(_audit_fallback(config))

    for item in items:
        if item.status == "不满足":
            issues.append(Issue(
                code=f"audit_{item.category}",
                message=f"{item.label}: {item.status}",
                severity="error",
                category=item.category,
                evidence=item.evidence,
                remedy=item.remedy,
            ))
        elif item.status in ("部分满足", "待确认"):
            sev = "warn"
            msg = f"{item.label}: {item.status}"
            if item.status == "待确认":
                msg = f"{item.label}: needs manual confirmation"
            issues.append(Issue(
                code=f"audit_{item.category}",
                message=msg,
                severity=sev,
                category=item.category,
                evidence=item.evidence,
                remedy=item.remedy,
            ))

    decision = evaluate_issues(issues, config.policy)
    return AuditResult(items=items, issues=issues, decision=decision)


def write_audit_report(result: AuditResult, path: str | Path) -> Path:
    builder = ReportBuilder(title="Resume Lossless Audit Report")
    builder.table(
        ["category", "label", "status", "evidence", "detail"],
        [[item.category, item.label, item.status, item.evidence, item.detail] for item in result.items],
    )
    builder.heading("Decision")
    builder.paragraph(render_decision(result.decision))
    remedies = [item.remedy for item in result.items if item.remedy]
    if remedies:
        builder.heading("Remedies")
        builder.bullets(remedies)
    builder.paragraph("排序建议：加载侧 → 重启自动化 → 数据续接 → 保存侧 → 增强项")
    return builder.write(path)


def _audit_save_content(
    path: Optional[Path],
    path_str: Optional[str],
    diag: Any,
    manifest: Any,
    state_files: Dict[str, List[str]],
    report: Any,
) -> AuditItem:
    cat = "save_content"
    label = _CATEGORY_LABELS[cat]
    if not path_str or not path or not path.exists():
        return AuditItem(cat, label, "不满足", evidence=path_str or "(empty)", remedy="set run.ckpt_dir to an existing checkpoint path")

    found_cats: set = set()
    if manifest is not None:
        for entry in manifest.files:
            found_cats.add(entry.category)
    for c in state_files:
        found_cats.add(c)

    if report is not None and report.format in ("torch_dist", "legacy", "mini"):
        if report.format == "mini":
            for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
                if (path / name).is_file():
                    cat_name = name.replace(".pt", "")
                    if cat_name == "model":
                        found_cats.add("model")
                    elif cat_name == "optimizer":
                        found_cats.add("optimizer")
                    elif cat_name == "scheduler":
                        found_cats.add("scheduler")
                    elif cat_name == "rng":
                        found_cats.add("rng")
                    elif cat_name == "dataloader":
                        found_cats.add("dataloader")
        elif (path / "common.pt").is_file() or (path / "metadata.json").is_file():
            found_cats.add("scheduler")
            found_cats.add("rng")

    expected = {"model", "optimizer", "scheduler", "rng", "dataloader"}
    if found_cats >= expected:
        return AuditItem(cat, label, "满足", evidence=f"categories: {', '.join(sorted(found_cats))}")
    if found_cats:
        missing = expected - found_cats
        return AuditItem(cat, label, "部分满足", evidence=f"found: {', '.join(sorted(found_cats))}; missing: {', '.join(sorted(missing))}", remedy=f"save missing state: {', '.join(sorted(missing))}")
    return AuditItem(cat, label, "不满足", evidence=f"no state categories found @ {path}", remedy="ensure checkpoint contains model, optimizer, scheduler, rng, dataloader state")


def _audit_save_path(
    path: Optional[Path],
    path_str: Optional[str],
    report: Any,
) -> AuditItem:
    cat = "save_path"
    label = _CATEGORY_LABELS[cat]
    if not path_str:
        return AuditItem(cat, label, "不满足", evidence="(empty)", remedy="set run.ckpt_dir to an absolute path")
    if not os.path.isabs(path_str):
        return AuditItem(cat, label, "部分满足", evidence=f"relative path: {path_str}", remedy="use an absolute path for run.ckpt_dir")
    if not path or not path.exists():
        return AuditItem(cat, label, "不满足", evidence=f"directory not found: {path_str}", remedy="create the checkpoint directory")
    if report is not None:
        error_codes = {fi.code for fi in report.issues if fi.severity == "error"}
        if "tracker_only" in error_codes:
            return AuditItem(cat, label, "不满足", evidence=f"tracker_only @ {path_str}", remedy="copy full checkpoint directory, not just the tracker file")
    try:
        test_file = path / ".resume_guard_write_test"
        test_file.write_text("test", encoding="utf-8")
        test_file.unlink()
    except Exception:
        return AuditItem(cat, label, "不满足", evidence=f"directory not writable: {path_str}", remedy="fix permissions on checkpoint directory")
    return AuditItem(cat, label, "满足", evidence=f"absolute writable path: {path_str}")


def _audit_restart_autoload(
    config: ResumeGuardConfig,
    path_str: Optional[str],
) -> AuditItem:
    cat = "restart_autoload"
    label = _CATEGORY_LABELS[cat]
    flags = list(config.run.flags)
    launch_script = config.run.launch_script
    script_text: Optional[str] = None
    script_missing = False
    if launch_script:
        script_path = Path(launch_script)
        if script_path.is_file():
            try:
                script_text = script_path.read_text(encoding="utf-8")
            except Exception:
                script_text = None
        else:
            script_missing = True

    bad_flags_found: List[str] = []
    for flag in flags:
        if flag in _COLD_START_FLAGS:
            bad_flags_found.append(flag)
    if script_text:
        for flag in _COLD_START_FLAGS:
            if flag in script_text and flag not in bad_flags_found:
                bad_flags_found.append(flag)

    if bad_flags_found:
        evidence = f"cold-start flags: {', '.join(bad_flags_found)}"
        return AuditItem(cat, label, "不满足", evidence=evidence, remedy=f"remove cold-start flags: {', '.join(bad_flags_found)}")

    load_dir = ""
    save_dir = ""
    flag_list = flags
    if script_text:
        import re
        load_match = re.search(r"--load\s+(\S+)", script_text)
        save_match = re.search(r"--save\s+(\S+)", script_text)
        if load_match:
            load_dir = load_match.group(1)
        if save_match:
            save_dir = save_match.group(1)

    i = 0
    while i < len(flag_list):
        if flag_list[i] == "--load" and i + 1 < len(flag_list):
            load_dir = flag_list[i + 1]
            i += 2
            continue
        if flag_list[i] == "--save" and i + 1 < len(flag_list):
            save_dir = flag_list[i + 1]
            i += 2
            continue
        i += 1

    if not load_dir and not save_dir and not script_text and not flags:
        return AuditItem(cat, label, "待确认", evidence="no launch flags or script to inspect", remedy="provide --load and --save flags or a launch script")

    if script_missing:
        if not load_dir and not save_dir:
            return AuditItem(cat, label, "待确认", evidence=f"launch script not found: {launch_script}", remedy="provide --load and --save flags or a valid launch script path")

    if load_dir and save_dir:
        if load_dir != save_dir:
            return AuditItem(cat, label, "不满足", evidence=f"--load {load_dir} != --save {save_dir}", remedy="align --load and --save to the same path")
        return AuditItem(cat, label, "满足", evidence=f"--load and --save aligned: {load_dir}")
    if not load_dir and save_dir:
        return AuditItem(cat, label, "部分满足", evidence=f"--save {save_dir} but --load missing", remedy="add --load flag matching --save")
    if load_dir and not save_dir:
        return AuditItem(cat, label, "部分满足", evidence=f"--load {load_dir} but --save missing", remedy="add --save flag matching --load")
    return AuditItem(cat, label, "待确认", evidence="no --load or --save found", remedy="provide --load and --save flags")


def _audit_distributed_write(
    path: Optional[Path],
    path_str: Optional[str],
    report: Any,
) -> AuditItem:
    cat = "distributed_write"
    label = _CATEGORY_LABELS[cat]
    if not path_str or not path or not path.exists():
        return AuditItem(cat, label, "待确认", evidence="no checkpoint directory", remedy="set run.ckpt_dir and run training")
    if report is None:
        return AuditItem(cat, label, "待确认", evidence=f"cannot inspect checkpoint @ {path}", remedy="inspect checkpoint format manually")
    if report.damaged:
        error_codes = [fi.code for fi in report.issues if fi.severity == "error"]
        return AuditItem(cat, label, "不满足", evidence=f"damaged: {', '.join(error_codes)} @ {path}", remedy="fix checkpoint integrity before resume")
    if report.async_save:
        return AuditItem(cat, label, "部分满足", evidence=f"async_save detected @ {path}", remedy="ensure async save has flushed before resume")
    if report.expected_ranks > 0 and report.found_ranks >= report.expected_ranks:
        return AuditItem(cat, label, "满足", evidence=f"shards complete: {report.found_ranks}/{report.expected_ranks} @ {path}")
    if report.format in ("mini", "legacy") and not report.damaged:
        return AuditItem(cat, label, "满足", evidence=f"format={report.format} @ {path}")
    return AuditItem(cat, label, "待确认", evidence=f"shard status unknown @ {path}", remedy="verify all ranks wrote their shards")


def _audit_data_resume(
    config: ResumeGuardConfig,
    path: Optional[Path],
    manifest: Any,
    state_files: Dict[str, List[str]],
) -> AuditItem:
    cat = "data_resume"
    label = _CATEGORY_LABELS[cat]
    if not path or not path.exists():
        return AuditItem(cat, label, "待确认", evidence="no checkpoint directory", remedy="set run.ckpt_dir")

    if manifest is not None and manifest.data_position:
        problems = validate_data_position(manifest.data_position)
        if not problems:
            return AuditItem(cat, label, "满足", evidence=f"manifest data_position valid @ {path}")

    has_dataloader = "dataloader" in state_files
    if not has_dataloader:
        for p in path.iterdir():
            if p.is_file() and ("dataloader" in p.name.lower() or "data_iterator" in p.name.lower()):
                has_dataloader = True
                break

    if has_dataloader:
        return AuditItem(cat, label, "部分满足", evidence=f"state file exists but position not validated by manifest @ {path}", remedy="capture data position in manifest for lossless data resume")

    num_workers = config.identity.num_workers
    if num_workers > 0:
        return AuditItem(cat, label, "不满足", evidence=f"num_workers={num_workers} but no dataloader state @ {path}", remedy="save dataloader state with worker positions")

    return AuditItem(cat, label, "待确认", evidence=f"no data resume evidence @ {path}", remedy="save dataloader state for lossless resume")


def _audit_fallback(config: ResumeGuardConfig) -> AuditItem:
    cat = "fallback"
    label = _CATEGORY_LABELS[cat]
    launch_script = config.run.launch_script
    if not launch_script:
        return AuditItem(cat, label, "待确认", evidence="no launch script configured", remedy="set run.launch_script to a valid bash script path")
    script_path = Path(launch_script)
    if not script_path.is_file():
        return AuditItem(cat, label, "待确认", evidence=f"launch script not found: {launch_script}", remedy="create the launch script or fix the path")
    try:
        text = script_path.read_text(encoding="utf-8")
    except Exception as exc:
        return AuditItem(cat, label, "待确认", evidence=f"cannot read launch script: {exc}", remedy="check file permissions")

    has_pipefail = "set -o pipefail" in text or "set -eo pipefail" in text or "set -euo pipefail" in text
    has_source_env = "source set_env.sh" in text or ". set_env.sh" in text
    has_errexit = "set -e" in text or "set -eu" in text or "set -eo" in text

    if has_pipefail:
        if has_source_env:
            source_idx = text.find("source set_env.sh")
            if source_idx < 0:
                source_idx = text.find(". set_env.sh")
            pipefail_idx = text.find("set -o pipefail")
            if pipefail_idx < 0:
                pipefail_idx = text.find("set -eo pipefail")
            if pipefail_idx < 0:
                pipefail_idx = text.find("set -euo pipefail")
            if source_idx >= 0 and pipefail_idx >= 0 and source_idx < pipefail_idx:
                return AuditItem(
                    cat, label, "部分满足",
                    evidence=f"source set_env.sh appears before pipefail @ {launch_script}",
                    remedy="add 'set -eo pipefail' after 'source set_env.sh' to restore errexit",
                )
        return AuditItem(cat, label, "满足", evidence=f"pipefail present @ {launch_script}")

    if has_source_env and has_errexit and not has_pipefail:
        return AuditItem(
            cat, label, "不满足",
            evidence=f"set_env.sh sourced with errexit but no pipefail; crashes swallowed, no platform reschedule @ {launch_script}",
            remedy="add 'set -eo pipefail' after 'source set_env.sh'",
        )

    return AuditItem(cat, label, "不满足", evidence=f"pipefail missing @ {launch_script}", remedy="add 'set -eo pipefail' to the launch script")
