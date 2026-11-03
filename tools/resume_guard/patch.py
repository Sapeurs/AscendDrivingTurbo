from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .config import ResumeGuardConfig


@dataclass
class PatchResult:
    files: Dict[str, str]
    diff: str
    notes: List[str]
    actions: List[str]
    code_patch_enabled: bool


_COLD_START_FLAGS = frozenset({
    "--no-load-optim",
    "--no-load-rng",
    "--no-save-optim",
    "--no-save-rng",
    "--no-save",
    "--finetune",
})


def build_patch(
    config: ResumeGuardConfig,
    diagnose_result: Any = None,
    audit_result: Any = None,
    allow_code_patch: bool = False,
) -> PatchResult:
    files: Dict[str, str] = {}
    notes: List[str] = []
    actions: List[str] = []

    guard = _build_guard_sh(config)
    files["guard.sh"] = guard
    actions.append("added set -eo pipefail guard")

    launch_diff, launch_actions = _build_launch_diff(config)
    files["launch_args.diff"] = launch_diff
    actions.extend(launch_actions)

    yaml_content = _build_yaml_fixes(config)
    files["resume_guard.fixes.yaml"] = yaml_content
    actions.append("emitted resume_guard.fixes.yaml")

    if allow_code_patch:
        files["worker_rng_patch.py"] = _build_worker_rng_patch()
        actions.append("emitted worker RNG patch")
    else:
        notes.append("python source patch skipped; pass --allow-code-patch to emit worker_rng_patch.py")

    if diagnose_result is not None:
        for s in getattr(diagnose_result, "suggestions", []):
            if s and s not in notes:
                notes.append(s)
    if audit_result is not None:
        for item in getattr(audit_result, "items", []):
            remedy = getattr(item, "remedy", "")
            if remedy and remedy not in notes:
                notes.append(remedy)

    diff_parts = [launch_diff]
    for name, content in sorted(files.items()):
        if name == "launch_args.diff":
            continue
        diff_parts.append(_new_file_diff(name, content))
    full_diff = "\n".join(diff_parts)

    return PatchResult(
        files=files,
        diff=full_diff,
        notes=notes,
        actions=actions,
        code_patch_enabled=allow_code_patch,
    )


def write_patch(result: PatchResult, out_dir: str | Path) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mapping: Dict[str, str] = {}
    for name, content in result.files.items():
        if ".." in name or Path(name).is_absolute():
            raise ValueError(f"refusing to write file with unsafe path: {name}")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        mapping[name] = str(target.resolve())
    diff_path = out / "patch.diff"
    diff_path.write_text(result.diff, encoding="utf-8")
    mapping["patch.diff"] = str(diff_path.resolve())
    return mapping


def _build_guard_sh(config: ResumeGuardConfig) -> str:
    ckpt_dir = config.run.ckpt_dir
    lines = [
        "#!/usr/bin/env bash",
        "set -o pipefail",
        "set -e",
        "",
        "# set_env.sh may disable errexit; restore strict mode afterwards",
        "if [ -f set_env.sh ]; then",
        "    set +e",
        "    source set_env.sh",
        "    set -eo pipefail",
        "fi",
        "",
    ]
    if ckpt_dir:
        quoted = _shell_quote(ckpt_dir)
        lines.append("# Guard: ensure the checkpoint directory exists and is writable")
        lines.append(f"if [ ! -d {quoted} ]; then")
        lines.append(f'    echo "WARN: checkpoint dir {quoted} missing; creating" >&2')
        lines.append(f"    mkdir -p {quoted}")
        lines.append("fi")
        lines.append(f'if [ ! -w {quoted} ]; then echo "ERROR: checkpoint dir {quoted} is not writable" >&2; exit 1; fi')
    else:
        lines.append("# TODO: set run.ckpt_dir in config to enable checkpoint directory guard")
    lines.append("")
    return "\n".join(lines)


def _build_launch_diff(config: ResumeGuardConfig) -> tuple:
    flags = list(config.run.flags)
    ckpt_dir = config.run.ckpt_dir
    actions: List[str] = []

    orig_lines: List[str] = []
    fixed_lines: List[str] = []

    removed: List[str] = []
    i = 0
    while i < len(flags):
        flag = flags[i]
        if flag in _COLD_START_FLAGS:
            removed.append(flag)
            orig_lines.append(f"  {flag}")
            actions.append(f"removed cold-start flag {flag}")
            i += 1
            continue
        if flag in ("--load", "--save") and i + 1 < len(flags):
            orig_lines.append(f"  {flag} {flags[i+1]}")
            fixed_lines.append(f"  {flag} {flags[i+1]}")
            i += 2
            continue
        orig_lines.append(f"  {flag}")
        fixed_lines.append(f"  {flag}")
        i += 1

    has_load = any(line.strip().startswith("--load") for line in fixed_lines)
    has_save = any(line.strip().startswith("--save") for line in fixed_lines)

    load_val = ""
    save_val = ""
    for line in fixed_lines:
        stripped = line.strip()
        if stripped.startswith("--load "):
            load_val = stripped.split(None, 1)[1]
        if stripped.startswith("--save "):
            save_val = stripped.split(None, 1)[1]

    if ckpt_dir:
        if not has_load:
            fixed_lines.append(f"  --load {ckpt_dir}")
            actions.append(f"added --load {ckpt_dir}")
        if not has_save:
            fixed_lines.append(f"  --save {ckpt_dir}")
            actions.append(f"added --save {ckpt_dir}")
        if has_load and has_save and load_val != save_val:
            actions.append(f"aligned --load with --save to {ckpt_dir}")
            fixed_lines = [l for l in fixed_lines if not l.strip().startswith("--load ") and not l.strip().startswith("--save ")]
            fixed_lines.append(f"  --load {ckpt_dir}")
            fixed_lines.append(f"  --save {ckpt_dir}")

    if not flags and not ckpt_dir:
        notes_extra = ["no launch flags were configured; emitting canonical suggested block"]
        fixed_lines = []
        if ckpt_dir:
            fixed_lines.append(f"  --load {ckpt_dir}")
            fixed_lines.append(f"  --save {ckpt_dir}")
    else:
        notes_extra = []

    diff_lines = [
        "--- launch_args.orig",
        "+++ launch_args.fixed",
        "@@ -1,{orig} +1,{fixed} @@".format(
            orig=max(len(orig_lines), 1),
            fixed=max(len(fixed_lines), 1),
        ),
    ]
    for line in orig_lines:
        diff_lines.append(f"-{line}")
    for line in fixed_lines:
        diff_lines.append(f"+{line}")
    if not orig_lines and not fixed_lines:
        diff_lines.append("+# (no flags configured)")

    diff_text = "\n".join(diff_lines) + "\n"
    return diff_text, actions


def _build_yaml_fixes(config: ResumeGuardConfig) -> str:
    data: Dict[str, Any] = {
        "run": {
            "ckpt_dir": config.run.ckpt_dir,
            "ckpt_format": config.run.ckpt_format,
        },
        "identity": {
            "seed_offset": config.identity.seed_offset,
            "world_size": config.identity.world_size,
            "tp": config.identity.tp,
            "pp": config.identity.pp,
            "cp": config.identity.cp,
            "dp": config.identity.dp,
            "num_workers": config.identity.num_workers,
            "micro_batch_size": config.identity.micro_batch_size,
            "global_batch_size": config.identity.global_batch_size,
            "accum_steps": config.identity.accum_steps,
            "data_version": config.identity.data_version,
        },
        "policy": {
            "on_mismatch": config.policy.on_mismatch,
            "target_level": config.policy.target_level,
        },
        "verify": {
            "steps": config.verify.steps,
        },
    }
    return yaml.safe_dump(data, sort_keys=True, default_flow_style=False)


def _build_worker_rng_patch() -> str:
    return '''\
"""
Worker RNG seed patch for lossless resume.

Usage in DataLoader setup:
    from resume_guard.rng import derive_worker_seed
    from worker_rng_patch import make_worker_init_fn
    loader = DataLoader(..., worker_init_fn=make_worker_init_fn(base_seed))
"""
from resume_guard.rng import derive_worker_seed


def seed_worker(
    worker_id: int,
    base_seed: int,
    cycle: int = 0,
    epoch: int = 0,
) -> int:
    """Derive a deterministic per-worker seed."""
    return derive_worker_seed(base_seed, worker_id, cycle, epoch)


def make_worker_init_fn(base_seed: int, cycle: int = 0, epoch: int = 0):
    """Return a worker_init_fn that seeds random, numpy, and torch."""
    import random
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    def _init(worker_id: int) -> None:
        seed = seed_worker(worker_id, base_seed, cycle, epoch)
        random.seed(seed)
        if np is not None:
            np.random.seed(seed)
        if torch is not None:
            torch.manual_seed(seed)

    return _init
'''


def _new_file_diff(name: str, content: str) -> str:
    lines = content.splitlines(keepends=True)
    diff_lines = [
        f"--- /dev/null",
        f"+++ b/{name}",
        f"@@ -0,0 +1,{len(lines)} @@",
    ]
    for line in lines:
        diff_lines.append(f"+{line.rstrip()}")
    return "\n".join(diff_lines)


def _shell_quote(s: str) -> str:
    if all(c.isalnum() or c in "._-/" for c in s):
        return s
    return "'" + s.replace("'", "'\\''") + "'"
