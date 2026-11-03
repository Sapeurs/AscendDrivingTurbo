from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config import ConfigError, ResumeGuardConfig, load_config
from .policy import EXIT_RUNTIME, Decision


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ConfigError(f"argument error: {message}")


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="resume_guard",
        description="Lossless checkpoint-resume audit and verification toolkit",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("diagnose", "audit", "manifest", "patch", "verify"),
        help="Operation to run",
    )
    parser.add_argument("--steps", type=int, default=None, help="Replay steps for verify")
    parser.add_argument(
        "--allow-code-patch",
        action="store_true",
        help="Allow patch mode to emit Python source patches",
    )
    parser.add_argument("--ckpt-dir", default=None, help="Override run.ckpt_dir")
    parser.add_argument("--out-dir", default=None, help="Override report/output directory")
    return parser


def _resolve_ckpt(config: ResumeGuardConfig, override: Optional[str]) -> str:
    return override if override else config.run.ckpt_dir


def _manifest_mode(config: ResumeGuardConfig, ckpt_dir: str, out_dir: Optional[str]) -> Decision:
    from .adapters import make_backend
    from .identity import Identity
    from .manifest import CATEGORIES, ResumeManifest, build_file_entries

    if not ckpt_dir:
        raise RuntimeError("ckpt_dir is required for manifest mode")
    backend = make_backend(config)
    root = Path(ckpt_dir)
    target = backend.find_latest(root) or root
    try:
        backend.load(target)
    except Exception as exc:
        print(f"warning: could not load state for data position: {exc}", file=sys.stderr)
    files_by_category = backend.state_files(target)
    if not any(files_by_category.values()):
        raise RuntimeError(f"no checkpoint state files found under {target}")
    entries = []
    for category in CATEGORIES:
        paths = files_by_category.get(category) or []
        if paths:
            entries.extend(build_file_entries(root, category, paths))
    identity = Identity.from_config(config.identity)
    manifest = ResumeManifest(
        identity=identity.to_dict(),
        identity_fingerprint=identity.fingerprint(),
        data_position=backend.data_position(),
        files=entries,
        ckpt_format=config.run.ckpt_format,
        tool_version=__version__,
    ).finalize()
    written = manifest.write(out_dir or root)
    print(f"manifest: {written['manifest']}")
    print(f"digest:   {written['digest']}")
    print(f"content_hash: {manifest.content_hash}")
    print(f"categories: {', '.join(sorted({entry.category for entry in entries}))}")
    return Decision(status="ok", target_level=config.policy.target_level)


def _diagnose_mode(config: ResumeGuardConfig, ckpt_dir: str, out_dir: Optional[str]) -> Decision:
    from .diagnose import diagnose, write_diagnose_report

    result = diagnose(config, ckpt_dir or None)
    report = write_diagnose_report(
        result, Path(out_dir or ".") / "diagnose_report.md"
    )
    print(f"diagnose status: {result.decision.status} (exit {result.decision.exit_code})")
    for check in result.checks:
        print(f"  {check.name:12s} {check.status:7s} {check.evidence}")
    print(f"report: {report}")
    return result.decision


def _audit_mode(config: ResumeGuardConfig, ckpt_dir: str, out_dir: Optional[str]) -> Decision:
    from .audit import audit, write_audit_report

    result = audit(config, ckpt_dir or None)
    report = write_audit_report(result, Path(out_dir or ".") / "audit_report.md")
    print(f"audit status: {result.decision.status} (exit {result.decision.exit_code})")
    for item in result.items:
        print(f"  {item.category:18s} {item.status}")
    satisfied, applicable = result.score
    print(f"score: {satisfied}/{applicable} satisfied")
    print(f"report: {report}")
    return result.decision


def _patch_mode(config: ResumeGuardConfig, out_dir: Optional[str], allow_code: bool) -> Decision:
    from .patch import build_patch, write_patch

    result = build_patch(config, allow_code_patch=allow_code)
    written = write_patch(result, Path(out_dir or ".") / "resume_guard_patch")
    print(f"patch actions: {len(result.actions)}")
    for action in result.actions:
        print(f"  - {action}")
    for name, path in written.items():
        print(f"  {name}: {path}")
    return Decision(status="ok", target_level=config.policy.target_level)


def _verify_mode(
    config: ResumeGuardConfig,
    ckpt_dir: str,
    steps: Optional[int],
    out_dir: Optional[str],
) -> Decision:
    from .verify import verify

    if not ckpt_dir:
        raise RuntimeError("ckpt_dir is required for verify mode")
    report_path = Path(out_dir) / config.verify.report if out_dir else Path(config.verify.report)
    result = verify(config, steps=steps, ckpt_dir=ckpt_dir, report_path=report_path)
    print(f"verify achieved: {result.achieved_level or 'none'}")
    print(f"decision: {result.decision.status} (exit {result.decision.exit_code})")
    print(f"cpu_fallback: {result.platform.used_fallback} ({result.platform.reason})")
    for line in result.attribution:
        print(f"  attribution: {line}")
    print(f"report: {result.report_path}")
    return result.decision


def run(args: argparse.Namespace) -> Decision:
    config = load_config(args.config)
    ckpt_dir = _resolve_ckpt(config, args.ckpt_dir)
    if args.mode == "manifest":
        return _manifest_mode(config, ckpt_dir, args.out_dir)
    if args.mode == "diagnose":
        return _diagnose_mode(config, ckpt_dir, args.out_dir)
    if args.mode == "audit":
        return _audit_mode(config, ckpt_dir, args.out_dir)
    if args.mode == "patch":
        return _patch_mode(config, args.out_dir, args.allow_code_patch)
    return _verify_mode(config, ckpt_dir, args.steps, args.out_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        decision = run(args)
        return decision.exit_code
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_RUNTIME
    except Exception as exc:
        print(f"runtime error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main())