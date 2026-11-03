from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .config import IdentityConfig, PolicyConfig
from .policy import Decision, Issue, evaluate_issues

LEGACY_CKPT = "model_optim_rng.pt"
KNOWN_FORMATS = ("torch_dist", "legacy", "mini", "empty", "unknown")
RESHARDABLE = ("fully_reshardable",)


@dataclass(frozen=True)
class FormatIssue:
    code: str
    message: str
    severity: str = "warn"
    evidence: str = ""

    def to_issue(self) -> Issue:
        return Issue(
            code=self.code,
            message=self.message,
            severity=self.severity,
            category="format",
            evidence=self.evidence,
        )


@dataclass
class FormatReport:
    path: str = ""
    format: str = "unknown"
    sharding_type: str = ""
    saved_topology: Dict[str, Any] = field(default_factory=dict)
    expected_ranks: int = 0
    found_ranks: int = 0
    shard_files: List[str] = field(default_factory=list)
    async_save: bool = False
    tracker_present: bool = False
    iteration: Optional[int] = None
    issues: List[FormatIssue] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def damaged(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def ok(self) -> bool:
        return not self.damaged

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "sharding_type": self.sharding_type,
            "saved_topology": dict(self.saved_topology),
            "expected_ranks": self.expected_ranks,
            "found_ranks": self.found_ranks,
            "shard_files": list(self.shard_files),
            "async_save": self.async_save,
            "tracker_present": self.tracker_present,
            "iteration": self.iteration,
            "damaged": self.damaged,
            "issues": [
                {"code": i.code, "message": i.message, "severity": i.severity, "evidence": i.evidence}
                for i in self.issues
            ],
            "meta": _jsonable(dict(self.meta)),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _load_torch_file(path: Path) -> Any:
    if not _torch_available():
        return None
    try:
        import torch

        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None


def _read_json(path: Path) -> Optional[Mapping[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, Mapping) else None


def _resolve_ckpt(ckpt_dir: str | Path) -> Path:
    path = Path(ckpt_dir)
    if not path.exists():
        return path
    if path.is_file():
        return path.parent
    latest = _latest_iter_dir(path)
    if latest is not None and _looks_like_checkpoint(latest):
        return latest
    return path


def _latest_iter_dir(ckpt_dir: Path) -> Optional[Path]:
    marker = ckpt_dir / "latest_checkpointed_iteration.txt"
    if marker.is_file():
        try:
            value = marker.read_text(encoding="utf-8").strip()
        except OSError:
            value = ""
        if value.isdigit():
            candidate = ckpt_dir / f"iter_{int(value):07d}"
            if candidate.is_dir():
                return candidate
            bare = ckpt_dir / f"iter_{int(value)}"
            if bare.is_dir():
                return bare
    matches = sorted(
        (p for p in ckpt_dir.glob("iter_*") if p.is_dir()),
        key=_iter_key,
    )
    return matches[-1] if matches else None


def _iter_key(path: Path) -> int:
    match = re.search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def _looks_like_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    for name in ("model.pt", "common.pt", "metadata.json", LEGACY_CKPT):
        if (path / name).exists():
            return True
    if any(path.glob("*.distcp")):
        return True
    return any(path.glob("mp_rank_*"))


def _detect_format(path: Path) -> str:
    if not path.exists():
        return "empty"
    if (path / "model.pt").is_file() or (path / "optimizer.pt").is_file():
        return "mini"
    if (path / "common.pt").is_file() or (path / "metadata.json").is_file():
        return "torch_dist"
    if list(path.glob("*.distcp")):
        return "torch_dist"
    if any(path.glob("mp_rank_*")):
        return "legacy"
    return "unknown"


def _extract_metadata(path: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for name in ("metadata.json", "topology.json", "content_metadata.json"):
        payload = _read_json(path / name)
        if payload:
            meta.update(payload)
    common = _load_torch_file(path / "common.pt") if (path / "common.pt").is_file() else None
    if isinstance(common, Mapping):
        for key in ("content_metadata", "sharding_type", "args"):
            if key in common:
                meta[key] = common[key]
        if "args" in common:
            args = common["args"]
            meta["args_dict"] = _namespace_to_dict(args)
    if "content_metadata" in meta and isinstance(meta["content_metadata"], Mapping):
        content = meta["content_metadata"]
        meta.setdefault("sharding_type", content.get("sharding_type"))
        meta.setdefault("distrib_optim_sharding_type", content.get("distrib_optim_sharding_type"))
        meta.setdefault("world_size", content.get("world_size"))
    if "args" in meta:
        meta["args_dict"] = _namespace_to_dict(meta.pop("args"))
    return meta


def _namespace_to_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    return {}


def _sharding_type(meta: Mapping[str, Any]) -> str:
    for key in (
        "distrib_optim_sharding_type",
        "sharding_type",
        "optim_sharding_type",
    ):
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    content = meta.get("content_metadata")
    if isinstance(content, Mapping):
        value = content.get("distrib_optim_sharding_type") or content.get("sharding_type")
        if isinstance(value, str):
            return value
    return ""


def _saved_topology(meta: Mapping[str, Any]) -> Dict[str, Any]:
    args = meta.get("args_dict") or {}
    mapping = {
        "tp": ("tensor_model_parallel_size", "tp"),
        "pp": ("pipeline_model_parallel_size", "pp"),
        "cp": ("context_parallel_size", "cp"),
        "dp": ("data_parallel_size", "dp"),
        "world_size": ("world_size",),
    }
    topology: Dict[str, Any] = {}
    for target, keys in mapping.items():
        for key in keys:
            value = args.get(key, meta.get(key))
            if isinstance(value, int) and value > 0:
                topology[target] = value
                break
    return topology


def _collect_shards(path: Path) -> List[str]:
    shards: List[str] = []
    shards.extend(sorted(p.name for p in path.glob("*.distcp")))
    shards.extend(sorted(p.name for p in path.glob("mp_rank_*") if p.is_dir()))
    shards.extend(sorted(p.name for p in path.glob("*.pt") if p.name == LEGACY_CKPT))
    return shards


def _count_rank_dirs(path: Path) -> int:
    return sum(1 for p in path.glob("mp_rank_*") if p.is_dir())


def _count_distcp_entries(path: Path) -> int:
    total = 0
    for marker in path.glob("*.distcp"):
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            total = max(total, 1)
            continue
        if isinstance(data, Mapping) and isinstance(data.get("shards"), list):
            total += len(data["shards"])
        else:
            total += 1
    return total


def inspect_checkpoint(
    ckpt_dir: str | Path,
    expected_topology: Optional[IdentityConfig | Mapping[str, Any]] = None,
) -> FormatReport:
    path = _resolve_ckpt(ckpt_dir)
    report = FormatReport(path=str(path), format=_detect_format(path))
    if not path.exists():
        report.issues.append(
            FormatIssue("ckpt_missing", "checkpoint directory not found", "error", str(path))
        )
        return report
    if report.format == "empty":
        report.issues.append(
            FormatIssue("ckpt_empty", "no checkpoint payload found", "error", str(path))
        )
        return report
    if report.format == "mini":
        _inspect_mini(path, report)
        return report
    meta = _extract_metadata(path)
    report.meta = meta
    report.sharding_type = _sharding_type(meta)
    report.saved_topology = _saved_topology(meta)
    report.async_save = _detect_async_save(path, meta)
    report.iteration = _read_iteration(path)
    report.tracker_present = _detect_tracker(path)
    report.shard_files = _collect_shards(path)
    report.found_ranks = max(_count_rank_dirs(path), _count_distcp_entries(path))
    report.expected_ranks = _expected_ranks(report.saved_topology)
    _check_integrity(report)
    if expected_topology is not None:
        _check_topology(report, expected_topology)
    return report


def _inspect_mini(path: Path, report: FormatReport) -> None:
    present = [
        name
        for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt")
        if (path / name).is_file()
    ]
    report.shard_files = present
    report.expected_ranks = 1
    report.found_ranks = 1
    for name in ("model.pt", "optimizer.pt", "scheduler.pt", "rng.pt", "dataloader.pt"):
        target = path / name
        if target.is_file() and target.stat().st_size == 0:
            report.issues.append(
                FormatIssue("zero_byte_shard", f"empty state file: {name}", "error", str(target))
            )
    if "model.pt" not in present:
        report.issues.append(
            FormatIssue("model_missing", "model state file missing", "error", str(path))
        )


def _expected_ranks(topology: Mapping[str, Any]) -> int:
    if topology.get("world_size"):
        return int(topology["world_size"])
    product = 1
    for key in ("tp", "pp", "cp", "dp"):
        product *= int(topology.get(key, 1) or 1)
    return product


def _read_iteration(path: Path) -> Optional[int]:
    marker = path.parent / "latest_checkpointed_iteration.txt"
    if not marker.is_file():
        marker = path / "latest_checkpointed_iteration.txt"
    if marker.is_file():
        try:
            return int(marker.read_text(encoding="utf-8").strip())
        except Exception:
            return None
    match = re.search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else None


def _detect_async_save(path: Path, meta: Mapping[str, Any]) -> bool:
    args = meta.get("args_dict") or {}
    if bool(args.get("async_save")):
        return True
    if bool(meta.get("async_save")):
        return True
    return any("async" in p.name.lower() for p in path.glob("*"))


def _detect_tracker(path: Path) -> bool:
    return (path / "latest_checkpointed_iteration.txt").is_file() and not any(
        p.is_dir() and p.name.startswith("iter_") for p in path.iterdir()
    )


def _check_integrity(report: FormatReport) -> None:
    if report.format == "legacy" and report.found_ranks == 0:
        report.issues.append(
            FormatIssue(
                "shard_missing",
                "legacy checkpoint has no mp_rank_* shard directories",
                "error",
                report.path,
            )
        )
    if report.expected_ranks and report.found_ranks and report.found_ranks < report.expected_ranks:
        report.issues.append(
            FormatIssue(
                "shard_incomplete",
                f"found {report.found_ranks} shards but topology requires {report.expected_ranks}",
                "error",
                report.path,
            )
        )
    if report.tracker_present:
        report.issues.append(
            FormatIssue(
                "tracker_only",
                "only latest_checkpointed_iteration.txt present; base tracker may have been copied into save dir",
                "error",
                report.path,
            )
        )
    if report.async_save:
        report.issues.append(
            FormatIssue(
                "async_save",
                "async_save detected; manifest capture time may not match checkpoint flush time",
                "warn",
                report.path,
            )
        )
    if report.format == "unknown":
        report.issues.append(
            FormatIssue("unknown_format", "unrecognized checkpoint layout", "error", report.path)
        )


def _check_topology(
    report: FormatReport,
    expected: IdentityConfig | Mapping[str, Any],
) -> None:
    current = {
        key: int(_get(expected, key, 1))
        for key in ("tp", "pp", "cp", "dp", "world_size")
    }
    saved = report.saved_topology or {}
    changed = [
        key
        for key in ("tp", "pp", "cp", "dp", "world_size")
        if key in saved and saved[key] != current.get(key)
    ]
    if not changed:
        return
    evidence = f"saved={saved} current={current}"
    if report.format == "legacy":
        report.issues.append(
            FormatIssue(
                "topology_incompatible",
                "legacy torch checkpoint is bound to its original parallel topology",
                "error",
                evidence,
            )
        )
    elif report.sharding_type and report.sharding_type not in RESHARDABLE:
        report.issues.append(
            FormatIssue(
                "optimizer_not_reshardable",
                f"optimizer sharding_type={report.sharding_type} cannot be resharded across topologies",
                "error",
                evidence,
            )
        )
    else:
        report.issues.append(
            FormatIssue(
                "reshard_required",
                "topology changed; torch_dist checkpoint must be reshared before resume",
                "warn",
                evidence,
            )
        )


def _get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def evaluate_format(
    report: FormatReport,
    policy: Optional[PolicyConfig] = None,
) -> Decision:
    return evaluate_issues([issue.to_issue() for issue in report.issues], policy)


def shard_summary(report: FormatReport) -> str:
    return (
        f"format={report.format} sharding={report.sharding_type or 'unknown'} "
        f"ranks={report.found_ranks}/{report.expected_ranks} "
        f"async_save={report.async_save} tracker_only={report.tracker_present}"
    )