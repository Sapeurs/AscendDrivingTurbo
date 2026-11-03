from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, get_type_hints

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class RunConfig:
    framework: str = "megatron"
    ckpt_dir: str = ""
    save_interval: int = 20
    ckpt_format: str = "torch_dist"
    launch_script: str = ""
    load_dir: str = ""
    flags: List[str] = field(default_factory=list)


@dataclass
class IdentityConfig:
    seed_offset: int = 0
    world_size: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    dp: int = 1
    num_workers: int = 0
    micro_batch_size: int = 1
    global_batch_size: int = 1
    accum_steps: int = 1
    data_version: str = ""


@dataclass
class PlatformConfig:
    profile: str = "cpu"
    rng_backend: str = "cpu"
    deterministic: bool = False
    offload: bool = False
    vram_estimate_mb: int = 0


@dataclass
class AdaptersConfig:
    backend: str = "auto"
    dataposition: str = "auto"
    rng: str = "auto"


@dataclass
class PolicyConfig:
    on_mismatch: str = "warn"
    target_level: str = "L0"


@dataclass
class VerifyConfig:
    steps: int = 200
    report: str = "resume_report.md"


@dataclass
class ResumeGuardConfig:
    run: RunConfig = field(default_factory=RunConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    platform: PlatformConfig = field(default_factory=PlatformConfig)
    adapters: AdaptersConfig = field(default_factory=AdaptersConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)

    def to_dict(self) -> Dict[str, Any]:
        return _to_plain(self)

    def validate(self) -> None:
        _validate_framework(self.run.framework)
        if self.run.save_interval <= 0:
            raise ConfigError("run.save_interval must be > 0")
        if self.run.ckpt_format not in ("torch_dist", "legacy"):
            raise ConfigError("run.ckpt_format must be one of: torch_dist, legacy")
        for name in (
            "world_size",
            "tp",
            "pp",
            "cp",
            "dp",
            "micro_batch_size",
            "global_batch_size",
            "accum_steps",
        ):
            value = getattr(self.identity, name)
            if value <= 0:
                raise ConfigError(f"identity.{name} must be > 0")
        if self.identity.num_workers < 0:
            raise ConfigError("identity.num_workers must be >= 0")
        if self.identity.seed_offset < 0:
            raise ConfigError("identity.seed_offset must be >= 0")
        expected_shards = (
            self.identity.tp
            * self.identity.pp
            * self.identity.cp
            * self.identity.dp
        )
        if expected_shards > self.identity.world_size:
            raise ConfigError(
                "identity.tp*pp*cp*dp must not exceed identity.world_size"
            )
        if self.platform.profile not in ("gpu", "cpu"):
            raise ConfigError("platform.profile must be one of: gpu, cpu")
        if self.platform.rng_backend not in ("cuda", "cpu"):
            raise ConfigError("platform.rng_backend must be one of: cuda, cpu")
        if self.platform.vram_estimate_mb < 0:
            raise ConfigError("platform.vram_estimate_mb must be >= 0")
        for name in ("backend", "dataposition", "rng"):
            value = getattr(self.adapters, name)
            if value not in ("auto",) and not _valid_hook(value):
                raise ConfigError(
                    f"adapters.{name} must be 'auto', a built-in name, or custom:<module>:<func>"
                )
        if self.policy.on_mismatch not in ("refuse", "degrade", "warn"):
            raise ConfigError("policy.on_mismatch must be one of: refuse, degrade, warn")
        if self.policy.target_level not in ("L0", "L1", "L2"):
            raise ConfigError("policy.target_level must be one of: L0, L1, L2")
        if self.verify.steps <= 0:
            raise ConfigError("verify.steps must be > 0")


_BUILTIN_ADAPTERS = {
    "backend": {"megatron", "mini"},
    "dataposition": {"savable", "megatron", "mini"},
    "rng": {"megatron", "cpu", "mini"},
}


def _valid_hook(value: str) -> bool:
    if value in ("megatron", "mini", "savable", "cpu"):
        return True
    if not value.startswith("custom:"):
        return False
    parts = value.split(":")
    return len(parts) == 3 and all(parts[1:])


def _validate_framework(value: str) -> None:
    if value in ("megatron", "mini"):
        return
    if value.startswith("custom:") and _valid_hook(value):
        return
    raise ConfigError(
        "run.framework must be 'megatron', 'mini', or 'custom:<module>:<func>'"
    )


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _coerce_scalar(field_type: Any, value: Any, path: str) -> Any:
    if field_type is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{path} must be a boolean, got {type(value).__name__}")
    if field_type is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path} must be an integer, got {type(value).__name__}")
        return value
    if field_type is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a string, got {type(value).__name__}")
        return value
    return value


def _merge_dataclass(cls: Any, data: Any, prefix: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{prefix or 'config'} must be a mapping")
    hints = get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(
            f"unknown config key(s) under '{prefix or 'root'}': {', '.join(unknown)}"
        )
    kwargs: Dict[str, Any] = {}
    for name, f in known.items():
        if name not in data:
            continue
        path = f"{prefix}.{name}" if prefix else name
        resolved = hints.get(name, f.type)
        if is_dataclass(resolved):
            kwargs[name] = _merge_dataclass(resolved, data[name], path)
        else:
            kwargs[name] = data[name]
    instance = cls(**kwargs)
    for f in fields(instance):
        path = f"{prefix}.{f.name}" if prefix else f.name
        value = getattr(instance, f.name)
        if is_dataclass(value):
            continue
        if f.name == "flags":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ConfigError(f"{path} must be a list of strings")
            continue
        setattr(instance, f.name, _coerce_scalar(hints.get(f.name, f.type), value, path))
    return instance


def from_dict(data: Optional[Mapping[str, Any]]) -> ResumeGuardConfig:
    cfg = _merge_dataclass(ResumeGuardConfig, data or {}, "")
    cfg.validate()
    return cfg


def load_config(path: Optional[str | Path]) -> ResumeGuardConfig:
    if path is None:
        return from_dict({})
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"config file not found: {file_path}")
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {file_path}: {exc}") from exc
    return from_dict(raw or {})