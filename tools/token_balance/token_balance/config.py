"""YAML configuration: defaults, parsing and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .errors import ConfigError
from .registry import is_custom

VALID_MODES = ("diagnose", "estimate", "calibrate", "plan", "verify")
VALID_FORMATS = ("jsonl", "parquet")
VALID_BALANCE_MODES = ("offline", "streaming")
VALID_CALIBRATION_MODELS = ("multiplicative", "linear")
STRATA_KEYS = ("dataset", "modality", "res_bucket", "frame_bucket")


@dataclass
class SchemaConfig:
    text_field: str = "text"
    image_field: str = "images"
    video_field: str = "videos"
    id_field: str = "id"
    token_count_field: str = "token_count"
    real_tokens_field: str = "tokens_real"
    resolution_key: str = "resolution"
    frames_key: str = "frames"
    timestamps_key: str = "timestamps"
    dataset_field: str = "dataset"


@dataclass
class MediaConfig:
    root: str = ""
    loader: str = "local"


@dataclass
class DataConfig:
    path: str = ""
    format: str = "jsonl"
    schema: SchemaConfig = field(default_factory=SchemaConfig)
    media: MediaConfig = field(default_factory=MediaConfig)


@dataclass
class ProxyConfig:
    patch_size: int = 16
    merge_size: int = 2
    temporal_patch_size: int = 2
    min_pixels: int = 3136
    max_pixels: int = 12845056
    image_resolution_cap: Optional[int] = None
    min_side: int = 32
    default_image_tokens: int = 256
    default_video_frames: int = 8
    min_media_tokens: int = 1
    estimator: str = "qwen"
    device: str = "cpu"

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size


@dataclass
class ProcessorConfig:
    hf_path: Optional[str] = None
    trust_remote_code: bool = True
    revision: Optional[str] = None


@dataclass
class SamplingConfig:
    per_stratum: int = 500
    strata: List[str] = field(
        default_factory=lambda: ["dataset", "modality", "res_bucket", "frame_bucket"]
    )
    min_samples_per_stratum: int = 8
    seed: int = 0
    builder: str = "default"


@dataclass
class CalibrationConfig:
    model: str = "multiplicative"
    output: str = "calibration.json"
    fallback_global: bool = True


@dataclass
class BalanceConfig:
    world_size: int = 8
    accum_steps: int = 1
    seed: int = 0
    mode: str = "offline"
    algorithm: str = "lpt"
    baseline_random_plans: int = 3


@dataclass
class ReportConfig:
    output: str = "report.md"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    processor: ProcessorConfig = field(default_factory=ProcessorConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    balance: BalanceConfig = field(default_factory=BalanceConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    source_path: Optional[str] = None

    @property
    def strata(self) -> List[str]:
        return list(self.sampling.strata)

    def validate(self) -> "Config":
        fmt = self.data.format
        if not self.data.path and not is_custom(fmt):
            raise ConfigError("data.path is required for jsonl/parquet datasets")
        if fmt not in VALID_FORMATS and not is_custom(fmt):
            raise ConfigError(
                f"data.format must be one of {VALID_FORMATS} or custom:module:func, got {fmt!r}"
            )
        if not is_custom(self.data.media.loader) and self.data.media.loader != "local":
            raise ConfigError(
                "data.media.loader must be 'local' or custom:module:func, "
                f"got {self.data.media.loader!r}"
            )
        proxy = self.proxy
        if proxy.patch_size <= 0 or proxy.merge_size <= 0:
            raise ConfigError("proxy.patch_size and proxy.merge_size must be positive")
        if proxy.temporal_patch_size <= 0:
            raise ConfigError("proxy.temporal_patch_size must be positive")
        if proxy.min_pixels <= 0 or proxy.max_pixels <= 0:
            raise ConfigError("proxy.min_pixels and proxy.max_pixels must be positive")
        if proxy.min_pixels > proxy.max_pixels:
            raise ConfigError("proxy.min_pixels must be <= proxy.max_pixels")
        if proxy.image_resolution_cap is not None and proxy.image_resolution_cap <= 0:
            raise ConfigError("proxy.image_resolution_cap must be null or positive")
        if proxy.min_side <= 0:
            raise ConfigError("proxy.min_side must be positive")
        if proxy.default_image_tokens < 0 or proxy.default_video_frames < 0:
            raise ConfigError("default token/frame values must be non-negative")
        if proxy.min_media_tokens < 0:
            raise ConfigError("proxy.min_media_tokens must be non-negative")
        if proxy.device not in ("cpu", "cuda"):
            raise ConfigError("proxy.device must be 'cpu' or 'cuda'")
        if not is_custom(proxy.estimator) and proxy.estimator != "qwen":
            raise ConfigError(
                "proxy.estimator must be 'qwen' or custom:module:func, "
                f"got {proxy.estimator!r}"
            )
        if self.sampling.per_stratum <= 0:
            raise ConfigError("sampling.per_stratum must be positive")
        unknown = [s for s in self.sampling.strata if s not in STRATA_KEYS]
        if unknown:
            raise ConfigError(
                f"sampling.strata contains unknown keys {unknown}; valid: {list(STRATA_KEYS)}"
            )
        if self.sampling.min_samples_per_stratum < 1:
            raise ConfigError("sampling.min_samples_per_stratum must be >= 1")
        if self.sampling.builder != "default" and not is_custom(self.sampling.builder):
            raise ConfigError(
                "sampling.builder must be 'default' or custom:module:func, "
                f"got {self.sampling.builder!r}"
            )
        model = self.calibration.model
        if model not in VALID_CALIBRATION_MODELS and not is_custom(model):
            raise ConfigError(
                "calibration.model must be multiplicative|linear|custom:module:func, "
                f"got {model!r}"
            )
        if not self.calibration.output:
            raise ConfigError("calibration.output is required")
        bal = self.balance
        if bal.world_size < 1:
            raise ConfigError("balance.world_size must be >= 1")
        if bal.accum_steps < 1:
            raise ConfigError("balance.accum_steps must be >= 1")
        if bal.mode not in VALID_BALANCE_MODES:
            raise ConfigError(
                f"balance.mode must be one of {VALID_BALANCE_MODES}, got {bal.mode!r}"
            )
        if bal.algorithm != "lpt" and not is_custom(bal.algorithm):
            raise ConfigError(
                "balance.algorithm must be 'lpt' or custom:module:func, "
                f"got {bal.algorithm!r}"
            )
        if bal.baseline_random_plans < 1:
            raise ConfigError("balance.baseline_random_plans must be >= 1")
        if not self.report.output:
            raise ConfigError("report.output is required")
        return self


def _filter(cls: type, payload: Any, where: str) -> Dict[str, Any]:
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"{where} must be a mapping, got {type(payload).__name__}")
    valid = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = sorted(set(payload) - valid)
    if unknown:
        raise ConfigError(f"{where} has unknown keys: {unknown}; valid: {sorted(valid)}")
    return dict(payload)


def _build(cls: type, payload: Any, where: str) -> Any:
    return cls(**_filter(cls, payload, where))


def config_from_dict(payload: Dict[str, Any]) -> Config:
    if not isinstance(payload, dict):
        raise ConfigError("configuration root must be a mapping")
    known = {
        "data",
        "proxy",
        "processor",
        "sampling",
        "calibration",
        "balance",
        "report",
        "source_path",
    }
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ConfigError(f"configuration has unknown sections: {unknown}")

    data_raw = _filter(DataConfig, payload.get("data"), "data")
    schema = _build(SchemaConfig, data_raw.pop("schema", None), "data.schema")
    media = _build(MediaConfig, data_raw.pop("media", None), "data.media")
    data = DataConfig(
        **_filter(
            DataConfig,
            {k: v for k, v in data_raw.items() if k not in ("schema", "media")},
            "data",
        ),
        schema=schema,
        media=media,
    )

    cfg = Config(
        data=data,
        proxy=_build(ProxyConfig, payload.get("proxy"), "proxy"),
        processor=_build(ProcessorConfig, payload.get("processor"), "processor"),
        sampling=_build(SamplingConfig, payload.get("sampling"), "sampling"),
        calibration=_build(
            CalibrationConfig, payload.get("calibration"), "calibration"
        ),
        balance=_build(BalanceConfig, payload.get("balance"), "balance"),
        report=_build(ReportConfig, payload.get("report"), "report"),
        source_path=payload.get("source_path"),
    )
    if isinstance(cfg.sampling.strata, tuple):
        cfg.sampling.strata = list(cfg.sampling.strata)
    return cfg.validate()


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    cfg = config_from_dict(raw)
    cfg.source_path = str(path)
    _resolve_relative_paths(cfg, path.parent)
    return cfg


def _resolve_relative_paths(cfg: Config, base: Path) -> None:
    data_path = Path(cfg.data.path)
    if not data_path.is_absolute() and not is_custom(cfg.data.format):
        cfg.data.path = str((base / data_path).resolve())
    if cfg.data.media.root:
        root = Path(cfg.data.media.root)
        if not root.is_absolute():
            cfg.data.media.root = str((base / root).resolve())



__all__ = [
    "Config",
    "DataConfig",
    "SchemaConfig",
    "MediaConfig",
    "ProxyConfig",
    "ProcessorConfig",
    "SamplingConfig",
    "CalibrationConfig",
    "BalanceConfig",
    "ReportConfig",
    "config_from_dict",
    "load_config",
    "VALID_MODES",
]