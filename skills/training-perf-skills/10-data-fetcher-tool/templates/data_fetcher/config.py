"""Configuration loading for the portable edge-fetch data fetcher.

The layout intentionally mirrors the production
``ai_infra_tools.data_fetcher.data_fetcher_config``: a ``BASE`` section plus
per-environment sections selected by ``cloud_identifier``.  Two deliberate
differences from the legacy implementation:

* credentials are **never** stored in this file or in code; they are read from a
  separate secrets YAML whose path is configured (or ``EDGE_FETCH_OBS_SECRETS``);
* every path/endpoint can be overridden by an environment variable so the same
  file works on a laptop, a container and a training cluster.

Nothing in this module logs, formats or returns the raw AK/SK except
:func:`load_config`, whose result is consumed directly by the storage backend.
Use :func:`describe` when you need to print a config.
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

LOGGER = logging.getLogger("edge_fetch.config")

DEFAULTS: Dict[str, Any] = {
    "GET_FRAME_MAX_RETRIES": 2,
    "GET_FRAME_MAX_THREADS": 8,
    "DATA_TAKE_ERROR_THRESHOLD": 0.05,
    # The legacy code only enforces the error threshold after 1000 fetches.
    # Keep the same default, but make it configurable so tests can exercise
    # the fuse without a huge dataset.
    "FUSE_MIN_SAMPLES": 1000,
    "FETCH_DATA_TIME_THRESHOLD_MS": 800.0,
    "PREFETCH_THREADS": 4,
    "PREFETCH_CACHE_MB": 64,
    "OBJECT_READ_TIMEOUT_S": 30,
    "OBJECT_MAX_RETRIES": 2,
    "LOG": {"CONSOLE_LOG_LEVEL": "INFO"},
}


class ConfigError(RuntimeError):
    """Raised when the fetcher configuration is unusable."""


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    return data


def _load_secrets(path: str) -> Dict[str, str]:
    """Load AK/SK from the dedicated secrets file.

    Only the keys are validated here.  The values are returned to the caller and
    must never be logged.  A missing or empty file raises ``ConfigError`` with an
    actionable message instead of silently using stale hard-coded credentials.
    """
    secret_path = Path(os.path.expanduser(path))
    if not secret_path.exists():
        raise ConfigError(
            f"OBS secrets file not found: {secret_path}. Copy "
            "templates/configs/secrets.example.yaml, fill ak/sk, chmod 600."
        )
    raw = _read_yaml(secret_path)
    ak = str(raw.get("ak") or raw.get("access_key") or "").strip()
    sk = str(raw.get("sk") or raw.get("secret_key") or "").strip()
    if not ak or not sk:
        raise ConfigError(
            f"OBS secrets file {secret_path} has empty ak/sk. "
            "Fill both fields (values are never printed)."
        )
    out = {"ak": ak, "sk": sk}
    for key in ("endpoint", "bucket", "prefix"):
        if raw.get(key):
            out[key] = str(raw[key]).strip()
    return out


def load_config(
    config_path: str,
    cloud_identifier: str = "LOCAL",
    *,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the merged config for ``cloud_identifier``.

    The result contains private ``_AK``/``_SK`` keys for the storage backend.
    Treat the returned mapping as sensitive and use :func:`describe` for logs.
    """
    raw = _read_yaml(Path(os.path.expanduser(config_path)))
    if cloud_identifier not in raw:
        known = ", ".join(sorted(k for k in raw if k != "BASE"))
        raise ConfigError(
            f"unknown cloud_identifier={cloud_identifier!r}; sections: {known}"
        )

    cfg: Dict[str, Any] = copy.deepcopy(DEFAULTS)
    cfg.update(raw.get("BASE") or {})
    cfg.update(raw.get(cloud_identifier) or {})
    if overrides:
        cfg.update(overrides)

    # Environment overrides are useful for CI and for moving the demo between
    # hosts without editing the tracked config file.
    env_map = {
        "EDGE_FETCH_BACKEND": "BACKEND",
        "EDGE_FETCH_ROOT": "ROOT",
        "EDGE_FETCH_ENDPOINT": "ENDPOINT",
        "EDGE_FETCH_BUCKET": "BUCKET",
        "EDGE_FETCH_PREFIX": "PREFIX",
        "EDGE_FETCH_SECRETS": "SECRETS_FILE",
    }
    for env_key, cfg_key in env_map.items():
        if os.environ.get(env_key):
            cfg[cfg_key] = os.environ[env_key]

    cfg["CLOUD_IDENTIFIER"] = cloud_identifier
    cfg["BACKEND"] = str(cfg.get("BACKEND") or "local").lower()
    cfg["CONFIG_PATH"] = str(Path(os.path.expanduser(config_path)).resolve())

    if cfg["BACKEND"] == "obs":
        secrets_file = cfg.get("SECRETS_FILE") or os.environ.get(
            "EDGE_FETCH_OBS_SECRETS",
            "/mnt/sfs_turbo/edge_fetch/.secrets/obs.yaml",
        )
        secrets = _load_secrets(str(secrets_file))
        cfg["_AK"] = secrets["ak"]
        cfg["_SK"] = secrets["sk"]
        cfg["ENDPOINT"] = cfg.get("ENDPOINT") or secrets.get("endpoint")
        cfg["BUCKET"] = cfg.get("BUCKET") or secrets.get("bucket")
        cfg["PREFIX"] = cfg.get("PREFIX") or secrets.get("prefix") or ""
        if not cfg.get("ENDPOINT") or not cfg.get("BUCKET"):
            raise ConfigError(
                "OBS backend requires endpoint and bucket "
                "(set them in the config or in the secrets file)."
            )
        cfg["PREFIX"] = str(cfg["PREFIX"]).strip("/")
        cfg["SECRETS_FILE"] = str(secrets_file)
    elif cfg["BACKEND"] == "local":
        cfg.setdefault("ROOT", "/mnt/sfs_turbo/edge_fetch/demo_local_cache")
        cfg["ROOT"] = str(cfg["ROOT"])
    else:
        raise ConfigError(f"unsupported backend: {cfg['BACKEND']!r}")

    cfg["DATA_TAKE_ERROR_THRESHOLD"] = float(cfg["DATA_TAKE_ERROR_THRESHOLD"])
    cfg["FETCH_DATA_TIME_THRESHOLD_MS"] = float(cfg["FETCH_DATA_TIME_THRESHOLD_MS"])
    cfg["GET_FRAME_MAX_THREADS"] = int(cfg["GET_FRAME_MAX_THREADS"])
    cfg["GET_FRAME_MAX_RETRIES"] = int(cfg["GET_FRAME_MAX_RETRIES"])
    cfg["FUSE_MIN_SAMPLES"] = int(cfg["FUSE_MIN_SAMPLES"])
    cfg["PREFETCH_THREADS"] = int(cfg["PREFETCH_THREADS"])
    cfg["PREFETCH_CACHE_MB"] = int(cfg["PREFETCH_CACHE_MB"])
    return cfg


def describe(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a log-safe view of ``cfg`` (no credentials, no secret paths)."""
    safe = {}
    for key, value in cfg.items():
        if key in ("_AK", "_SK"):
            safe[key] = "***" if value else "<unset>"
        elif key == "SECRETS_FILE":
            safe[key] = Path(str(value)).name
        else:
            safe[key] = value
    return safe


def configure_logging(cfg: Dict[str, Any]) -> None:
    level = str((cfg.get("LOG") or {}).get("CONSOLE_LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
