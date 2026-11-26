#!/usr/bin/env python3
"""Check a secrets file without revealing secret values.

Only presence, length, permissions and non-secret routing fields are printed.
This is the only supported way for an agent or CI job to "look at" credentials.
"""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

import yaml


def resolve_secrets(arg: str | None, config: str | None) -> Path:
    if arg:
        return Path(os.path.expanduser(arg))
    env = os.environ.get("EDGE_FETCH_OBS_SECRETS")
    if env:
        return Path(env)
    if config:
        cfg_path = Path(os.path.expanduser(config))
        if cfg_path.exists():
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            section = cfg.get("OBS") or cfg.get("BASE") or {}
            if section.get("SECRETS_FILE"):
                return Path(section["SECRETS_FILE"])
    return Path("/mnt/sfs_turbo/edge_fetch/.secrets/obs.yaml")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--secrets", default=None)
    parser.add_argument("--config", default=None, help="data_fetcher.yaml used to locate SECRETS_FILE")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    path = resolve_secrets(args.secrets, args.config)
    report = {"path": str(path), "exists": path.exists()}
    if path.exists():
        st = path.stat()
        report["mode"] = oct(stat.S_IMODE(st.st_mode))
        report["size"] = st.st_size
        report["owner_uid"] = st.st_uid
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            report["parse_error"] = f"{type(exc).__name__}: {exc}"
            data = {}
        for key in ("ak", "sk"):
            value = str(data.get(key) or "").strip()
            report[f"{key}_set"] = bool(value)
            report[f"{key}_len"] = len(value)
        for key in ("endpoint", "bucket", "prefix"):
            value = data.get(key)
            report[key] = str(value) if value else None
        report["permissions_ok"] = report.get("mode") in ("0o600", "0o400")
        report["ready"] = bool(report.get("ak_set") and report.get("sk_set"))
    else:
        report["ready"] = False
        report["hint"] = "copy configs/secrets.example.yaml, fill ak/sk, chmod 600"

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for key in ("path", "exists", "mode", "ak_set", "ak_len", "sk_set", "sk_len", "endpoint", "bucket", "prefix", "permissions_ok", "ready", "hint"):
            if key in report:
                print(f"{key}: {report[key]}")
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
