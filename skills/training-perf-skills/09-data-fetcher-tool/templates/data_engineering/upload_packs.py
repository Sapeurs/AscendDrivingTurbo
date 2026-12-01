"""Upload packs + annotation index to OBS and verify object sizes."""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

# 让随附的 templates/data_fetcher 包可被直接运行时的脚本 import
_TEMPLATES_DIR = str(Path(__file__).resolve().parents[1])
if _TEMPLATES_DIR not in sys.path:
    sys.path.insert(0, _TEMPLATES_DIR)

from data_fetcher import describe, load_config
from data_fetcher.stores import make_store


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packs", default="data/packs")
    parser.add_argument("--config", default="configs/data_fetcher.yaml")
    parser.add_argument("--section", default="OBS")
    parser.add_argument("--report", default="reports/upload.json")
    args = parser.parse_args()

    packs = Path(args.packs)
    ann = json.loads((packs / "ann.json").read_text(encoding="utf-8"))
    cfg = load_config(args.config, args.section)
    safe = {k: v for k, v in describe(cfg).items() if k in ("BACKEND", "ENDPOINT", "BUCKET", "PREFIX")}
    print("target:", safe)

    store = make_store(cfg)
    objects = [("ann.json", packs / "ann.json"), ("manifest.json", packs / "manifest.json")]
    objects += [(dat["pack_key"], packs / dat["pack_key"]) for dat in ann["dats"]]

    started = time.time()
    uploaded = []
    total = 0
    for key, path in objects:
        data = path.read_bytes()
        store.put(key, data)
        remote_size = store.head(key)
        if remote_size != len(data):
            raise RuntimeError(f"size mismatch for {key}: local={len(data)} remote={remote_size}")
        uploaded.append({"key": key, "bytes": len(data)})
        total += len(data)
        print(f"uploaded {key}: {len(data)/1024:.1f} KiB")
    elapsed = time.time() - started
    report = {
        "backend": cfg["BACKEND"],
        "prefix": cfg.get("PREFIX"),
        "objects": uploaded,
        "bytes": total,
        "seconds": round(elapsed, 3),
        "mbps": round(total / 1024 / 1024 / max(elapsed, 1e-6), 2),
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"uploaded {len(uploaded)} objects, {total/1024/1024:.1f} MiB in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
