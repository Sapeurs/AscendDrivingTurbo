"""Local index cache for the edge dataset.

Design points copied from the production `load_data_list`:

* the cache key is a fingerprint of the annotation input, so a data version
  switch invalidates the index automatically;
* rank 0 builds, every other rank waits, then a barrier releases them;
* the cache is written to a temporary directory and renamed into place, so a
  half-written index is never visible.

SQLite replaces LMDB here because it is in the Python standard library and
supports the same read-mostly, random-access pattern for a few hundred thousand
rows.  The interface (``build`` / ``open`` / ``records``) is what matters.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "edge-index-1"
LOGGER = logging.getLogger("edge_fetch.index")


def fingerprint(ann_path: str | os.PathLike) -> str:
    h = hashlib.md5()
    h.update(SCHEMA_VERSION.encode("utf-8"))
    with Path(ann_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ann(ann_path: str | os.PathLike) -> Dict[str, Any]:
    with Path(ann_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _connect(db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA query_only = ON") if readonly else None
    return conn


def build_index(
    ann_path: str | os.PathLike,
    cache_dir: str | os.PathLike,
    *,
    force: bool = False,
    rank: int = 0,
) -> Path:
    ann_path = Path(ann_path)
    cache_dir = Path(cache_dir)
    fp = fingerprint(ann_path)
    target = cache_dir / fp
    if target.exists() and not force:
        LOGGER.info("index cache hit: %s", target.name)
        return target

    ann = read_ann(ann_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    staging = cache_dir / f".build-{os.getpid()}-{int(time.time() * 1000)}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    db_path = staging / "index.sqlite"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE frames (idx INTEGER PRIMARY KEY, dat_name TEXT, ts TEXT, "
            "pack_key TEXT, frame_idx INTEGER, label_cls INTEGER)"
        )
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        rows = []
        order = 0
        for dat in ann.get("dats", []):
            dat_name = dat["dat_name"]
            pack_key = dat["pack_key"]
            for frame in dat.get("frames", []):
                rows.append(
                    (
                        order,
                        dat_name,
                        str(frame["ts"]),
                        pack_key,
                        int(frame.get("frame_idx", order)),
                        int(frame.get("label_cls", -1)),
                    )
                )
                order += 1
        conn.executemany("INSERT INTO frames VALUES (?,?,?,?,?,?)", rows)
        conn.executemany(
            "INSERT INTO meta VALUES (?,?)",
            [
                ("fingerprint", fp),
                ("frames", str(len(rows))),
                ("dats", str(len(ann.get("dats", [])))),
                ("built_at", str(int(time.time()))),
                ("rank", str(rank)),
                ("ann_file", str(ann_path)),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    # Make the rename durable before publishing it.  (Windows rejects fsync on
    # read-only handles; the durability hint is a Linux/NPU-host nicety there.)
    try:
        with open(db_path, "rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass
    if target.exists():
        trash = cache_dir / f".old-{int(time.time() * 1000)}"
        os.replace(target, trash)
        shutil.rmtree(trash, ignore_errors=True)
    os.replace(staging, target)
    LOGGER.info(
        "INDEX_BUILD rank=%d fp=%s frames=%d dats=%d",
        rank,
        fp[:12],
        len(rows),
        len(ann.get("dats", [])),
    )
    return target


def open_index(cache_dir: str | os.PathLike, fp: str) -> sqlite3.Connection:
    db = Path(cache_dir) / fp / "index.sqlite"
    if not db.exists():
        raise FileNotFoundError(f"index cache missing: {db}")
    return _connect(db, readonly=True)


def wait_for_index(cache_dir: str | os.PathLike, fp: str, timeout_s: float = 300.0) -> Path:
    target = Path(cache_dir) / fp
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if (target / "index.sqlite").exists():
            return target
        time.sleep(0.1)
    raise TimeoutError(f"index cache not built within {timeout_s}s: {target}")


def records(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    cur = conn.execute(
        "SELECT idx, dat_name, ts, pack_key, frame_idx, label_cls FROM frames ORDER BY idx"
    )
    out = []
    for idx, dat_name, ts, pack_key, frame_idx, label_cls in cur.fetchall():
        out.append(
            {
                "idx": idx,
                "dat_name": dat_name,
                "ts": ts,
                "pack_key": pack_key,
                "frame_idx": frame_idx,
                "label_cls": label_cls,
            }
        )
    return out


def index_meta(cache_dir: str | os.PathLike, fp: str) -> Dict[str, str]:
    db = Path(cache_dir) / fp / "index.sqlite"
    conn = _connect(db, readonly=True)
    try:
        return {k: v for k, v in conn.execute("SELECT key, value FROM meta")}
    finally:
        conn.close()
