"""Dataset readers: jsonl, parquet, and custom plugin formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ..config import Config, DataConfig
from ..errors import SchemaError
from ..models import Sample
from ..registry import is_custom, load_object
from .schema import to_sample


def iter_raw_records(cfg: Config) -> Iterable[Any]:
    data_cfg = cfg.data
    fmt = data_cfg.format
    path = data_cfg.path

    if is_custom(fmt):
        fn = load_object(fmt)
        result = fn(data_cfg)
        if result is None:
            return
        yield from result
        return

    p = Path(path)
    if not p.exists():
        raise SchemaError(f"data path does not exist: {path}")

    if fmt == "jsonl":
        yield from _iter_jsonl(p)
    elif fmt == "parquet":
        yield from _iter_parquet(p)
    else:
        raise SchemaError(f"unsupported data format: {fmt!r}")


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise SchemaError(f"cannot read {path}: {exc}") from exc
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            yield json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"invalid json in {path}: {exc}") from exc


def _iter_parquet(path: Path) -> Iterable[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SchemaError(f"pyarrow required for parquet: {exc}") from exc
    try:
        table = pq.read_table(str(path))
    except Exception as exc:
        raise SchemaError(f"cannot read parquet {path}: {exc}") from exc
    df = table.to_pydict()
    n = len(next(iter(df.values()))) if df else 0
    for i in range(n):
        yield {k: v[i] for k, v in df.items()}


def load_samples(cfg: Config, strict: bool = False) -> List[Sample]:
    data_cfg = cfg.data
    schema = data_cfg.schema
    default_ds = "default"

    records = list(iter_raw_records(cfg))
    samples: List[Sample] = []

    for idx, raw in enumerate(records):
        if isinstance(raw, Sample):
            raw.index = idx
            samples.append(raw)
            continue
        ds_label = default_ds
        if isinstance(raw, dict):
            ds_val = raw.get(schema.dataset_field)
            if ds_val is not None:
                ds_label = str(ds_val)
        s = to_sample(raw, idx, schema, ds_label, strict=strict)
        samples.append(s)

    return samples
