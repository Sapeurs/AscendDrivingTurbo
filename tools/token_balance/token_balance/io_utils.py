"""JSON / Parquet IO with atomic writes and dataclass (de)serialization."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .errors import ConfigError
from .models import BalancePlan, EstimateRecord, PlanRow

ESTIMATE_COLUMNS = (
    "sample_id",
    "index",
    "modality",
    "stratum",
    "dataset",
    "tokens_proxy",
    "tokens_real",
    "tokens_calibrated",
    "text_tokens",
    "image_tokens",
    "video_tokens",
    "is_bad",
    "error",
)

PLAN_COLUMNS = ("sample_id", "dp_rank", "accum_step", "slot", "tokens")


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    target = ensure_parent(path)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent or "."), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, target)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: str | Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    _atomic_write_bytes(path, (text + "\n").encode("utf-8"))


def read_json(path: str | Path) -> Any:
    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"file not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {target}: {exc}") from exc


def _write_table(rows: Iterable[Dict[str, Any]], path: str | Path, columns: Iterable[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = list(columns)
    materialized = [{col: row.get(col) for col in columns} for row in rows]
    if not materialized:
        table = pa.table({col: pa.array([], type=pa.null()) for col in columns})
    else:
        table = pa.Table.from_pylist(materialized)
        table = table.select(columns)
    sink = ensure_parent(path)
    fd, tmp = tempfile.mkstemp(dir=str(sink.parent or "."), prefix=".tmp-", suffix=".parquet")
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, sink)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_table(path: str | Path) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"parquet file not found: {target}")
    try:
        return pq.read_table(target).to_pylist()
    except Exception as exc:  # noqa: BLE001 - normalize to ConfigError
        raise ConfigError(f"cannot read parquet {target}: {exc}") from exc


def write_estimates(records: Iterable[EstimateRecord], path: str | Path) -> None:
    rows = []
    for record in records:
        row = asdict(record)
        rows.append({col: row.get(col) for col in ESTIMATE_COLUMNS})
    _write_table(rows, path, ESTIMATE_COLUMNS)


def read_estimates(path: str | Path) -> List[EstimateRecord]:
    records: List[EstimateRecord] = []
    for row in _read_table(path):
        records.append(
            EstimateRecord(
                sample_id=str(row.get("sample_id")),
                index=int(row.get("index") or 0),
                modality=str(row.get("modality") or "text"),
                stratum=str(row.get("stratum") or ""),
                dataset=str(row.get("dataset") or "default"),
                tokens_proxy=int(row.get("tokens_proxy") or 0),
                tokens_real=_optional_float(row.get("tokens_real")),
                tokens_calibrated=_optional_float(row.get("tokens_calibrated")),
                text_tokens=int(row.get("text_tokens") or 0),
                image_tokens=int(row.get("image_tokens") or 0),
                video_tokens=int(row.get("video_tokens") or 0),
                is_bad=bool(row.get("is_bad")),
                error=str(row.get("error") or ""),
            )
        )
    return records


def write_plan(plan: BalancePlan, path: str | Path) -> None:
    rows = [
        {
            "sample_id": row.sample_id,
            "dp_rank": row.dp_rank,
            "accum_step": row.accum_step,
            "slot": row.slot,
            "tokens": float(row.tokens),
        }
        for row in plan.rows
    ]
    _write_table(rows, path, PLAN_COLUMNS)


def read_plan(path: str | Path, world_size: int, accum_steps: int) -> BalancePlan:
    rows = [
        PlanRow(
            sample_id=str(row.get("sample_id")),
            dp_rank=int(row.get("dp_rank")),
            accum_step=int(row.get("accum_step")),
            slot=int(row.get("slot")),
            tokens=float(row.get("tokens") or 0.0),
        )
        for row in _read_table(path)
    ]
    return BalancePlan(
        world_size=world_size, accum_steps=accum_steps, mode="offline", rows=rows
    )


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:
        return None
    return result


__all__ = [
    "ESTIMATE_COLUMNS",
    "PLAN_COLUMNS",
    "read_estimates",
    "read_json",
    "read_plan",
    "write_estimates",
    "write_json",
    "write_plan",
]