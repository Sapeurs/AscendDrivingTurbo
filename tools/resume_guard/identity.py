from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Mapping

from .config import IdentityConfig


IDENTITY_FIELDS = tuple(f.name for f in fields(IdentityConfig))

CRITICAL_FIELDS = (
    "seed_offset",
    "micro_batch_size",
    "global_batch_size",
    "accum_steps",
    "data_version",
)
TOPOLOGY_FIELDS = ("world_size", "tp", "pp", "cp", "dp")
DATALOADER_FIELDS = ("num_workers",)


@dataclass(frozen=True)
class Identity:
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

    @classmethod
    def from_config(cls, config: IdentityConfig) -> "Identity":
        return cls(**{name: getattr(config, name) for name in IDENTITY_FIELDS})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Identity":
        unknown = sorted(set(data) - set(IDENTITY_FIELDS))
        if unknown:
            raise ValueError(f"unknown identity field(s): {', '.join(unknown)}")
        return cls(**{name: data[name] for name in IDENTITY_FIELDS if name in data})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IdentityMismatch:
    field: str
    saved: Any
    current: Any
    severity: str

    def describe(self) -> str:
        return (
            f"{self.field}: saved={self.saved!r} current={self.current!r} "
            f"({self.severity})"
        )


def severity_for_field(name: str) -> str:
    if name in CRITICAL_FIELDS:
        return "critical"
    if name in TOPOLOGY_FIELDS:
        return "topology"
    if name in DATALOADER_FIELDS:
        return "dataloader"
    return "critical"


def make_identity(source: Identity | IdentityConfig | Mapping[str, Any]) -> Identity:
    if isinstance(source, Identity):
        return source
    if isinstance(source, IdentityConfig):
        return Identity.from_config(source)
    return Identity.from_dict(source)


def compare_identity(
    saved: Identity | IdentityConfig | Mapping[str, Any],
    current: Identity | IdentityConfig | Mapping[str, Any],
) -> List[IdentityMismatch]:
    saved_id = make_identity(saved)
    current_id = make_identity(current)
    saved_dict = saved_id.to_dict()
    current_dict = current_id.to_dict()
    mismatches: List[IdentityMismatch] = []
    for name in IDENTITY_FIELDS:
        if saved_dict[name] != current_dict[name]:
            mismatches.append(
                IdentityMismatch(
                    field=name,
                    saved=saved_dict[name],
                    current=current_dict[name],
                    severity=severity_for_field(name),
                )
            )
    return mismatches


def identity_fingerprint(
    source: Identity | IdentityConfig | Mapping[str, Any],
) -> str:
    return make_identity(source).fingerprint()