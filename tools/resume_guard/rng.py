from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Dict, List, Mapping, Protocol, runtime_checkable

WORKER_SEED_MOD = 2**31 - 1
WORKER_SEED_BASE = 1_000_003
WORKER_SEED_EPOCH = 9_176
WORKER_SEED_CYCLE = 8_191
WORKER_SEED_WORKER = 6_271


@runtime_checkable
class RNGProvider(Protocol):
    def capture(self) -> Dict[str, Any]:
        ...

    def restore(self, state: Mapping[str, Any]) -> None:
        ...


def derive_worker_seed(
    base_seed: int,
    worker_id: int,
    cycle: int = 0,
    epoch: int = 0,
) -> int:
    mixed = (
        base_seed * WORKER_SEED_BASE
        + epoch * WORKER_SEED_EPOCH
        + cycle * WORKER_SEED_CYCLE
        + worker_id * WORKER_SEED_WORKER
    )
    return mixed % WORKER_SEED_MOD


def encode_state(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, Mapping):
        return {str(key): encode_state(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return {"__tuple__": [encode_state(item) for item in value]}
    if isinstance(value, list):
        return [encode_state(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported RNG state value: {type(value).__name__}")


def decode_state(value: Any) -> Any:
    if isinstance(value, Mapping):
        if set(value) == {"__bytes__"}:
            return base64.b64decode(str(value["__bytes__"]))
        if set(value) == {"__tuple__"}:
            return tuple(decode_state(item) for item in value["__tuple__"])
        return {key: decode_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_state(item) for item in value]
    return value


def state_digest(state: Mapping[str, Any]) -> str:
    blob = json.dumps(
        encode_state(state), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def diff_states(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
) -> List[str]:
    problems: List[str] = []
    for key in sorted(set(saved) | set(current)):
        if key not in saved:
            problems.append(f"{key}: missing in saved state")
            continue
        if key not in current:
            problems.append(f"{key}: missing in current state")
            continue
        if state_digest({"v": saved[key]}) != state_digest({"v": current[key]}):
            problems.append(f"{key}: differs between saved and current state")
    return problems


def required_rng_keys(rng_backend: str) -> List[str]:
    if rng_backend == "cuda":
        return ["python", "numpy", "torch", "cuda", "tracker", "worker"]
    return ["python", "numpy", "torch", "worker"]