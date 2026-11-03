from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Dict, Mapping, Optional

from ..rng import RNGProvider, decode_state, encode_state


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _tensor_bytes(tensor: Any) -> bytes:
    return tensor.detach().cpu().numpy().tobytes()


class CpuRNGProvider:
    name = "cpu"

    def capture(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {}
        if _has("random"):
            import random

            state["python"] = encode_state(random.getstate())
        if _has("numpy"):
            import numpy as np

            np_state = np.random.get_state()
            state["numpy"] = {
                "kind": np_state[0],
                "keys": encode_state(np_state[1].tobytes()),
                "pos": np_state[2],
                "has_gauss": np_state[3],
                "cached_gaussian": np_state[4],
            }
        if _has("torch"):
            import torch

            state["torch"] = encode_state(_tensor_bytes(torch.get_rng_state()))
        return state

    def restore(self, state: Mapping[str, Any]) -> None:
        decoded = decode_state(dict(state))
        if "python" in decoded:
            import random

            random.setstate(decoded["python"])
        if "numpy" in decoded:
            import numpy as np

            np_state = decoded["numpy"]
            keys = np.frombuffer(np_state["keys"], dtype=np.uint32).copy()
            np.random.set_state(
                (
                    np_state["kind"],
                    keys,
                    np_state["pos"],
                    np_state["has_gauss"],
                    np_state["cached_gaussian"],
                )
            )
        if "torch" in decoded:
            import torch

            raw = decoded["torch"]
            torch.set_rng_state(torch.tensor(list(raw), dtype=torch.uint8))


class CudaRNGProvider(CpuRNGProvider):
    name = "cuda"

    def capture(self) -> Dict[str, Any]:
        state = super().capture()
        import torch

        if torch.cuda.is_available():
            state["cuda"] = encode_state(_tensor_bytes(torch.cuda.get_rng_state()))
        tracker = _capture_megatron_tracker()
        if tracker is not None:
            state["tracker"] = encode_state(tracker)
        return state

    def restore(self, state: Mapping[str, Any]) -> None:
        super().restore(state)
        decoded = decode_state(dict(state))
        if "cuda" in decoded:
            import torch

            if torch.cuda.is_available():
                raw = decoded["cuda"]
                torch.cuda.set_rng_state(torch.tensor(list(raw), dtype=torch.uint8))
        if "tracker" in decoded:
            _restore_megatron_tracker(decoded["tracker"])


def _capture_megatron_tracker() -> Optional[Dict[str, Any]]:
    try:
        module = importlib.import_module("megatron.core.tensor_parallel.random")
    except Exception:
        return None
    tracker = getattr(module, "_CUDA_RNG_STATE_TRACKER", None)
    if tracker is None:
        return None
    try:
        states = tracker.get_states()
    except Exception:
        return None
    return {"states": {str(key): _tensor_bytes(value) for key, value in states.items()}}


def _restore_megatron_tracker(payload: Mapping[str, Any]) -> None:
    try:
        module = importlib.import_module("megatron.core.tensor_parallel.random")
    except Exception:
        return
    tracker = getattr(module, "_CUDA_RNG_STATE_TRACKER", None)
    if tracker is None:
        return
    import torch

    states = payload.get("states") or {}
    tracker.reset()
    for key, raw in states.items():
        tracker.set_states(
            {int(key): torch.tensor(list(raw), dtype=torch.uint8)}
        )


def make_rng_provider(spec: str, rng_backend: str = "cpu") -> RNGProvider:
    if spec in ("auto", "mini"):
        return CpuRNGProvider() if rng_backend == "cpu" else CudaRNGProvider()
    if spec == "cpu":
        return CpuRNGProvider()
    if spec == "megatron":
        return CudaRNGProvider()
    raise ValueError(f"unsupported rng adapter: {spec}")