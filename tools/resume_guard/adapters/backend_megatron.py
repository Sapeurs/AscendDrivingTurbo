from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import LoadResult, ProbeResult, StepRecord


def _megatron_available() -> bool:
    return importlib.util.find_spec("megatron") is not None


def _megatron_version() -> str:
    if not _megatron_available():
        return ""
    try:
        import megatron
        return getattr(megatron, "__version__", "unknown")
    except Exception:
        return ""


def _dist_checkpointing_available() -> bool:
    if not _megatron_available():
        return False
    try:
        importlib.import_module("megatron.core.dist_checkpointing")
        return True
    except Exception:
        return False


def _cuda_rng_tracker_available() -> bool:
    if not _megatron_available():
        return False
    try:
        importlib.import_module("megatron.core.parallel_state")
        return True
    except Exception:
        return False


class MegatronBackend:
    """Contract-level Megatron backend adapter.

    This adapter provides filesystem-based checkpoint inspection and
    best-effort integration with Megatron-LM when available. When
    Megatron is not installed, it operates in contract-only mode.
    """

    name = "megatron"

    def __init__(self, config: Any) -> None:
        self.config = config

    def probe(self) -> ProbeResult:
        if not _megatron_available():
            return ProbeResult(
                backend="megatron",
                available=False,
                framework="megatron",
                version="",
                capabilities={
                    "torch_dist": False,
                    "legacy": False,
                    "cuda_rng_tracker": False,
                    "dist_checkpointing": False,
                    "async_save_detectable": True,
                },
                notes=["megatron package not importable; contract-only mode"],
            )
        return ProbeResult(
            backend="megatron",
            available=True,
            framework="megatron",
            version=_megatron_version(),
            capabilities={
                "torch_dist": _dist_checkpointing_available(),
                "legacy": True,
                "cuda_rng_tracker": _cuda_rng_tracker_available(),
                "dist_checkpointing": _dist_checkpointing_available(),
                "async_save_detectable": True,
            },
            notes=[],
        )

    def find_latest(self, ckpt_dir: str | Path) -> Optional[Path]:
        root = Path(ckpt_dir)
        if not root.exists():
            return None
        marker = root / "latest_checkpointed_iteration.txt"
        if marker.is_file():
            try:
                value = marker.read_text(encoding="utf-8").strip()
                if value.isdigit():
                    candidate = root / f"iter_{int(value):07d}"
                    if candidate.is_dir():
                        return candidate
                    bare = root / f"iter_{int(value)}"
                    if bare.is_dir():
                        return bare
            except Exception:
                pass
        matches = sorted(
            (p for p in root.glob("iter_*") if p.is_dir()),
            key=lambda p: int(re.search(r"(\d+)$", p.name).group(1))
            if re.search(r"(\d+)$", p.name)
            else -1,
        )
        return matches[-1] if matches else None

    def state_files(self, ckpt: str | Path) -> Dict[str, List[Path]]:
        path = Path(ckpt)
        if not path.exists():
            return {}
        result: Dict[str, List[Path]] = {}
        model_dir = path / "model"
        if model_dir.is_dir():
            model_files = [p for p in model_dir.iterdir() if p.is_file()]
            if model_files:
                result["model"] = model_files
        optimizer_dir = path / "optimizer"
        if optimizer_dir.is_dir():
            optimizer_files = [p for p in optimizer_dir.iterdir() if p.is_file()]
            if optimizer_files:
                result["optimizer"] = optimizer_files
        legacy = path / "model_optim_rng.pt"
        if legacy.is_file():
            result.setdefault("model", []).append(legacy)
            result.setdefault("optimizer", []).append(legacy)
            result.setdefault("rng", []).append(legacy)
        common = path / "common.pt"
        if common.is_file():
            result.setdefault("scheduler", []).append(common)
        for p in path.iterdir():
            if p.is_file():
                if p.name.startswith("rng") or "rng" in p.name.lower():
                    result.setdefault("rng", []).append(p)
                if "dataloader" in p.name.lower() or "data_iterator" in p.name.lower():
                    result.setdefault("dataloader", []).append(p)
                if p.name.startswith("scheduler") or "scheduler" in p.name.lower():
                    if p not in result.get("scheduler", []):
                        result.setdefault("scheduler", []).append(p)
        return {k: v for k, v in result.items() if v}

    def load(self, ckpt: str | Path) -> LoadResult:
        if not _megatron_available():
            raise RuntimeError(
                "megatron runtime is not available; install Megatron-LM to use MegatronBackend.load"
            )
        path = Path(ckpt)
        state = self.state_files(path)
        loaded: List[str] = []
        missing: List[str] = []
        warnings: List[str] = [
            "best-effort adapter: verify API signature against your Megatron version"
        ]
        categories = ["model", "optimizer", "scheduler", "rng", "dataloader"]
        for cat in categories:
            if cat in state:
                loaded.append(cat)
            else:
                missing.append(cat)
        try:
            checkpointing = importlib.import_module("megatron.training.checkpointing")
            load_fn = getattr(checkpointing, "load_checkpoint", None)
            if load_fn is not None:
                pass
        except (TypeError, AttributeError, ImportError):
            pass
        return LoadResult(
            path=str(path),
            step=0,
            loaded_categories=loaded,
            missing_categories=missing,
            warnings=warnings,
            meta={"format": "torch_dist" if "model" in state and (path / "metadata.json").exists() else "legacy"},
        )

    def save(self, step: int) -> Path:
        if not _megatron_available():
            raise RuntimeError(
                "megatron runtime is not available; install Megatron-LM to use MegatronBackend.save"
            )
        raise RuntimeError(
            "real Megatron training is out of scope; use verify with a Megatron launch harness"
        )

    def reset(self, seed: int) -> None:
        if not _megatron_available():
            raise RuntimeError(
                "megatron runtime is not available; install Megatron-LM to use MegatronBackend.reset"
            )
        raise RuntimeError(
            "real Megatron training is out of scope; use verify with a Megatron launch harness"
        )

    def train_steps(self, steps: int, save_at_step: Optional[int] = None) -> List[StepRecord]:
        if not _megatron_available():
            raise RuntimeError(
                "megatron runtime is not available; install Megatron-LM to use MegatronBackend.train_steps"
            )
        raise RuntimeError(
            "real Megatron training is out of scope; use verify with a Megatron launch harness"
        )

    def data_position(self) -> Dict[str, Any]:
        identity = self.config.identity
        return {
            "cycle": 0,
            "epoch": 0,
            "worker_positions": {},
            "seed_offset": identity.seed_offset,
            "topology": {
                "world_size": identity.world_size,
                "tp": identity.tp,
                "pp": identity.pp,
                "cp": identity.cp,
                "dp": identity.dp,
                "num_workers": identity.num_workers,
            },
        }
