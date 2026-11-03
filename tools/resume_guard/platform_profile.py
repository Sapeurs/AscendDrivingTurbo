from __future__ import annotations

import importlib
import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

from .config import PlatformConfig

GPU_RESERVE_MB = 512
DEFAULT_VERIFY_VRAM_MB = 1024


@dataclass(frozen=True)
class PlatformProfile:
    name: str
    rng_backend: str
    deterministic: bool
    offload: bool
    torch_available: bool = False
    cuda_available: bool = False
    device_name: str = ""
    total_vram_mb: int = 0
    free_vram_mb: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "rng_backend": self.rng_backend,
            "deterministic": self.deterministic,
            "offload": self.offload,
            "torch_available": self.torch_available,
            "cuda_available": self.cuda_available,
            "device_name": self.device_name,
            "total_vram_mb": self.total_vram_mb,
            "free_vram_mb": self.free_vram_mb,
        }


@dataclass(frozen=True)
class VerifyPlatform:
    profile: PlatformProfile
    used_fallback: bool
    reason: str
    estimated_vram_mb: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "used_fallback": self.used_fallback,
            "reason": self.reason,
            "estimated_vram_mb": self.estimated_vram_mb,
        }


def _torch_spec() -> bool:
    return importlib.util.find_spec("torch") is not None


def _probe_torch() -> Tuple[bool, bool, str, int, int]:
    if not _torch_spec():
        return False, False, "", 0, 0
    torch = importlib.import_module("torch")
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        return True, False, "", 0, 0
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_mb = int(free_bytes // (1024 * 1024))
        total_mb = int(total_bytes // (1024 * 1024))
    except Exception:
        free_mb, total_mb = 0, 0
    return True, True, str(torch.cuda.get_device_name(0)), total_mb, free_mb


def resolve_profile(config: PlatformConfig) -> PlatformProfile:
    torch_available, cuda_available, device_name, total_mb, free_mb = _probe_torch()
    name = config.profile
    rng_backend = config.rng_backend
    if name == "gpu" and not cuda_available:
        name = "cpu"
    if name == "cpu":
        rng_backend = "cpu"
    return PlatformProfile(
        name=name,
        rng_backend=rng_backend,
        deterministic=config.deterministic,
        offload=config.offload,
        torch_available=torch_available,
        cuda_available=cuda_available,
        device_name=device_name,
        total_vram_mb=total_mb,
        free_vram_mb=free_mb,
    )


def estimate_verify_vram_mb(
    config: PlatformConfig,
    micro_batch_size: int,
    num_workers: int,
) -> int:
    if config.vram_estimate_mb > 0:
        return config.vram_estimate_mb
    return DEFAULT_VERIFY_VRAM_MB + 16 * micro_batch_size + 8 * num_workers


def choose_verify_platform(
    config: PlatformConfig,
    micro_batch_size: int = 1,
    num_workers: int = 0,
) -> VerifyPlatform:
    requested = resolve_profile(config)
    estimate = estimate_verify_vram_mb(config, micro_batch_size, num_workers)
    if requested.name != "gpu":
        reason = "requested cpu profile"
        if config.profile == "gpu" and not requested.cuda_available:
            reason = "cuda unavailable; falling back to cpu"
        return VerifyPlatform(requested, False, reason, estimate)
    if not requested.cuda_available:
        fallback = resolve_profile(
            PlatformConfig(
                profile="cpu",
                rng_backend="cpu",
                deterministic=True,
                offload=config.offload,
            )
        )
        return VerifyPlatform(fallback, True, "cuda unavailable; cpu fallback", estimate)
    available = requested.free_vram_mb or requested.total_vram_mb
    if available and estimate + GPU_RESERVE_MB > available:
        fallback = resolve_profile(
            PlatformConfig(
                profile="cpu",
                rng_backend="cpu",
                deterministic=True,
                offload=config.offload,
            )
        )
        reason = (
            f"estimated {estimate} MB + {GPU_RESERVE_MB} MB reserve exceeds "
            f"available {available} MB; cpu fallback"
        )
        return VerifyPlatform(fallback, True, reason, estimate)
    return VerifyPlatform(requested, False, "gpu budget sufficient", estimate)


def set_determinism(strict: bool = True) -> Dict[str, Any]:
    if not _torch_spec():
        return {"torch": False}
    torch = importlib.import_module("torch")
    previous: Dict[str, Any] = {"torch": True}
    try:
        torch.use_deterministic_algorithms(strict)
    except Exception:
        previous["deterministic"] = False
    if torch.cuda.is_available():
        previous["cudnn_deterministic"] = torch.backends.cudnn.deterministic
        previous["cudnn_benchmark"] = torch.backends.cudnn.benchmark
        previous["allow_tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        previous["allow_tf32_cudnn"] = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return previous


@contextmanager
def deterministic_context(strict: bool = True) -> Iterator[Dict[str, Any]]:
    previous = set_determinism(strict)
    try:
        yield previous
    finally:
        if previous.get("torch"):
            torch = importlib.import_module("torch")
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass
            if "cudnn_deterministic" in previous:
                torch.backends.cudnn.deterministic = previous["cudnn_deterministic"]
                torch.backends.cudnn.benchmark = previous["cudnn_benchmark"]
                torch.backends.cuda.matmul.allow_tf32 = previous["allow_tf32_matmul"]
                torch.backends.cudnn.allow_tf32 = previous["allow_tf32_cudnn"]


def resolve_hook(spec: str) -> Optional[Any]:
    parts = spec.split(":")
    if len(parts) != 3 or parts[0] != "custom":
        return None
    module = importlib.import_module(parts[1])
    target: Any = module
    for attr in parts[2].split("."):
        target = getattr(target, attr)
    return target