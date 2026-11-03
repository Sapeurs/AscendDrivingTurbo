import pytest

from resume_guard.config import PlatformConfig
from resume_guard.platform_profile import (
    choose_verify_platform,
    resolve_hook,
    resolve_profile,
)


def test_resolve_hook_returns_callable():
    hook = resolve_hook("custom:json:dumps")
    assert callable(hook)
    assert resolve_hook("mini") is None
    assert resolve_hook("custom:json") is None


def test_resolve_hook_missing_module_raises():
    with pytest.raises(ModuleNotFoundError):
        resolve_hook("custom:definitely_not_a_module:fn")


def test_cpu_profile_never_uses_gpu():
    profile = resolve_profile(PlatformConfig(profile="cpu", rng_backend="cuda"))
    assert profile.name == "cpu"
    assert profile.rng_backend == "cpu"


def test_huge_vram_estimate_forces_cpu_fallback():
    platform = PlatformConfig(
        profile="gpu", rng_backend="cuda", vram_estimate_mb=10**9
    )
    decision = choose_verify_platform(platform, micro_batch_size=1, num_workers=0)
    if decision.profile.cuda_available:
        assert decision.used_fallback is True
        assert decision.profile.name == "cpu"
        assert "cpu fallback" in decision.reason
    else:
        assert decision.used_fallback is True
        assert "cuda unavailable" in decision.reason


def test_small_estimate_on_cpu_has_no_fallback():
    decision = choose_verify_platform(
        PlatformConfig(profile="cpu"), micro_batch_size=1, num_workers=0
    )
    assert decision.used_fallback is False
    assert decision.estimated_vram_mb > 0