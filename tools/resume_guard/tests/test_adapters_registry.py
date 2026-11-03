from resume_guard.adapters import make_backend, make_dataposition, make_rng_provider
from resume_guard.adapters.rng_backend import CpuRNGProvider
from resume_guard.config import from_dict

from fault_backends import MockBackend


def _config(**overrides):
    payload = {
        "run": {"framework": "mini", "ckpt_dir": "/tmp/rg-ckpt"},
        "adapters": {"backend": "auto", "dataposition": "auto", "rng": "auto"},
    }
    payload.update(overrides)
    return from_dict(payload)


def test_custom_backend_hook_is_loaded():
    config = _config(adapters={"backend": "custom:fault_backends:healthy_factory"})
    backend = make_backend(config)
    assert isinstance(backend, MockBackend)


def test_auto_backend_follows_framework():
    config = _config()
    backend = make_backend(config)
    assert backend.name == "mini"


def test_dataposition_and_rng_defaults():
    config = _config()
    position = make_dataposition(config)
    assert hasattr(position, "rebuild")
    provider = make_rng_provider(config)
    assert isinstance(provider, CpuRNGProvider)
    state = provider.capture()
    assert "python" in state and "torch" in state
    provider.restore(state)