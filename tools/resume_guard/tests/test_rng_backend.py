import random

from resume_guard.adapters.rng_backend import CpuRNGProvider


def test_cpu_provider_roundtrip_reproduces_sequence():
    provider = CpuRNGProvider()
    random.seed(123)
    state = provider.capture()
    expected = [random.random() for _ in range(3)]
    provider.restore(state)
    assert [random.random() for _ in range(3)] == expected


def test_cpu_provider_restores_numpy():
    np = __import__("numpy")
    provider = CpuRNGProvider()
    np.random.seed(7)
    state = provider.capture()
    expected = np.random.rand(3).tolist()
    provider.restore(state)
    assert np.random.rand(3).tolist() == expected