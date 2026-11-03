from resume_guard.rng import (
    decode_state,
    derive_worker_seed,
    diff_states,
    encode_state,
    required_rng_keys,
    state_digest,
)


def test_derive_worker_seed_deterministic_and_distinct():
    assert derive_worker_seed(1, 0) == derive_worker_seed(1, 0)
    assert derive_worker_seed(1, 0) != derive_worker_seed(1, 1)
    assert derive_worker_seed(1, 0) != derive_worker_seed(2, 0)
    assert 0 <= derive_worker_seed(2**40, 999) < 2**31


def test_encode_decode_bytes_roundtrip():
    payload = {"a": b"\x00\x01\xff", "nested": {"b": [1, b"x"]}}
    encoded = encode_state(payload)
    assert encoded["a"] == {"__bytes__": "AAH/"}
    assert decode_state(encoded) == payload


def test_encode_decode_preserves_tuples():
    payload = (1, (2, 3), [4, 5])
    encoded = encode_state(payload)
    assert "__tuple__" in encoded
    assert decode_state(encoded) == payload
    assert isinstance(decode_state(encoded)[1], tuple)


def test_state_digest_stable_and_sensitive():
    one = {"torch": b"abc", "python": [1, 2]}
    two = {"python": [1, 2], "torch": b"abc"}
    assert state_digest(one) == state_digest(two)
    assert state_digest(one) != state_digest({"torch": b"abd", "python": [1, 2]})


def test_diff_states_reports_missing_and_changed():
    problems = diff_states({"a": b"1", "b": b"2"}, {"a": b"1", "c": b"3"})
    assert any("b: missing in current" in item for item in problems)
    assert any("c: missing in saved" in item for item in problems)
    assert diff_states({"a": 1}, {"a": 1}) == []


def test_required_keys_by_backend():
    assert "cuda" in required_rng_keys("cuda")
    assert "cuda" not in required_rng_keys("cpu")
    assert "worker" in required_rng_keys("cpu")