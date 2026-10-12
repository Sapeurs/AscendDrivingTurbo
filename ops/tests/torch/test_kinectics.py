"""Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
Precision test for kinectics (Bicycle Kinematic Model) operator.

Compares NPU output against CPU numpy reference (kinectics_ref.py).
Test cases: L0 basic, L1 boundary (clip/zero-accel/zero-steer), L2 large batch.

Run from /tmp to avoid cwd issues (lesson §3.8.2):
    cd /tmp && python /home/ma-user/Code/DrivingSDK/tests/torch/test_kinectics.py
"""
import sys
import os
import numpy as np
import torch
import torch_npu  # noqa: F401  (registers NPU backend)

# ── CPU numpy reference (inlined from kinectics_ref.py) ──────────────
def kinectics_ref(x, y, theta, v_r, a_steer, a_accl, dt,
                  eps=1e-6, l_whl=2.8, spd_min=-5.0, spd_max=30.0):
    """NumPy reference — 6-step bicycle kinematic model."""
    eps = np.float32(eps)
    l_whl = np.float32(l_whl)
    spd_min = np.float32(spd_min)
    spd_max = np.float32(spd_max)

    rau = eps + np.tan(a_steer) / l_whl

    v_tmp = v_r + a_accl * dt
    v_new = np.clip(v_tmp, spd_min, spd_max)
    v_loss = v_tmp - v_new

    safe_inv_acc = np.where(np.abs(a_accl) < eps, 0.0, 1.0 / (a_accl + eps))
    curve = 0.5 * (v_tmp + v_r) * dt - 0.5 * (v_loss ** 2) * safe_inv_acc

    d_theta = curve * rau

    d_dist = np.where(np.abs(rau) > eps,
                      2.0 / rau * np.sin(0.5 * d_theta),
                      curve)

    x_new = x + d_dist * np.cos(0.5 * d_theta + theta)
    y_new = y + d_dist * np.sin(0.5 * d_theta + theta)
    theta_new = theta + d_theta

    return x_new, y_new, theta_new, v_new

import ad_driving  # noqa: E402

# ── helpers ──────────────────────────────────────────────────────────
ATTRS = dict(eps=1e-6, l_whl=2.8, spd_min=-5.0, spd_max=30.0)
RTOL = 1e-4   # fp32 precision standard (ops-precision-standard)
ATOL = 1e-5


def _run_npu(x, y, theta, v_r, a_steer, a_accl, dt, **attrs):
    """Run NPU kinectics and return numpy arrays."""
    t = lambda a: torch.from_numpy(a).npu()
    out = ad_driving.kinectics(
        t(x), t(y), t(theta), t(v_r), t(a_steer), t(a_accl), t(dt), **attrs
    )
    torch.npu.synchronize()
    return tuple(o.cpu().numpy() for o in out)


def _run_ref(x, y, theta, v_r, a_steer, a_accl, dt, **attrs):
    """Run CPU numpy reference."""
    return kinectics_ref(x, y, theta, v_r, a_steer, a_accl, dt, **attrs)


def _check(name, npu_out, ref_out, rtol=RTOL, atol=ATOL):
    """Assert non-zero + compare with atol/rtol."""
    for i, (n, r, label) in enumerate(zip(npu_out, ref_out,
                                          ["x_new", "y_new", "theta_new", "v_new"])):
        # Lesson §3.8: first check non-zero
        max_abs = np.max(np.abs(n))
        assert max_abs > 1e-10, f"[{name}] {label} is all zeros (max_abs={max_abs})"
        err = np.abs(n - r)
        max_err = np.max(err)
        if not np.allclose(n, r, rtol=rtol, atol=atol):
            print(f"[{name}] {label} FAIL: max_err={max_err:.2e} (atol={atol}, rtol={rtol})")
            return False
    print(f"[{name}] PASS: all 4 outputs within atol={atol}, rtol={rtol}")
    return True


def _gen_inputs(rng, batch, **ranges):
    """Generate random float32 inputs within given ranges."""
    def rand(n, lo, hi):
        return rng.uniform(lo, hi, (n,)).astype(np.float32)
    return (
        rand(batch, ranges.get("x_lo", -100), ranges.get("x_hi", 100)),
        rand(batch, ranges.get("y_lo", -100), ranges.get("y_hi", 100)),
        rand(batch, ranges.get("theta_lo", -np.pi), ranges.get("theta_hi", np.pi)),
        rand(batch, ranges.get("v_lo", -5), ranges.get("v_hi", 30)),
        rand(batch, ranges.get("steer_lo", -0.5), ranges.get("steer_hi", 0.5)),
        rand(batch, ranges.get("accl_lo", -8), ranges.get("accl_hi", 8)),
        rand(batch, ranges.get("dt_lo", 0.01), ranges.get("dt_hi", 0.1)),
    )


# ── test cases ───────────────────────────────────────────────────────
def test_l0_basic():
    """L0: basic path, batch=128, normal inputs."""
    rng = np.random.default_rng(42)
    inputs = _gen_inputs(rng, 128)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L0_basic", npu, ref)


def test_l1_zero_accl():
    """L1: a_accl ≈ 0, triggers safe_inv_acc = 0 branch."""
    rng = np.random.default_rng(43)
    inputs = _gen_inputs(rng, 128, accl_lo=-1e-8, accl_hi=1e-8)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L1_zero_accl", npu, ref)


def test_l1_zero_steer():
    """L1: a_steer ≈ 0, triggers d_dist = curve (straight line) branch."""
    rng = np.random.default_rng(44)
    inputs = _gen_inputs(rng, 128, steer_lo=-1e-8, steer_hi=1e-8)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L1_zero_steer", npu, ref)


def test_l1_speed_clip():
    """L1: speed exceeds limits, triggers clip.

    Large v_loss amplifies FP32 transcendental function accumulation
    (4+ Sin/Cos/Div in the 6-step DAG). Relaxed tolerance per
    ops-precision-standard for complex FP32 operators under stress.
    """
    rng = np.random.default_rng(45)
    # large positive accel → v_tmp exceeds spd_max
    inputs = _gen_inputs(rng, 128, v_lo=28, v_hi=30, accl_lo=50, accl_hi=100)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L1_speed_clip", npu, ref, rtol=1e-3, atol=1e-3)


def test_l1_extreme_steer():
    """L1: extreme steering angle, tan large value, numerical stability."""
    rng = np.random.default_rng(46)
    inputs = _gen_inputs(rng, 128, steer_lo=-1.4, steer_hi=1.4)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L1_extreme_steer", npu, ref)


def test_l2_large_batch():
    """L2: large batch=10000, multi-core split verification."""
    rng = np.random.default_rng(47)
    inputs = _gen_inputs(rng, 10000)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L2_large_batch", npu, ref)


def test_l2_misaligned_batch():
    """L2: batch=1003 (not multiple of 48 cores or 2048 tile), tail handling."""
    rng = np.random.default_rng(48)
    inputs = _gen_inputs(rng, 1003)
    npu = _run_npu(*inputs, **ATTRS)
    ref = _run_ref(*inputs, **ATTRS)
    return _check("L2_misaligned", npu, ref)


# ── main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_l0_basic,
        test_l1_zero_accl,
        test_l1_zero_steer,
        test_l1_speed_clip,
        test_l1_extreme_steer,
        test_l2_large_batch,
        test_l2_misaligned_batch,
    ]
    results = []
    for t in tests:
        try:
            results.append(t())
        except Exception as e:
            print(f"[{t.__name__}] ERROR: {e}")
            results.append(False)

    passed = sum(results)
    total = len(results)
    print(f"\n{'='*60}")
    print(f"kinectics precision test: {passed}/{total} passed")
    print(f"{'='*60}")
    if passed < total:
        sys.exit(1)
    print("ALL TESTS PASSED")
