"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch

import ad_driving._C


def kinectics(x, y, theta, v_r, a_steer, a_accl, dt,
              eps=1e-6, l_whl=2.8, spd_min=-5.0, spd_max=30.0):
    """Bicycle Kinematic Model forward update (no backward).

    All input tensors support PyTorch broadcasting semantics. Broadcasting
    is handled in the C++ layer via at::broadcast_tensors, so inputs with
    different shapes (e.g. scalar dt, or dt with a different batch dim)
    are handled correctly without a Python round-trip.

    Args:
        x, y, theta: current pose, float32
        v_r:          current speed, float32
        a_steer:      front-wheel steering angle, float32
        a_accl:       longitudinal acceleration, float32
        dt:           time step, float32 tensor or float scalar
        eps:          numerical-stability small constant (default 1e-6)
        l_whl:        wheelbase (default 2.8)
        spd_min:      speed lower bound (default -5.0)
        spd_max:      speed upper bound (default 30.0)

    Returns:
        tuple (x_new, y_new, theta_new, v_new), each float32 with broadcast shape
    """
    if x.dtype != torch.float32:
        raise TypeError(f"kinectics: only float32 is supported, got {x.dtype}")

    # dt supports float scalar or tensor; scalar is converted to 0-dim tensor
    if isinstance(dt, (int, float)):
        dt = torch.tensor(float(dt), dtype=torch.float32, device=x.device)
    elif dt.dtype != torch.float32:
        dt = dt.to(torch.float32)

    return ad_driving._C.npu_kinectics(
        x, y, theta, v_r, a_steer, a_accl, dt, eps, l_whl, spd_min, spd_max)
