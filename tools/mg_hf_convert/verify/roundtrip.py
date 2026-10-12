from __future__ import annotations

from typing import Callable, Dict, Optional

import torch

from ..config import ModelConfig


def verify_roundtrip(
    original: Dict[str, torch.Tensor],
    reconstructed: Dict[str, torch.Tensor],
    max_abs_err: float = 1e-6,
    config: Optional[ModelConfig] = None,
    hf_to_mg_fn: Optional[Callable] = None,
    mg_to_hf_fn: Optional[Callable] = None,
    atol: Optional[float] = None,
) -> dict:
    tolerance = max_abs_err if atol is None else atol

    err = 0.0
    mismatched_keys = []

    for key in original:
        if key not in reconstructed:
            mismatched_keys.append(key)
            continue

        orig = original[key].float()
        recon = reconstructed[key].float()

        if orig.shape != recon.shape:
            mismatched_keys.append(f"{key} (shape mismatch: {orig.shape} vs {recon.shape})")
            continue

        key_err = (orig - recon).abs().max().item()
        err = max(err, key_err)

    for key in reconstructed:
        if key not in original:
            mismatched_keys.append(key)

    passed = err <= tolerance and len(mismatched_keys) == 0

    return {
        "passed": passed,
        "max_abs_err": err,
        "atol": tolerance,
        "mismatched_keys": mismatched_keys,
        "num_keys_checked": len(original),
    }
