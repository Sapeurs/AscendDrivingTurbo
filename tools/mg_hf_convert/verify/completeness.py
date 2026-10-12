from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def verify_completeness(
    original: Dict[str, torch.Tensor],
    reconstructed: Dict[str, torch.Tensor],
    expected_keys: Optional[List[str]] = None,
    expected_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    check_nan: bool = True,
    check_inf: bool = True,
) -> dict:
    errors: List[str] = []
    warnings: List[str] = []

    original_keys = set(original.keys())
    reconstructed_keys = set(reconstructed.keys())

    keys_match = original_keys == reconstructed_keys
    if not keys_match:
        missing = original_keys - reconstructed_keys
        extra = reconstructed_keys - original_keys
        for k in sorted(missing):
            errors.append(f"Missing key: {k}")
        for k in sorted(extra):
            errors.append(f"Extra key: {k}")

    shapes_match = True
    for key in original_keys & reconstructed_keys:
        if original[key].shape != reconstructed[key].shape:
            shapes_match = False
            errors.append(f"Shape mismatch for {key}: {original[key].shape} vs {reconstructed[key].shape}")

    dtypes_match = True
    for key in original_keys & reconstructed_keys:
        if original[key].dtype != reconstructed[key].dtype:
            dtypes_match = False
            errors.append(f"Dtype mismatch for {key}: {original[key].dtype} vs {reconstructed[key].dtype}")

    no_nan_inf = True
    for key, tensor in original.items():
        if tensor.is_floating_point():
            if torch.isnan(tensor).any().item():
                no_nan_inf = False
                errors.append(f"NaN detected in original {key}")
            if torch.isinf(tensor).any().item():
                no_nan_inf = False
                errors.append(f"Inf detected in original {key}")

    for key, tensor in reconstructed.items():
        if tensor.is_floating_point():
            if torch.isnan(tensor).any().item():
                no_nan_inf = False
                errors.append(f"NaN detected in reconstructed {key}")
            if torch.isinf(tensor).any().item():
                no_nan_inf = False
                errors.append(f"Inf detected in reconstructed {key}")

    passed = len(errors) == 0

    return {
        "passed": passed,
        "keys_match": keys_match,
        "shapes_match": shapes_match,
        "dtypes_match": dtypes_match,
        "no_nan_inf": no_nan_inf,
        "errors": errors,
        "warnings": warnings,
        "num_keys": len(original),
    }
