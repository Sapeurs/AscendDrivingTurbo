"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

BEVFusion padding-mask valid ratio operator.

Reference implementation (mmdet3d BEVFusionHead._get_valid_ratio)::

    def _get_valid_ratio(mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

This module exposes the same semantics through the NPU custom op
``AdDrivingGetValidRatio`` (AscendC kernel targets ascend910b / ascend910_93 /
ascend950), returning shape ``(B, 2)`` = ``[valid_ratio_w, valid_ratio_h]``.
"""

import torch

import ad_driving._C


def get_valid_ratio(mask: torch.Tensor) -> torch.Tensor:
    """Compute per-batch valid ratios of a ``(B, H, W)`` padding mask.

    Args:
        mask: Bool or float32 tensor of shape ``(B, H, W)`` on NPU.
            ``True`` / ``1.0`` marks padded (invalid) positions.

    Returns:
        torch.Tensor: float32 tensor of shape ``(B, 2)`` containing
        ``[valid_ratio_w, valid_ratio_h]`` per batch.
    """
    if mask.dim() != 3:
        raise ValueError(
            f"mask.dim() must be 3, but got: {mask.dim()}"
        )
    if mask.dtype not in (torch.bool, torch.float32):
        raise TypeError(f"mask dtype must be bool or float32, but got {mask.dtype}")
    if not mask.is_contiguous():
        mask = mask.contiguous()
    return ad_driving._C.npu_get_valid_ratio(mask)


def get_valid_ratio_ref(mask: torch.Tensor) -> torch.Tensor:
    """CPU/device reference implementation of the NPU ``AdDrivingGetValidRatio`` op.

    Semantics match the mmdet3d ``_get_valid_ratio`` exactly (shape
    ``(B, 2)`` = ``[valid_ratio_w, valid_ratio_h]``), but unlike the
    original it accepts a *float32* 0/1 mask as well as a bool mask.

    .. note::
        ``~mask`` (``operator.invert``) is only supported on integer and
        Boolean tensors in PyTorch, so passing a float32 mask straight to
        the mmdet3d snippet raises::

            TypeError: ~ (operator.invert) is only implemented on
            integer and Boolean-type tensors

        Mask is therefore normalized first: bool -> 0/1 float, then
        ``valid = 1 - mask`` (via ``~`` for bool paths, subtraction for
        float paths).

    Args:
        mask: bool or float32 ``(B, H, W)`` mask, ``True``/``1.0`` = padded.

    Returns:
        torch.Tensor: float32 ``(B, 2)`` = ``[valid_ratio_w, valid_ratio_h]``.
    """
    if mask.dim() != 3:
        raise ValueError(f"mask.dim() must be 3, but got: {mask.dim()}")
    if mask.dtype == torch.bool:
        not_mask = ~mask  # bool NOT is well-defined
    elif mask.dtype == torch.float32:
        not_mask = 1.0 - mask  # 0/1 mask: avoid `~` on float (TypeError)
    else:
        raise TypeError(f"mask dtype must be bool or float32, but got {mask.dtype}")

    _, H, W = mask.shape
    valid_H = torch.sum(not_mask[:, :, 0], 1)  # first column, per batch
    valid_W = torch.sum(not_mask[:, 0, :], 1)  # first row, per batch
    valid_ratio_h = valid_H.float() / H
    valid_ratio_w = valid_W.float() / W
    valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
    return valid_ratio


# Alias matching the mmdet3d reference name for drop-in usage, e.g.
#   from ad_driving import _get_valid_ratio
#   valid_ratio = _get_valid_ratio(padding_mask)
_get_valid_ratio = get_valid_ratio
