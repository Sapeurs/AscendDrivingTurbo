# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Python facade of MaxFreespaceCal.
#
# Drop-in replacement for:
#   ca_opx/utils/max_freespace_region_weights_impl.py
#       :: max_freespace_region_weights_batched_torch_impl
#
# Contract (identical to the torch version):
#   gt      : (B, H, W) int32/int64, class-id map (modified in place)
#   returns : (gt, weights)  weights: (B, H, W) float32
#
# Milestone note: the device kernel is currently M2 (run-encode + 4-connected
# CCL + main-component selection).  It does NOT produce the final weights yet;
# with dump mode 2 the `weights` output carries the main-component mask
# (1.0 = main component, 0.0 = otherwise).  Therefore the default
# implementation stays "torch" (fallback) and the NPU path must be enabled
# explicitly with MFRW_IMPL=npu.  Once the kernel reaches stage 4
# (CCL + fill + weights), flip the default to "npu".
import os
import threading

import torch

import ad_driving._C

_IDS_ORDER = ("fs", "veh", "vru", "wall", "column", "curb", "obstruction", "unk")
# NOTE: class_loss_weight_in_fsregion has no 'unk' entry (unknown cells are repaired
# to freespace before weighting).  Keep a 0.0 placeholder so the op still receives
# a fixed-length float32[8] table.
_W_ORDER = ("fs", "veh", "vru", "wall", "column", "curb", "obstruction")

_CFG_CACHE = {}
_CFG_LOCK = threading.Lock()
_FALLBACK = None

_IMPL = os.environ.get("MFRW_IMPL", "torch").strip().lower()
# Must stay in sync with op_host/max_freespace_cal.cpp (OP_STAGE / OP_DUMP_MODE).
# They are compile-time constants in the kernel, so the operator cannot report
# them; the env vars let the test side follow the built kernel.
_STAGE = int(os.environ.get("MFRW_OP_STAGE", "2"))
_DUMP_MODE = int(os.environ.get("MFRW_OP_DUMP_MODE", "2"))


def op_stage():
    """Current kernel stage: 1=placeholder, 2=CCL, 3=fill, 4=full."""
    return _STAGE


def op_dump_mode():
    """Current kernel dump mode: 0=normal, 2=comp mask, 3=maskfs, 4=maskdil."""
    return _DUMP_MODE


def op_impl():
    """Current implementation selector: 'torch' or 'npu'."""
    return _IMPL


def set_impl(impl):
    """Force implementation at runtime ('torch' or 'npu'). Intended for A/B tests."""
    global _IMPL
    impl = str(impl).strip().lower()
    if impl not in ("torch", "npu"):
        raise ValueError("impl must be 'torch' or 'npu', got %r" % (impl,))
    _IMPL = impl
    return _IMPL


def set_torch_fallback(fn):
    """Register the reference torch implementation used when impl == 'torch'."""
    global _FALLBACK
    if not callable(fn):
        raise TypeError("fallback must be callable")
    _FALLBACK = fn
    return fn


def _get_cfg(seg_class_str2int, class_loss_weight_in_fsregion, device):
    """Build (ids, weights) once per (config, device).

    weights order: fs,veh,vru,wall,column,curb,obstruction,unk,other
    (unk slot is unused by the kernel and filled with 0.0; other is the ring baseline).
    NOTE: float()/int() are evaluated only on a cache miss.  This is what keeps
    the per-call cost free of `.item()` when the caller passes 0-dim tensors.
    """
    ids = tuple(int(seg_class_str2int[k]) for k in _IDS_ORDER)
    ws = tuple(float(class_loss_weight_in_fsregion[k]) for k in _W_ORDER)
    ws = ws + (0.0, float(class_loss_weight_in_fsregion["other"]))
    key = (ids, ws, str(device))
    with _CFG_LOCK:
        cfg = _CFG_CACHE.get(key)
        if cfg is None:
            ids_t = torch.tensor(ids, dtype=torch.int32, device=device)
            ws_t = torch.tensor(ws, dtype=torch.float32, device=device)
            cfg = (ids_t, ws_t)
            _CFG_CACHE[key] = cfg
        return cfg


def _require_fallback():
    if _FALLBACK is None:
        raise RuntimeError(
            "MaxFreespaceCal: MFRW_IMPL=torch but no fallback registered. "
            "Call max_freespace_cal.set_torch_fallback(fn) first, or set "
            "MFRW_IMPL=npu to use the device operator."
        )
    return _FALLBACK


def max_freespace_cal(gt, dilate_size, seg_class_str2int, class_loss_weight_in_fsregion, fill_mode=0):
    """See module docstring.  `fill_mode`: 0=full-image fill (impl.py), 1=bbox fill."""
    if _IMPL != "npu":
        return _require_fallback()(gt, dilate_size, seg_class_str2int, class_loss_weight_in_fsregion)

    if not gt.is_npu:
        raise RuntimeError("MaxFreespaceCal NPU path requires a NPU tensor (got %s)." % (gt.device,))

    gt_in = gt if gt.dtype == torch.int32 else gt.to(torch.int32)
    if not gt_in.is_contiguous():
        gt_in = gt_in.contiguous()

    ids, ws = _get_cfg(seg_class_str2int, class_loss_weight_in_fsregion, gt.device)
    gt_out, weights = ad_driving._C.npu_max_freespace_cal(
        gt_in, ids, ws, int(dilate_size), int(fill_mode)
    )

    # Preserve the torch function's in-place semantics.  aclnn uses a separate
    # output tensor, so we copy it back; the copy is device-side and tiny.
    if gt_out.data_ptr() != gt.data_ptr():
        gt.copy_(gt_out)

    return gt, weights


# Alias so the ca_opx op file can switch without changing the call site name.
max_freespace_region_weights = max_freespace_cal

__all__ = [
    "max_freespace_cal",
    "max_freespace_region_weights",
    "op_stage",
    "op_dump_mode",
    "op_impl",
    "set_impl",
    "set_torch_fallback",
]
