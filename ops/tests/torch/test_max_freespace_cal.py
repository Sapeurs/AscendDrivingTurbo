# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# MaxFreespaceCal unit tests (self-contained, no external test package).
#
# The kernel is developed milestone by milestone, so the expected `weights`
# content depends on the built stage (MFRW_OP_STAGE / MFRW_OP_DUMP_MODE):
#   - stage 1              : placeholder (gtOut = gt, weights = 1.0f)
#   - stage 2, dump mode 2 : weights = main-component (comp) mask, 0.0/1.0
#   - stage >= 4           : real per-cell weights (bitwise gate vs golden)
#
# API / dtype / shape / in-place checks run always. The golden reference below
# is inlined (numpy/torch only) so this file has no external test dependency.
import importlib
import os
import unittest
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch_npu.testing.testcase import TestCase, run_tests

import ad_driving  # noqa: F401

# NOTE: ad_driving.ops.__init__ rebinds the package attribute `max_freespace_cal`
# to the *function*, shadowing the submodule. `from ad_driving.ops import ...`
# and `import ad_driving.ops.max_freespace_cal as ...` both yield the function,
# so fetch the submodule explicitly.
mfc = importlib.import_module("ad_driving.ops.max_freespace_cal")

SEG = dict(background=0, veh=1, vru=2, wall=3, column=4,
           obstruction=5, fs=6, curb=7, unk=255)
CW = dict(other=0.3, fs=1.0, veh=2.0, vru=2.0,
          wall=1.5, column=1.5, curb=0.8, obstruction=0.1)

PROF_SHAPES = [(4, 400, 250), (4, 800, 500), (4, 1600, 1000)]
EXT_SHAPES = [(1, 64, 64), (4, 64, 64)]

_CLASS_ORDER = ("fs", "veh", "vru", "wall", "column", "curb")


def _ccl_runs(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """对单个 2D bool 图做 4-连通行程 CCL。

    Returns dict:
        rows   : (R,) 行程所在行
        starts : (R,) 起始列（含）
        ends   : (R,) 结束列（不含）
        roots  : (R,) 根标签（同组件内取最小行程号，即扫描序最早）
        counts : {root: pixel_count}
    rows/starts/ends 按 (row, start) 扫描序排列。
    """
    h, w = mask.shape
    empty = {
        "rows": np.zeros(0, np.int64),
        "starts": np.zeros(0, np.int64),
        "ends": np.zeros(0, np.int64),
        "roots": np.zeros(0, np.int64),
        "counts": {},
    }
    if h == 0 or w == 0 or not mask.any():
        return empty

    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:w + 1] = mask.astype(np.int8)
    diff = np.diff(padded, axis=1)

    sr, sc = np.nonzero(diff == 1)      # 行程起点（列 = sc）
    er, ec = np.nonzero(diff == -1)     # 行程终点（列 = ec，不含）
    if sr.size != er.size:  # 理论上不可能
        raise AssertionError("run encode mismatch")
    n = int(sr.size)
    if n == 0:
        return empty

    rows = sr.astype(np.int64)
    starts = sc.astype(np.int64)
    ends = ec.astype(np.int64)

    per_row = np.bincount(rows, minlength=h)
    row_off = np.zeros(h + 1, dtype=np.int64)
    np.cumsum(per_row, out=row_off[1:])

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sc_l = starts.tolist()
    ec_l = ends.tolist()
    for r in range(1, h):
        i, i_end = int(row_off[r]), int(row_off[r + 1])
        j, j_end = int(row_off[r - 1]), int(row_off[r])
        if i == i_end or j == j_end:
            continue
        while i < i_end and j < j_end:
            if sc_l[i] >= ec_l[j]:
                j += 1
            elif sc_l[j] >= ec_l[i]:
                i += 1
            else:
                a, b = find(i), find(j)
                if a != b:
                    if a < b:
                        parent[b] = a
                    else:
                        parent[a] = b
                if ec_l[i] < ec_l[j]:
                    i += 1
                elif ec_l[j] < ec_l[i]:
                    j += 1
                else:
                    i += 1
                    j += 1

    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    lengths = (ends - starts).astype(np.float64)
    uniq, inv = np.unique(roots, return_inverse=True)
    pixel_counts = np.bincount(inv, weights=lengths)
    counts = {int(u): int(c) for u, c in zip(uniq.tolist(), pixel_counts.tolist())}
    return {"rows": rows, "starts": starts, "ends": ends, "roots": roots, "counts": counts}


def _paint(shape: Tuple[int, int], runs: Dict[str, np.ndarray], selected: np.ndarray) -> np.ndarray:
    """把 selected 为 True 的行程栅格化成 bool 图（向量化，无 Python 逐 run 循环）。"""
    h, w = shape
    out = np.zeros((h, w), dtype=bool)
    if not selected.any():
        return out
    rows = runs["rows"][selected]
    starts = runs["starts"][selected]
    ends = runs["ends"][selected]
    stride = w + 1
    delta = np.bincount(rows * stride + starts, minlength=h * stride).astype(np.int64)
    delta -= np.bincount(rows * stride + ends, minlength=h * stride).astype(np.int64)
    return np.cumsum(delta.reshape(h, stride), axis=1)[:, :w] > 0


def _pick_main(runs: Dict[str, np.ndarray]) -> Tuple[int, bool]:
    """argmax 像素数；平票取最小 root（扫描序最早）。无 fs 返回 (0, False)。"""
    counts = runs["counts"]
    if not counts:
        return 0, False
    best_root, best_cnt = 0, -1
    for root, cnt in counts.items():  # np.unique 升序 → 平票保留最小 root
        if cnt > best_cnt:
            best_root, best_cnt = root, cnt
    return best_root, True


def _fill_holes(comp: np.ndarray) -> np.ndarray:
    """binary_fill_holes 等价：填掉不与图像边界 4-连通的背景区域。"""
    bg = ~comp
    if not bg.any():
        return comp.copy()
    h, w = comp.shape
    rb = _ccl_runs(bg)
    if rb["roots"].size == 0:
        return comp.copy()

    border = (rb["rows"] == 0) | (rb["rows"] == h - 1) | (rb["starts"] == 0) | (rb["ends"] == w)
    border_roots = np.unique(rb["roots"][border])
    root_is_border = np.zeros(int(rb["roots"].max()) + 1, dtype=bool)
    root_is_border[border_roots] = True
    holes = _paint((h, w), rb, ~root_is_border[rb["roots"]])
    return comp | holes


def _bbox(comp: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = comp.shape
    rows_any = comp.any(axis=1)
    cols_any = comp.any(axis=0)
    y0 = int(rows_any.argmax())
    y1 = (h - 1) - int(rows_any[::-1].argmax())
    x0 = int(cols_any.argmax())
    x1 = (w - 1) - int(cols_any[::-1].argmax())
    return y0, y1, x0, x1


def _separable_dilate(maskfs_t: torch.Tensor, k: int) -> torch.Tensor:
    """可分离 max 膨胀；pad=(k//2, k-1-k//2)，与 cv2.dilate 默认 anchor 等价。"""
    if k <= 1:
        return maskfs_t
    left = k // 2
    right = k - 1 - left
    m = maskfs_t.unsqueeze(1).float()
    m = F.pad(m, (0, 0, left, right))                      # H 方向
    m = F.max_pool2d(m, kernel_size=(k, 1), stride=1)
    m = F.pad(m, (left, right, 0, 0))                      # W 方向
    return F.max_pool2d(m, kernel_size=(1, k), stride=1).squeeze(1).bool()


def _golden_reference(
    gt: torch.Tensor,
    dilate_size: int,
    seg_class_str2int: Dict[str, int],
    class_loss_weight_in_fsregion: Dict[str, float],
    fill_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MaxFreespaceCal golden。

    Args:
        gt: (B,H,W) int32/int64，逐格语义 id（**不会被修改**）。
        dilate_size: 膨胀核边长 k>=1，k=1 表示不膨胀。
        seg_class_str2int: {'fs':6, 'unk':255, 'veh':1, ...}。
        class_loss_weight_in_fsregion: {'other':0.3, 'fs':1.0, ...}。
        fill_mode: 0=全图填洞（生产口径），1=bbox 填洞。

    Returns:
        (gt_out, weights): gt_out 与 gt 同 shape/dtype；weights (B,H,W) float32。
    """
    if not torch.is_tensor(gt):
        raise TypeError("gt must be a torch.Tensor, got %r" % (type(gt),))
    if gt.dim() != 3:
        raise ValueError("gt must be (B,H,W), got %r" % (tuple(gt.shape),))
    if gt.dtype not in (torch.int32, torch.int64):
        raise TypeError("gt dtype must be int32/int64, got %s" % (gt.dtype,))

    k = int(dilate_size)
    if k < 1:
        raise ValueError("dilate_size must be >= 1, got %d" % (k,))
    fill_mode = int(fill_mode)
    if fill_mode not in (0, 1):
        raise ValueError("fill_mode must be 0 or 1, got %d" % (fill_mode,))

    b, h, w = (int(x) for x in gt.shape)
    if b <= 0 or h <= 0 or w <= 0:
        raise ValueError("empty gt is not supported: %r" % (tuple(gt.shape),))

    device = gt.device
    seg = seg_class_str2int
    cw = class_loss_weight_in_fsregion
    fs = int(seg["fs"])
    unk = int(seg["unk"])

    gt_np = gt.detach().to("cpu").numpy()
    binary = gt_np == fs

    # --- 1) 每样本 CCL → 主域 → bbox → rejected/valid -----------------------
    maskfs = np.zeros((b, h, w), dtype=bool)
    rejected = np.zeros((b,), dtype=bool)
    for bi in range(b):
        comp_mask = binary[bi]
        if not comp_mask.any():
            continue
        runs = _ccl_runs(comp_mask)
        main_root, has_fs = _pick_main(runs)
        if not has_fs:
            continue
        comp = _paint((h, w), runs, runs["roots"] == main_root)
        if not comp.any():
            continue
        y0, y1, x0, x1 = _bbox(comp)
        if ((x1 - x0) * 3 < w) and ((y1 - y0) * 3 < h):
            rejected[bi] = True
            continue
        if fill_mode == 0:
            maskfs[bi] = _fill_holes(comp)
        else:
            sub = comp[y0:y1 + 1, x0:x1 + 1]
            maskfs[bi, y0:y1 + 1, x0:x1 + 1] = _fill_holes(sub)

    # --- 2) 膨胀（device 上做，与生产实现一致）-----------------------------
    maskfs_t = torch.from_numpy(np.ascontiguousarray(maskfs)).to(device)
    maskdil_t = _separable_dilate(maskfs_t, k)

    # --- 3) gt 修补（先修再算权重）-----------------------------------------
    gt_out_np = gt_np.copy()
    gt_out_np[(gt_out_np == unk) & maskfs] = fs
    gt_out = torch.from_numpy(np.ascontiguousarray(gt_out_np)).to(device=device, dtype=gt.dtype)
    if gt_out.device != device:
        gt_out = gt_out.to(device)

    # --- 4) 逐格权重（顺序与生产实现完全一致）-------------------------------
    weights = torch.ones((b, h, w), dtype=torch.float32, device=device)
    weights[maskdil_t] = float(cw["other"])
    for name in _CLASS_ORDER:
        sel = torch.logical_and(gt_out == int(seg[name]), maskdil_t)
        weights[sel] = float(cw[name])
    sel_obs = torch.logical_and(gt_out == int(seg["obstruction"]), maskfs_t)
    weights[sel_obs] = float(cw["obstruction"])

    if rejected.any():
        idx = torch.from_numpy(np.nonzero(rejected)[0]).to(device)
        weights[idx] = 0.0

    return gt_out, weights

# ---------------------------------------------------------------------------
# Test inputs / helpers
# ---------------------------------------------------------------------------
def _make_gt(b, h, w, seed=20261203):
    """Deterministic gt that hits main component / ring / holes / obstruction."""
    rng = np.random.default_rng(seed)
    gt = np.zeros((b, h, w), dtype=np.int32)
    y0, y1 = int(h * 0.20), int(h * 0.80)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    gt[:, y0:y1, x0:x1] = SEG["fs"]
    gt[:, max(0, y0 - 3):y0, x0:x1] = SEG["veh"]
    gt[:, y1:min(h, y1 + 3), x0:x1] = SEG["curb"]
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    gt[:, cy:cy + 5, cx:cx + 5] = SEG["unk"]
    gt[:, y0 + 3:y0 + 6, x0 + 3:x0 + 6] = SEG["obstruction"]
    # a small independent freespace island (must not win)
    gt[:, 2:6, 2:6] = SEG["fs"]
    # sprinkle a few class ids
    mask = rng.random((b, h, w)) < 0.01
    gt[mask] = rng.choice([SEG["vru"], SEG["wall"], SEG["column"]], size=mask.sum())
    return gt


def _golden_comp_mask(gt_cpu, seg):
    """M2 dump mode 2 expected output: main component (comp) mask, 0.0/1.0.

    Mirrors kernel K0/K1:
    - 4-connected run CCL, union keeps min label, argmax ties pick min label
    - rejected (3*(x1-x0) < W and 3*(y1-y0) < H) -> whole sample 0.0
    """
    b, h, w = gt_cpu.shape
    fs = int(seg["fs"])
    comp = np.zeros((b, h, w), dtype=bool)
    for bi in range(b):
        binary = gt_cpu[bi] == fs
        if not binary.any():
            continue
        runs = _ccl_runs(binary)
        main_root, has_fs = _pick_main(runs)
        if not has_fs:
            continue
        cur = _paint((h, w), runs, runs["roots"] == main_root)
        if not cur.any():
            continue
        y0, y1, x0, x1 = _bbox(cur)
        if ((x1 - x0) * 3 < w) and ((y1 - y0) * 3 < h):
            continue  # rejected -> all 0.0, same as kernel inComp check
        comp[bi] = cur
    return comp.astype(np.float32)


def _load_reference():
    """Reference for the stage>=4 bitwise gate.

    Prefer MFRW_REF_IMPL="module:function"; otherwise use the inlined golden.
    """
    spec = os.environ.get("MFRW_REF_IMPL", "").strip()
    if ":" in spec:
        mod_name, fn_name = spec.split(":", 1)
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name)
            if callable(fn):
                return fn
        except Exception:
            pass
    return _golden_reference


class TestMaxFreespaceCal(TestCase):
    def setUp(self):
        self._saved_impl = mfc.op_impl()
        mfc.set_impl("npu")

    def tearDown(self):
        mfc.set_impl(self._saved_impl)

    def _run(self, gt_cpu, dilate=3, fill_mode=0):
        gt = torch.from_numpy(gt_cpu).npu()
        before = gt.clone()
        out_gt, weights = mfc.max_freespace_cal(gt, dilate, SEG, CW, fill_mode=fill_mode)
        return gt, before, out_gt, weights

    def test_api_contract(self):
        """API contract + milestone (M1 placeholder / M2 comp mask) weights."""
        if not hasattr(mfc, "op_dump_mode"):
            self.skipTest("installed ad_driving wheel is stale: reinstall it "
                          "(op_dump_mode / MFRW_OP_DUMP_MODE missing)")
        stage = mfc.op_stage()
        dump_mode = mfc.op_dump_mode()
        for shape in PROF_SHAPES + EXT_SHAPES:
            gt_cpu = _make_gt(*shape)
            gt, before, out_gt, weights = self._run(gt_cpu)
            self.assertIs(out_gt, gt, "gt must be returned in place")
            self.assertEqual(tuple(weights.shape), tuple(gt.shape))
            self.assertEqual(weights.dtype, torch.float32)
            # M4 does unk -> fs patching; before that gt must stay unchanged
            self.assertTrue(torch.equal(gt, before), "kernel must not modify gt before M4")

            if stage == 1:
                self.assertTrue(torch.equal(weights, torch.ones_like(weights)),
                                "stage-1 placeholder must return weights == 1.0")
            elif stage == 2 and dump_mode == 2:
                expect = torch.from_numpy(_golden_comp_mask(gt_cpu, SEG)).npu()
                mismatch = int((weights != expect).sum())
                self.assertEqual(mismatch, 0,
                                 "M2 comp mask mismatch: %d cells (shape=%s)" % (mismatch, shape))
            else:
                # M3/M4: weights may only take configured constants
                allowed = {float(np.float32(v)) for v in
                           (1.0, 0.0, CW["other"], CW["obstruction"],
                            CW["fs"], CW["veh"], CW["vru"],
                            CW["wall"], CW["column"], CW["curb"])}
                bad = [v for v in torch.unique(weights).tolist() if v not in allowed]
                self.assertFalse(bad, "illegal weight values: %r" % (bad[:5],))

    def test_int64_input(self):
        gt_cpu = _make_gt(4, 64, 64).astype(np.int64)
        gt = torch.from_numpy(gt_cpu).npu()
        before = gt.clone()
        out_gt, weights = mfc.max_freespace_cal(gt, 3, SEG, CW)
        self.assertIs(out_gt, gt)
        self.assertEqual(gt.dtype, torch.int64, "int64 in / int64 out")
        self.assertTrue(torch.equal(gt, before))
        self.assertEqual(weights.dtype, torch.float32)

    def test_edge_cases(self):
        h, w = 64, 64
        cases = {
            "dilate1": (_make_gt(4, h, w), 1),
            "dilate5": (_make_gt(4, h, w), 5),
            "no_fs": (np.ones((4, h, w), dtype=np.int32) * SEG["veh"], 3),
            "tiny_island": (np.zeros((4, h, w), dtype=np.int32), 3),
        }
        cases["tiny_island"][0][:, 10:12, 10:12] = SEG["fs"]
        for name, (gt_cpu, dilate) in cases.items():
            gt, before, out_gt, weights = self._run(gt_cpu, dilate=dilate)
            self.assertIs(out_gt, gt, name)
            self.assertEqual(tuple(weights.shape), tuple(gt.shape), name)
            self.assertTrue(torch.equal(gt, before), name)

    def test_fallback_switch(self):
        mfc.set_torch_fallback(
            lambda g, k, s, cw: (g, torch.full_like(g, 7.0, dtype=torch.float32)))
        mfc.set_impl("torch")
        gt_cpu = _make_gt(2, 32, 32)
        gt = torch.from_numpy(gt_cpu).npu()
        out_gt, weights = mfc.max_freespace_cal(gt, 3, SEG, CW)
        self.assertIs(out_gt, gt)
        self.assertTrue(torch.equal(weights, torch.full_like(weights, 7.0)))

    @unittest.skipUnless(mfc.op_stage() >= 4, "bitwise gate runs at stage 4")
    def test_bitwise_vs_reference(self):
        ref = _load_reference()
        if ref is None:
            self.skipTest("torch reference not importable; set MFRW_REF_IMPL=module:function")
        for shape in PROF_SHAPES + EXT_SHAPES:
            for dilate in (1, 3, 5):
                gt_cpu = _make_gt(*shape)
                gt_ref = torch.from_numpy(gt_cpu.copy()).npu()
                gt_new = torch.from_numpy(gt_cpu.copy()).npu()
                ref_gt, ref_w = ref(gt_ref, dilate, SEG, CW)
                new_gt, new_w = mfc.max_freespace_cal(gt_new, dilate, SEG, CW)
                self.assertTrue(torch.equal(ref_gt, new_gt),
                                "gt mismatch shape=%s k=%d" % (shape, dilate))
                self.assertTrue(torch.equal(ref_w, new_w),
                                "weights mismatch shape=%s k=%d" % (shape, dilate))


if __name__ == "__main__":
    run_tests()
