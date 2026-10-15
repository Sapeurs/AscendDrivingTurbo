"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
import os
import time
 
import numpy as np
import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import
import warnings
from torch import nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable
 
from ad_driving import SparseConvTensor, SparseMaxPool3d  # ad_driving 算子导入路径
from ad_driving._C import npu_scatter_add  # 反向优化对比辅助所用的 ad_driving scatter_add 算子
from ad_driving._C import (  # 用于复现算子正向流水以构造反向对比数据
    npu_sparse_conv3d,
    unique_voxel,
    npu_sparse_max,
)
 
os.environ.setdefault("ASCEND_LAUNCH_BLOCKING", "1")
warnings.filterwarnings("ignore")
 
# spconv `indice_maxpool` 累加器初值 0 -> max(0, 激活特征)，mx_driving 内核对齐。
SPCONV_MAXPOOL_INIT = 0.0
ATOL = 1e-5        # 正向特征对齐阈值
BWD_ATOL = 1e-4    # 反向梯度对齐阈值 (fp32 归约)
 
 
def save_sparse_tensor(sparse_tensor, save_path):
    sparse_data_dict = {
        'features': sparse_tensor.features.cpu(),
        'indices': sparse_tensor.indices.cpu(),
        'spatial_shape': sparse_tensor.spatial_shape,
        'batch_size': sparse_tensor.batch_size
    }
    torch.save(sparse_data_dict, save_path)
    print(f"成功将 SparseConvTensor 保存至: {save_path}")
 
 
def load_sparse_tensor(load_path, device="npu"):
    sparse_data_dict = torch.load(load_path)
    features = sparse_data_dict['features'].to(device)
    indices = sparse_data_dict['indices'].to(device)
    spatial_shape = sparse_data_dict['spatial_shape']
    batch_size = sparse_data_dict['batch_size']
    return SparseConvTensor(features, indices, spatial_shape, batch_size)
 
 
def generate_dense_tensor(batch_size, channels, spatial_shape, sparsity, device="npu"):
    """生成带体素级稀疏的 dense 张量 [B, C, D, H, W] (非激活体素为 0) 及激活掩码 [B, D, H, W]。"""
    d, h, w = spatial_shape
    dense = torch.randn(batch_size, channels, d, h, w, device=device)
    mask = torch.rand(batch_size, d, h, w, device=device) > sparsity
    dense = dense * mask.unsqueeze(1).to(dense.dtype)
    return dense, mask
 
 
def dense_to_sparse_conv_tensor(dense, mask, spatial_shape, batch_size):
    """从 dense 张量的激活体素构造 SparseConvTensor。"""
    b_idx, d_idx, h_idx, w_idx = torch.where(mask)
    indices = torch.stack([b_idx, d_idx, h_idx, w_idx], dim=1).to(torch.int32)
    features = dense[b_idx, :, d_idx, h_idx, w_idx].contiguous()
    return SparseConvTensor(features, indices, spatial_shape, batch_size)
 
 
def _as_triple(value):
    return (value,) * 3 if isinstance(value, int) else tuple(value)
 
 
def _build_pool_pairs(features, indices, spatial_shape, batch_size,
                      kernel_size, stride, padding):
    """构造正向/反向共用的 (输入行, 输出全局索引) 索引对，及保留的输出位置。
 
    对齐 spconv ``ops.get_indice_pairs`` + ``outids``：逐 kernel 偏移将输入体素对齐到
    其映射的输出网格位置，仅保留在界对。``count[g] > 0`` 选出保留的输出位置
    (= spconv ``outids``)。
    """
    kz, kh, kw = kernel_size
    sz, sh, sw = stride
    pz, ph, pw = padding
    d, h, w = spatial_shape
    out_d = (d + 2 * pz - kz) // sz + 1
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (w + 2 * pw - kw) // sw + 1
    out_shape = (out_d, out_h, out_w)
    out_volume = out_d * out_h * out_w
    total = batch_size * out_volume
    channels = features.shape[1] if features.dim() == 2 else 1
    dev = features.device
    cin = torch.empty((0,), dtype=torch.long, device=dev)
    cg = torch.empty((0,), dtype=torch.long, device=dev)
    if features.shape[0] > 0:
        b = indices[:, 0].long()
        z = indices[:, 1].long()
        y = indices[:, 2].long()
        x = indices[:, 3].long()
        rows_list, grids_list = [], []
        for i in range(kz):
            for j in range(kh):
                for k in range(kw):
                    aligned = ((z + pz - i) % sz == 0) & \
                              ((y + ph - j) % sh == 0) & \
                              ((x + pw - k) % sw == 0)
                    if not aligned.any():
                        continue
                    oz = (z[aligned] + pz - i) // sz
                    oy = (y[aligned] + ph - j) // sh
                    ox = (x[aligned] + pw - k) // sw
                    valid = (oz >= 0) & (oz < out_d) & \
                            (oy >= 0) & (oy < out_h) & \
                            (ox >= 0) & (ox < out_w)
                    if not valid.any():
                        continue
                    rows = torch.where(aligned)[0][valid]
                    bb = b[aligned][valid]
                    g = bb * out_volume + oz[valid] * (out_h * out_w) + \
                        oy[valid] * out_w + ox[valid]
                    rows_list.append(rows)
                    grids_list.append(g)
        if rows_list:
            cin = torch.cat(rows_list)
            cg = torch.cat(grids_list)
 
    count = torch.zeros((total,), dtype=torch.long, device=dev)
    if cg.numel() > 0:
        count.scatter_add_(0, cg, torch.ones_like(cg))
    keep = count > 0
    gid = torch.where(keep)[0]
    out_b = gid // out_volume
    rem = gid % out_volume
    out_oz = rem // (out_h * out_w)
    rem = rem % (out_h * out_w)
    out_oy = rem // out_w
    out_ox = rem % out_w
    out_indices = torch.stack([out_b, out_oz, out_oy, out_ox], dim=1).to(torch.int32)
    return (cin, cg, gid, out_indices, out_shape, total,
            out_volume, out_h, out_w, channels)
 
 
class _SparseMaxPool3dSpconvFn(Function):
    """参考实现 (spconv 语义) 的 autograd Function，含正向与反向。
 
    正向: ``out[o] = max(0, max(窗口内激活特征))`` (累加器初值 0)。
    反向: 逐通道 argmax 等值路由 ``din[in] += grad_out[out] * (f[in]==out[out])``，
    与 spconv ``indice_maxpool_backward`` 一致 (含全负窗口 out=0 无匹配不回传的语义)。
    """
 
    @staticmethod
    def forward(ctx, features, indices, spatial_shape, batch_size,
                kernel_size, stride, padding):
        cin, cg, gid, out_indices, out_shape, total, out_volume, \
            out_h, out_w, channels = _build_pool_pairs(
                features, indices, spatial_shape, batch_size,
                kernel_size, stride, padding)
        m_buf = torch.full((total, channels), SPCONV_MAXPOOL_INIT,
                           dtype=features.dtype, device=features.device)
        if cg.numel() > 0:
            cf = features[cin]
            m_buf.scatter_reduce_(0, cg.unsqueeze(1).expand(-1, channels), cf,
                                   reduce="amax", include_self=True)
        out_features = m_buf[gid]
        ctx.save_for_backward(features, out_features, cin, cg, gid)
        ctx.total = total
        ctx.channels = channels
        ctx.out_shape = out_shape
        return out_features, out_indices
 
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_indices=None):
        features, out_features, cin, cg, gid = ctx.saved_tensors
        if features.shape[0] == 0 or cin.numel() == 0:
            return torch.zeros_like(features), None, None, None, None, None, None
        total = ctx.total
        channels = ctx.channels
        g2row = torch.full((total,), -1, dtype=torch.long, device=features.device)
        g2row[gid] = torch.arange(gid.shape[0], device=features.device)
        out_row = g2row[cg]
        feat_at_in = features[cin]
        out_at_row = out_features[out_row]
        mask = (feat_at_in == out_at_row)
        contrib = grad_output[out_row] * mask
        din = torch.zeros_like(features)
        din.scatter_add_(0, cin.unsqueeze(1).expand(-1, channels), contrib.to(din.dtype))
        return din, None, None, None, None, None, None
 
 
class SparseMaxPool3d_spconv(nn.Module):
    """spconv SparseMaxPool3d 的忠实 Python 移植 (参考实现，含正反向)。
 
    对每个输出窗口，累加器以 0 为初值做逐元素 max -> 结果 = max(0, 激活特征)，
    与 spconv `indice_maxpool` (torch.zeros 初值 + cumm maxpool_forward) 一致。
    保留位置: 窗口内至少含 1 个激活输入体素 (count > 0)，与 spconv `outids` 一致。
    反向: 逐通道 argmax 路由，与 spconv `indice_maxpool_backward` 一致。
    """
 
    def __init__(self, kernel_size, stride=1, padding=0):
        super().__init__()
        self.kernel_size = _as_triple(kernel_size)
        self.stride = _as_triple(stride if stride is not None else self.kernel_size)
        self.padding = _as_triple(padding)
 
    def forward(self, sparse_tensor: SparseConvTensor) -> SparseConvTensor:
        features = sparse_tensor.features
        indices = sparse_tensor.indices
        spatial_shape = sparse_tensor.spatial_shape
        batch_size = sparse_tensor.batch_size
        out_features, out_indices = _SparseMaxPool3dSpconvFn.apply(
            features, indices, spatial_shape, batch_size,
            self.kernel_size, self.stride, self.padding)
        kz, kh, kw = self.kernel_size
        sz, sh, sw = self.stride
        pz, ph, pw = self.padding
        d, h, w = spatial_shape
        out_d = (d + 2 * pz - kz) // sz + 1
        out_h = (h + 2 * ph - kh) // sh + 1
        out_w = (w + 2 * pw - kw) // sw + 1
        out_shape = (out_d, out_h, out_w)
        return SparseConvTensor(out_features, out_indices, out_shape, batch_size)
 
 
def compare_sparse_tensors(spconv: SparseConvTensor, actual: SparseConvTensor,
                           atol: float = ATOL):
    """稀疏级逐位置对比 (输出行序可能不同，用 (b,d,h,w)->特征 字典做集合级对比)。"""
    s_idx = spconv.indices.cpu().numpy()
    s_feat = spconv.features.cpu().numpy()
    a_idx = actual.indices.cpu().numpy()
    a_feat = actual.features.cpu().numpy()
 
    def to_dict(idx, feat):
        return {tuple(r): feat[i] for i, r in enumerate(idx)}
 
    s_dict = to_dict(s_idx, s_feat)
    a_dict = to_dict(a_idx, a_feat)
    s_keys = set(s_dict.keys())
    a_keys = set(a_dict.keys())
    common = s_keys & a_keys
    index_diff = len(s_keys - a_keys) + len(a_keys - s_keys)
 
    max_diff = 0.0
    for pos in common:
        cur = float(np.max(np.abs(s_dict[pos] - a_dict[pos])))
        if cur > max_diff:
            max_diff = cur
    return max_diff, index_diff
 
 
def _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device):
    dense, mask = generate_dense_tensor(batch_size, channels, spatial_shape, sparsity, device)
    return dense_to_sparse_conv_tensor(dense, mask, spatial_shape, batch_size)
 
 
def run_forward_correctness(
    batch_size=1, spatial_shape=(3, 3, 3), channels=8, sparsity=0.5,
    kernel_size=2, stride=1, padding=1, device=None,
):
    """正向正确性: 对比 SparseMaxPool3d_spconv 与 ad_driving.SparseMaxPool3d。"""
    if device is None:
        device = torch.device('npu:0')
    sparse_input = _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device)
    spconv_op = SparseMaxPool3d_spconv(kernel_size=kernel_size, stride=stride, padding=padding)
    mx_op = SparseMaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding).to(device)
 
    spconv_output = spconv_op(sparse_input)
    actual_output = mx_op(sparse_input)
    max_diff, index_diff = compare_sparse_tensors(spconv_output, actual_output, atol=ATOL)
    status = "PASS" if (index_diff == 0 and max_diff < ATOL) else "FAIL"
    return max_diff, index_diff, status
 
 
def run_backward_correctness(
    batch_size=1, spatial_shape=(3, 3, 3), channels=8, sparsity=0.5,
    kernel_size=2, stride=1, padding=1, device=None,
):
    """反向正确性: 对比两侧 din (输入特征梯度)，逐元素最大误差。
 
    两侧用同一份 (features, indices) 输入 (各自 clone 并 requires_grad)；按同一逻辑
    输出位置 (按坐标 tuple 去重) 喂入相同梯度，再以 torch.autograd.grad 取 din 逐元素对比。
    输入行序一致 (同一 indices)，故 din 可直接逐元素比较。
    """
    if device is None:
        device = torch.device('npu:0')
    sparse_input = _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device)
    cfg = (batch_size, spatial_shape, channels, sparsity, kernel_size, stride, padding)
 
    # 空输入: ad_driving 算子不支持空输入 (aclnnUniqueVoxel 报错)，此处仅校验参考侧。
    if sparse_input.features.shape[0] == 0:
        ref_in = sparse_input.features.detach().clone().requires_grad_(True)
        ref_sin = SparseConvTensor(ref_in, sparse_input.indices, sparse_input.spatial_shape,
                                   sparse_input.batch_size)
        ref_out = SparseMaxPool3d_spconv(kernel_size=kernel_size, stride=stride,
                                         padding=padding)(ref_sin)
        grad = torch.zeros(0, channels, device=device, dtype=ref_in.dtype)
        din_ref = torch.autograd.grad(ref_out.features, ref_in, grad)[0]
        return 0.0, "PASS(SKIP-EMPTY)"
 
    # --- 参考侧正向 (含 autograd) ---
    ref_in = sparse_input.features.detach().clone().requires_grad_(True)
    ref_sin = SparseConvTensor(ref_in, sparse_input.indices, sparse_input.spatial_shape,
                               sparse_input.batch_size)
    ref_out = SparseMaxPool3d_spconv(kernel_size=kernel_size, stride=stride,
                                     padding=padding)(ref_sin)
    # --- ad_driving 侧正向 (含 autograd) ---
    mx_in = sparse_input.features.detach().clone().requires_grad_(True)
    mx_sin = SparseConvTensor(mx_in, sparse_input.indices, sparse_input.spatial_shape,
                             sparse_input.batch_size)
    mx_out = SparseMaxPool3d(kernel_size=kernel_size, stride=stride,
                             padding=padding).to(device)(mx_sin)
 
    # 前置: 两侧输出索引集合须一致，否则无可比性。
    r_idx = {tuple(int(v) for v in r) for r in ref_out.indices.cpu().numpy()}
    m_idx = {tuple(int(v) for v in r) for r in mx_out.indices.cpu().numpy()}
    if r_idx != m_idx:
        return float('inf'), f"FAIL(idx-diff ref-only={len(r_idx-m_idx)} mx-only={len(m_idx-r_idx)})"
 
    # 为每个逻辑输出位置生成同一份梯度 (按坐标 tuple 去重)，再分别按各自输出行序 gather。
    grad_map = {}
    for r in ref_out.indices.cpu().numpy():
        key = tuple(int(v) for v in r)
        if key not in grad_map:
            grad_map[key] = torch.randn(channels, device=device, dtype=ref_out.features.dtype)
    grad_ref = torch.stack([grad_map[tuple(int(v) for v in r)]
                           for r in ref_out.indices.cpu().numpy()], dim=0)
    grad_mx_rows = []
    for r in mx_out.indices.cpu().numpy():
        key = tuple(int(v) for v in r)
        if key not in grad_map:
            return float('inf'), f"FAIL(mx-coord {key} absent in ref)"
        grad_mx_rows.append(grad_map[key])
    grad_mx = torch.stack(grad_mx_rows, dim=0)
 
    din_ref = torch.autograd.grad(ref_out.features, ref_in, grad_ref)[0]
    din_mx = torch.autograd.grad(mx_out.features, mx_in, grad_mx)[0]
 
    max_err = float((din_ref - din_mx).abs().max().item())
    status = "PASS" if max_err < BWD_ATOL else "FAIL"
    return max_err, status
 
 
def _time_op(op, sparse_input, n_iters=10, n_warmup=3):
    """NPU 上对正向算子计时: warmup 后 n_iters 次取平均。"""
    for _ in range(n_warmup):
        op(sparse_input)
    torch_npu.npu.synchronize()
    start = time.time()
    for _ in range(n_iters):
        op(sparse_input)
    torch_npu.npu.synchronize()
    return (time.time() - start) / n_iters
 
 
def _time_fn(fn, n_iters=10, n_warmup=3):
    """NPU 上对无参可调用对象计时: warmup 后 n_iters 次取平均。"""
    for _ in range(n_warmup):
        fn()
    torch_npu.npu.synchronize()
    start = time.time()
    for _ in range(n_iters):
        fn()
    torch_npu.npu.synchronize()
    return (time.time() - start) / n_iters
 
 
def _time_backward(build_fn, n_iters=10, n_warmup=3):
    """NPU 上对反向计时: 每轮重建计算图 (正向, 不计时) 后仅计时反向。
 
    build_fn() -> (out_features, in_feat_leaf)。
    """
    for _ in range(n_warmup):
        out, inp = build_fn()
        torch.autograd.backward(out, torch.randn_like(out))
    torch_npu.npu.synchronize()
    total = 0.0
    for _ in range(n_iters):
        out, inp = build_fn()
        g = torch.randn_like(out)
        torch_npu.npu.synchronize()  # 正向建图完成
        t0 = time.time()
        torch.autograd.backward(out, g)
        torch_npu.npu.synchronize()
        total += time.time() - t0
    return total / n_iters
 
 
def run_forward_perf(
    batch_size=1, spatial_shape=(16, 16, 16), channels=16, sparsity=0.5,
    kernel_size=2, stride=1, padding=1, device=None, n_iters=10, n_warmup=3,
):
    """正向性能: ad_driving.SparseMaxPool3d (C++ 内核) vs SparseMaxPool3d_spconv (Python 参考实现)。"""
    if device is None:
        device = torch.device('npu:0')
    sparse_input = _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device)
    spconv_op = SparseMaxPool3d_spconv(kernel_size=kernel_size, stride=stride, padding=padding)
    mx_op = SparseMaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding).to(device)
 
    # 正确性校验 (单次)
    spconv_output = spconv_op(sparse_input)
    actual_output = mx_op(sparse_input)
    max_diff, index_diff = compare_sparse_tensors(spconv_output, actual_output, atol=ATOL)
    status = "PASS" if (index_diff == 0 and max_diff < ATOL) else "FAIL"
 
    npu_time = _time_op(mx_op, sparse_input, n_iters, n_warmup)
    ref_time = _time_op(spconv_op, sparse_input, n_iters, n_warmup)
    speedup = ref_time / npu_time if npu_time > 0 else float('inf')
    return {
        "npu_ms": npu_time * 1000, "ref_ms": ref_time * 1000, "speedup": speedup,
        "max_diff": max_diff, "index_diff": index_diff, "status": status,
        "n_active": sparse_input.features.shape[0],
        "n_out": actual_output.features.shape[0],
        "cfg": (batch_size, spatial_shape[0], spatial_shape[1], spatial_shape[2],
                channels, sparsity, kernel_size, stride, padding),
    }
 
 
def run_backward_perf(
    batch_size=1, spatial_shape=(16, 16, 16), channels=16, sparsity=0.5,
    kernel_size=2, stride=1, padding=1, device=None, n_iters=10, n_warmup=3,
):
    """反向性能: ad_driving.SparseMaxPool3d 反向 vs SparseMaxPool3d_spconv 反向 (均计时反向)。"""
    if device is None:
        device = torch.device('npu:0')
    sparse_input = _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device)
    spconv_op = SparseMaxPool3d_spconv(kernel_size=kernel_size, stride=stride, padding=padding)
    mx_op = SparseMaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding).to(device)
 
    # 正确性校验 (单次, 反向)
    max_err, status = run_backward_correctness(
        batch_size, spatial_shape, channels, sparsity, kernel_size, stride, padding, device)
 
    def build_ref():
        inp = sparse_input.features.detach().clone().requires_grad_(True)
        sin = SparseConvTensor(inp, sparse_input.indices, sparse_input.spatial_shape,
                              sparse_input.batch_size)
        out = spconv_op(sin)
        return out.features, inp
 
    def build_mx():
        inp = sparse_input.features.detach().clone().requires_grad_(True)
        sin = SparseConvTensor(inp, sparse_input.indices, sparse_input.spatial_shape,
                              sparse_input.batch_size)
        out = mx_op(sin)
        return out.features, inp
 
    npu_time = _time_backward(build_mx, n_iters, n_warmup)
    ref_time = _time_backward(build_ref, n_iters, n_warmup)
    speedup = ref_time / npu_time if npu_time > 0 else float('inf')
    return {
        "npu_ms": npu_time * 1000, "ref_ms": ref_time * 1000, "speedup": speedup,
        "max_err": max_err, "status": status,
        "n_active": sparse_input.features.shape[0],
        "cfg": (batch_size, spatial_shape[0], spatial_shape[1], spatial_shape[2],
                channels, sparsity, kernel_size, stride, padding),
    }
 
 
def _backward_precompute(features, off, sidx, k_total):
    """正向预计算: 由 unique_indices_offset(CSR) 与 sorted_idx_to_former_indices
    构造反向所需的 (rows=输入行, out_row=输出行)，与算子正向预计算逻辑一致。"""
    off_l = off.to(torch.long)
    start = int(off_l[0].item())
    total = int(off_l[-1].item())
    if total > start:
        p_idx = torch.arange(start, total, device=features.device, dtype=torch.long)
        out_row = torch.searchsorted(off_l, p_idx, right=True) - 1
        rows = sidx[p_idx].to(torch.long) // k_total
    else:
        out_row = torch.empty(0, dtype=torch.long, device=features.device)
        rows = torch.empty(0, dtype=torch.long, device=features.device)
    return rows, out_row
 
 
def _backward_recompute(features, out_features, off, sidx, k_total, grad_out):
    """旧版反向: 每次重算 searchsorted + 解码 (未保存 out_row/rows)。"""
    off_l = off.to(torch.long)
    start = int(off_l[0].item())
    total = int(off_l[-1].item())
    if total <= start:
        return torch.zeros_like(features)
    p_idx = torch.arange(start, total, device=features.device, dtype=torch.long)
    out_row = torch.searchsorted(off_l, p_idx, right=True) - 1
    rows = sidx[p_idx].to(torch.long) // k_total
    mask = (features[rows] == out_features[out_row])
    contrib = grad_out[out_row] * mask.to(grad_out.dtype)
    return npu_scatter_add(contrib.float(), rows.int(), None, 0,
                           features.shape[0]).to(features.dtype)
 
 
def _backward_saved(features, out_features, rows, out_row, grad_out):
    """优化版反向: 直接用正向预计算并保存的 (rows, out_row)。"""
    if rows.numel() == 0:
        return torch.zeros_like(features)
    mask = (features[rows] == out_features[out_row])
    contrib = grad_out[out_row] * mask.to(grad_out.dtype)
    return npu_scatter_add(contrib.float(), rows.int(), None, 0,
                           features.shape[0]).to(features.dtype)
 
 
def run_backward_opt_perf(
    batch_size=1, spatial_shape=(16, 16, 16), channels=16, sparsity=0.5,
    kernel_size=2, stride=1, padding=1, device=None, n_iters=10, n_warmup=3,
):
    """反向优化对比: 保存 out_row/rows (优化) vs 每次重算 searchsorted (旧版)。
 
    复现算子正向流水得到 (features, out_features, unique_indices_offset,
    sorted_idx_to_former_indices)，在相同数据上分别计时两种反向，并计量正向预计算开销，
    以评估保存 out_row 对反向及正向+反向总耗时的影响。
    """
    if device is None:
        device = torch.device('npu:0')
    sparse_input = _make_sparse_input(batch_size, spatial_shape, channels, sparsity, device)
    features = sparse_input.features
    indices = sparse_input.indices
    kz = kh = kw = kernel_size
    outidx_pair, ouidx_offset = npu_sparse_conv3d(
        indices, [kz, kh, kw], _as_triple(stride), _as_triple(padding),
        channels, list(spatial_shape), batch_size)
    _, _, off, sidx, _ = unique_voxel(ouidx_offset)
    ilast = torch.tensor(ouidx_offset.shape, dtype=torch.int32, device=device)
    off = torch.cat((off, ilast), dim=0).int()
    out_features = npu_sparse_max(features, off, sidx.int(), [kz, kh, kw])
    k_total = kz * kh * kw
    grad_out = torch.randn_like(out_features)
 
    rows, out_row = _backward_precompute(features, off, sidx, k_total)
    n_pairs = rows.shape[0]
 
    # 正确性: 旧版(重算) vs 优化版(保存)
    g_recompute = _backward_recompute(features, out_features, off, sidx, k_total, grad_out)
    g_saved = _backward_saved(features, out_features, rows, out_row, grad_out)
    max_err = float((g_recompute - g_saved).abs().max().item())
    status = "PASS" if max_err < BWD_ATOL else "FAIL"
 
    # 计时
    fwd_pre_ms = _time_fn(lambda: _backward_precompute(features, off, sidx, k_total), n_iters, n_warmup) * 1000
    bwd_recompute_ms = _time_fn(
        lambda: _backward_recompute(features, out_features, off, sidx, k_total, grad_out),
        n_iters, n_warmup) * 1000
    bwd_saved_ms = _time_fn(
        lambda: _backward_saved(features, out_features, rows, out_row, grad_out),
        n_iters, n_warmup) * 1000
    speedup = bwd_recompute_ms / bwd_saved_ms if bwd_saved_ms > 0 else float('inf')
    total_old = fwd_pre_ms * 0 + bwd_recompute_ms   # 旧版: 正向不预计算 + 重算反向
    total_new = fwd_pre_ms + bwd_saved_ms            # 新版: 正向预计算 + 保存反向
    return {
        "fwd_pre_ms": fwd_pre_ms, "bwd_recompute_ms": bwd_recompute_ms,
        "bwd_saved_ms": bwd_saved_ms, "speedup": speedup,
        "total_old": total_old, "total_new": total_new,
        "max_err": max_err, "status": status,
        "n_active": features.shape[0], "n_pairs": n_pairs,
        "cfg": (batch_size, spatial_shape[0], spatial_shape[1], spatial_shape[2],
                channels, sparsity, kernel_size, stride, padding),
    }
 
 
# 正确性配置: (B, D, H, W, C, sparsity, kernel_size, stride, padding)
# C 均为 8 的倍数 (npu_sparse_conv3d 要求 out_channel % 8 == 0)，
# 不含空输入 (sparsity=1.0, 算子不支持) 与 k>3 (算子内核限制)。
TEST_CONFIGS = [
    (1, 3, 3, 3, 8, 0.5, 2, 1, 1),      # 基础用例
    (1, 3, 3, 3, 8, 0.5, 2, 1, 0),      # 无 padding
    (1, 4, 4, 4, 16, 0.6, 2, 2, 1),     # stride == kernel
    (2, 4, 5, 6, 16, 0.4, 3, 2, 1),     # 多 batch + 非立方空间
    (1, 5, 5, 5, 32, 0.5, 3, 1, 1),     # overlap: k > stride
    (1, 5, 6, 7, 32, 0.7, 2, 1, 1),     # 非立方空间
    (1, 6, 6, 6, 64, 0.5, 2, 2, 0),     # 无 padding + stride == kernel
    (1, 7, 7, 7, 64, 0.8, 3, 2, 1),     # 较大尺寸
    (1, 4, 4, 4, 128, 0.0, 2, 1, 1),    # 全 dense (窗口可全负 -> 反向 out=0 不回传)
    (2, 3, 4, 5, 128, 0.3, 2, 1, 1),    # 多 batch + 非立方
]
 
# 性能配置: (B, D, H, W, C, sparsity, kernel_size, stride, padding)
PERF_CONFIGS = [
    (1, 8, 8, 8, 16, 0.5, 2, 1, 1),       # 小规模
    (1, 16, 16, 16, 16, 0.5, 2, 1, 1),    # 中规模
    (1, 24, 24, 24, 16, 0.5, 2, 1, 1),    # 中大规模
    (1, 16, 16, 16, 32, 0.5, 2, 1, 1),    # 通道扩展
    (1, 16, 16, 16, 64, 0.5, 2, 1, 1),
    (1, 16, 16, 16, 16, 0.1, 2, 1, 1),    # 近 dense
    (1, 16, 16, 16, 16, 0.7, 2, 1, 1),    # 高稀疏
    (1, 16, 16, 16, 16, 0.5, 3, 2, 1),    # 大核 + 重叠
    (2, 16, 24, 32, 32, 0.5, 2, 1, 1),    # 多 batch + 大场景
]
 
 
def _print_perf_summary(rows, mode):
    """打印性能对比汇总表 (mode: 'fwd' 或 'bwd')。"""
    title = "正向性能" if mode == "fwd" else "反向性能"
    print(f"=================== {title}对比汇总 ================")
    if mode == "fwd":
        header = (f"{'B':>2} {'DxHxW':>11} {'C':>4} {'sp':>4} {'k/s/p':>7} | "
                  f"{'NPU(ms)':>9} {'Ref(ms)':>9} {'Speedup':>8} | "
                  f"{'featMAE':>9} {'idxDiff':>7} {'St':>4}")
    else:
        header = (f"{'B':>2} {'DxHxW':>11} {'C':>4} {'sp':>4} {'k/s/p':>7} | "
                  f"{'NPU(ms)':>9} {'Ref(ms)':>9} {'Speedup':>8} | "
                  f"{'bwdMAE':>9} {'St':>4}")
    print(header)
    print("-" * len(header))
    for r in rows:
        b, d, h, w, c, sp, k, s, p = r["cfg"]
        ks = f"{k}/{s}/{p}"
        if mode == "fwd":
            print(f"{b:>2} {f'{d}x{h}x{w}':>11} {c:>4} {sp:>4.1f} {ks:>7} | "
                  f"{r['npu_ms']:>9.3f} {r['ref_ms']:>9.3f} {r['speedup']:>7.2f}x | "
                  f"{r['max_diff']:>9.2e} {r['index_diff']:>7} {r['status']:>4}")
        else:
            print(f"{b:>2} {f'{d}x{h}x{w}':>11} {c:>4} {sp:>4.1f} {ks:>7} | "
                  f"{r['npu_ms']:>9.3f} {r['ref_ms']:>9.3f} {r['speedup']:>7.2f}x | "
                  f"{r['max_err']:>9.2e} {r['status']:>4}")
    print("=============================================")
 
 
def _print_backward_opt_summary(rows):
    """打印反向优化对比汇总 (保存 out_row vs 重算 searchsorted)。"""
    print("=================== 反向优化对比汇总 ================")
    header = (f"{'B':>2} {'DxHxW':>11} {'C':>4} {'sp':>4} {'k/s/p':>7} | "
              f"{'fwdPre(ms)':>11} {'bwdOld(ms)':>11} {'bwdNew(ms)':>12} {'bwdSpeedup':>11} | "
              f"{'totOld':>8} {'totNew':>8} {'err':>9} {'St':>4}")
    print(header)
    print("-" * len(header))
    for r in rows:
        b, d, h, w, c, sp, k, s, p = r["cfg"]
        print(f"{b:>2} {f'{d}x{h}x{w}':>11} {c:>4} {sp:>4.1f} {f'{k}/{s}/{p}':>7} | "
              f"{r['fwd_pre_ms']:>11.3f} {r['bwd_recompute_ms']:>11.3f} "
              f"{r['bwd_saved_ms']:>12.3f} {r['speedup']:>10.2f}x | "
              f"{r['total_old']:>8.3f} {r['total_new']:>8.3f} {r['max_err']:>9.2e} {r['status']:>4}")
    print("=============================================")
 
 
if __name__ == "__main__":
    np.random.seed(100)
    torch.manual_seed(100)
    device = torch.device('npu:0')
 
    # ============ 1. 正向正确性验证 ============
    print("=================== 正向正确性验证 ================")
    all_pass = True
    for cfg in TEST_CONFIGS:
        b, d, h, w, c, sparsity, k, s, p = cfg
        max_diff, index_diff, status = run_forward_correctness(
            batch_size=b, spatial_shape=(d, h, w), channels=c, sparsity=sparsity,
            kernel_size=k, stride=s, padding=p, device=device)
        if status != "PASS":
            all_pass = False
        print(f"[{status}] B={b} D={d} H={h} W={w} C={c} sparsity={sparsity} "
              f"k={k} s={s} p={p} -> featMAE={max_diff:.6e} idxDiff={index_diff}")
    print(f"正向正确性汇总: {'ALL PASS' if all_pass else 'HAS FAIL'}")
    print("=============================================\n")
 
    # ============ 2. 反向正确性验证 ============
    print("=================== 反向正确性验证 ================")
    all_pass = True
    for cfg in TEST_CONFIGS:
        b, d, h, w, c, sparsity, k, s, p = cfg
        max_err, status = run_backward_correctness(
            batch_size=b, spatial_shape=(d, h, w), channels=c, sparsity=sparsity,
            kernel_size=k, stride=s, padding=p, device=device)
        if not status.startswith("PASS"):
            all_pass = False
        print(f"[{status}] B={b} D={d} H={h} W={w} C={c} sparsity={sparsity} "
              f"k={k} s={s} p={p} -> bwdMAE={max_err:.6e}")
    print(f"反向正确性汇总: {'ALL PASS' if all_pass else 'HAS FAIL'}")
    print("=============================================\n")
 
    # ============ 3. 正向性能对比验证 ============
    print("=================== 正向性能对比验证 ================")
    perf_rows = []
    for cfg in PERF_CONFIGS:
        b, d, h, w, c, sparsity, k, s, p = cfg
        r = run_forward_perf(
            batch_size=b, spatial_shape=(d, h, w), channels=c, sparsity=sparsity,
            kernel_size=k, stride=s, padding=p, device=device)
        perf_rows.append(r)
        print(f"[{r['status']}] B={b} {d}x{h}x{w} C={c} sp={sparsity} "
              f"k/s/p={k}/{s}/{p} | NPU={r['npu_ms']:.3f}ms Ref={r['ref_ms']:.3f}ms "
              f"Speedup={r['speedup']:.2f}x | n_active={r['n_active']} n_out={r['n_out']}")
    print()
    _print_perf_summary(perf_rows, "fwd")
    avg = sum(r["speedup"] for r in perf_rows) / len(perf_rows)
    print(f"正向加速比统计: 平均={avg:.2f}x | 最大={max(r['speedup'] for r in perf_rows):.2f}x | "
          f"最小={min(r['speedup'] for r in perf_rows):.2f}x")
    print("=============================================\n")
 
    # ============ 4. 反向性能对比验证 ============
    print("=================== 反向性能对比验证 ================")
    bwd_rows = []
    for cfg in PERF_CONFIGS:
        b, d, h, w, c, sparsity, k, s, p = cfg
        r = run_backward_perf(
            batch_size=b, spatial_shape=(d, h, w), channels=c, sparsity=sparsity,
            kernel_size=k, stride=s, padding=p, device=device)
        bwd_rows.append(r)
        print(f"[{r['status']}] B={b} {d}x{h}x{w} C={c} sp={sparsity} "
              f"k/s/p={k}/{s}/{p} | NPU={r['npu_ms']:.3f}ms Ref={r['ref_ms']:.3f}ms "
              f"Speedup={r['speedup']:.2f}x | n_active={r['n_active']}")
    print()
    _print_perf_summary(bwd_rows, "bwd")
    avg = sum(r["speedup"] for r in bwd_rows) / len(bwd_rows)
    print(f"反向加速比统计: 平均={avg:.2f}x | 最大={max(r['speedup'] for r in bwd_rows):.2f}x | "
          f"最小={min(r['speedup'] for r in bwd_rows):.2f}x")
    print("=============================================\n")
 
    # ============ 5. 反向优化对比验证 (保存 out_row) ============
    # 对比“反向重算 searchsorted (旧)”与“正向预计算并保存 out_row/rows (新)”；
    # 同时计量正向预计算开销，评估对正向+反向总耗时的影响。
    print("=================== 反向优化对比验证 (保存 out_row) ================")
    opt_rows = []
    for cfg in PERF_CONFIGS:
        b, d, h, w, c, sparsity, k, s, p = cfg
        r = run_backward_opt_perf(
            batch_size=b, spatial_shape=(d, h, w), channels=c, sparsity=sparsity,
            kernel_size=k, stride=s, padding=p, device=device)
        opt_rows.append(r)
        print(f"[{r['status']}] B={b} {d}x{h}x{w} C={c} sp={sparsity} k/s/p={k}/{s}/{p} | "
              f"fwdPre={r['fwd_pre_ms']:.3f}ms bwdOld={r['bwd_recompute_ms']:.3f}ms "
              f"bwdNew={r['bwd_saved_ms']:.3f}ms bwdSpeedup={r['speedup']:.2f}x | "
              f"totOld={r['total_old']:.3f} totNew={r['total_new']:.3f} | n_pairs={r['n_pairs']}")
    print()
    _print_backward_opt_summary(opt_rows)
    avg = sum(r["speedup"] for r in opt_rows) / len(opt_rows)
    tot_old_avg = sum(r["total_old"] for r in opt_rows) / len(opt_rows)
    tot_new_avg = sum(r["total_new"] for r in opt_rows) / len(opt_rows)
    print(f"反向优化统计: 反向加速比平均={avg:.2f}x | 总耗时(旧)={tot_old_avg:.3f}ms -> "
          f"总耗时(新)={tot_new_avg:.3f}ms (含正向预计算)")
    print("=============================================")