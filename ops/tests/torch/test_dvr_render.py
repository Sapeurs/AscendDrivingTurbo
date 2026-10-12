"""
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
"""
 
import math
import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
 
import ad_driving
 
torch_npu.npu.set_device(0)
 
MAX_D = 1446
 
def render(sigma, origin, points, tindex, loss_name='l2'):
    device = sigma.device
    N, T, H, L, W = sigma.shape
    M = points.size(1)
    R = N * M
 
    orig_dtype = sigma.dtype
    sigma_d = sigma.double()
    origin_d = origin.double()
    points_d = points.double()
 
    flat_idx = torch.arange(R, device=device)
    b_idx = flat_idx // M
    t_idx = tindex.flatten().clamp(0, T-1).long()
    origin_flat = origin_d[b_idx, t_idx]
    points_flat = points_d.reshape(-1, 3)
 
    rx = points_flat[:, 0] - origin_flat[:, 0]
    ry = points_flat[:, 1] - origin_flat[:, 1]
    rz = points_flat[:, 2] - origin_flat[:, 2]
    gt_dist = torch.sqrt(rx*rx + ry*ry + rz*rz)
 
    dir_x = rx / (gt_dist + 1e-12)
    dir_y = ry / (gt_dist + 1e-12)
    dir_z = rz / (gt_dist + 1e-12)
 
    xo = origin_flat[:, 0]
    yo = origin_flat[:, 1]
    zo = origin_flat[:, 2]
 
    vx = xo.long().clamp(0, W-1)
    vy = yo.long().clamp(0, L-1)
    vz = zo.long().clamp(0, H-1)
 
    stepX = torch.where(dir_x >= 0, torch.ones(R, dtype=torch.long, device=device), -torch.ones(R, dtype=torch.long, device=device))
    stepY = torch.where(dir_y >= 0, torch.ones(R, dtype=torch.long, device=device), -torch.ones(R, dtype=torch.long, device=device))
    stepZ = torch.where(dir_z >= 0, torch.ones(R, dtype=torch.long, device=device), -torch.ones(R, dtype=torch.long, device=device))
 
    tMaxX = torch.where(dir_x != 0, (vx.double() + (stepX > 0).long().double() - xo) / dir_x, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
    tMaxY = torch.where(dir_y != 0, (vy.double() + (stepY > 0).long().double() - yo) / dir_y, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
    tMaxZ = torch.where(dir_z != 0, (vz.double() + (stepZ > 0).long().double() - zo) / dir_z, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
 
    tDeltaX = torch.where(dir_x != 0, stepX.double() / dir_x, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
    tDeltaY = torch.where(dir_y != 0, stepY.double() / dir_y, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
    tDeltaZ = torch.where(dir_z != 0, stepZ.double() / dir_z, torch.full((R,), float('inf'), dtype=torch.float64, device=device))
 
    valid = (tindex.flatten() >= 0)
 
    cum_sd = torch.zeros(R, dtype=torch.float64, device=device)
    last_d = torch.zeros(R, dtype=torch.float64, device=device)
    pred_dist = torch.zeros(R, dtype=torch.float64, device=device)
 
    was_inside = torch.zeros(R, dtype=torch.bool, device=device)
    active = valid.clone()
 
    step_ray_idx = []
    step_vox = []
    step_delta = []
    step_d = []
    step_cum_sd = []
 
    max_d_val = torch.zeros(R, dtype=torch.float64, device=device)
    max_d_set = torch.zeros(R, dtype=torch.bool, device=device)
 
    for _ in range(MAX_D):
        if not active.any():
            break
 
        inside = (vx >= 0) & (vx < W) & (vy >= 0) & (vy < L) & (vz >= 0) & (vz < H)
 
        exit_mask = active & ~inside & was_inside
        if exit_mask.any():
            active[exit_mask] = False
 
        past_dist_mask = active & ~was_inside & (last_d > gt_dist)
        if past_dist_mask.any():
            active[past_dist_mask] = False
 
        if not active.any():
            break
 
        cur_inside = active & inside
 
        if cur_inside.any():
            was_inside[cur_inside] = True
 
        x_min = (tMaxX < tMaxY) & (tMaxX < tMaxZ)
        y_min = ~(tMaxX < tMaxY) & (tMaxY < tMaxZ)
        z_min = ~x_min & ~y_min
 
        tMin = torch.where(x_min, tMaxX, torch.where(y_min, tMaxY, tMaxZ))
 
        delta = (tMin - last_d).clamp(min=0.0)
 
        sigma_vals = sigma_d[b_idx, t_idx, vz.clamp(0, H-1), vy.clamp(0, L-1), vx.clamp(0, W-1)]
        sd = sigma_vals * delta
 
        p_inside = torch.exp(-cum_sd) * (1.0 - torch.exp(-sd))
 
        cum_sd_new = cum_sd + sd
        cum_sd = torch.where(cur_inside, cum_sd_new, cum_sd)
        pred_dist = torch.where(cur_inside, pred_dist + p_inside * tMin, pred_dist)
        last_d = torch.where(active, tMin, last_d)
 
        max_d_val = torch.where(cur_inside, tMin, max_d_val)
        max_d_set = max_d_set | cur_inside
 
        if cur_inside.any():
            act_idx = torch.where(cur_inside)[0]
            step_ray_idx.append(act_idx)
            step_vox.append(torch.stack([vx[act_idx], vy[act_idx], vz[act_idx]], dim=1).clone())
            step_delta.append(delta[act_idx].clone())
            step_d.append(tMin[act_idx].clone())
            step_cum_sd.append(cum_sd[act_idx].clone())
 
        vx = torch.where(active & x_min, vx + stepX, vx)
        tMaxX = torch.where(active & x_min, tMaxX + tDeltaX, tMaxX)
 
        vy = torch.where(active & y_min, vy + stepY, vy)
        tMaxY = torch.where(active & y_min, tMaxY + tDeltaY, tMaxY)
 
        vz = torch.where(active & z_min, vz + stepZ, vz)
        tMaxZ = torch.where(active & z_min, tMaxZ + tDeltaZ, tMaxZ)
 
    p_out = torch.exp(-cum_sd)
    max_d_val = torch.where(max_d_set, max_d_val, gt_dist)
    gt_dist_out = torch.min(gt_dist, max_d_val)
 
    pred_dist = pred_dist + p_out * max_d_val
    pred_dist[~valid] = -1.0
    gt_dist_out[~valid] = -1.0
 
    pred_dist_d = pred_dist.reshape(N, M)
    gt_dist_d = gt_dist_out.reshape(N, M)
 
    pred_dist_out = pred_dist_d.to(orig_dtype)
    gt_dist_out = gt_dist_d.to(orig_dtype)
 
    # backward: compute grad_sigma
    grad_sigma = torch.zeros_like(sigma)
    num_steps = len(step_ray_idx)
 
    if num_steps > 0:
        for ray_idx in range(R):
            if not valid[ray_idx]:
                continue
 
            ray_voxels = []
            ray_deltas = []
            ray_cum_sd = []
            ray_ds = []
 
            for step_i in range(num_steps):
                step_indices = step_ray_idx[step_i]
                mask = (step_indices == ray_idx)
                if not mask.any():
                    continue
                pos_in_step = mask.nonzero(as_tuple=True)[0][0]
                ray_voxels.append(step_vox[step_i][pos_in_step].cpu().tolist())
 
                ray_deltas.append(step_delta[step_i][pos_in_step].item())
                ray_cum_sd.append(step_cum_sd[step_i][pos_in_step].item())
                ray_ds.append(step_d[step_i][pos_in_step].item())
 
            count = len(ray_voxels)
            if count == 0:
                continue
 
            exp_d = pred_dist_d[b_idx[ray_idx].item(), ray_idx % M].item()
            gt_d = gt_dist_d[b_idx[ray_idx].item(), ray_idx % M].item()
            p_out_ray = p_out[ray_idx].item()
            max_d_ray = max_d_val[ray_idx].item()
 
            if loss_name == "l1" or loss_name == "bce":
                dl_dd = 1.0 if exp_d >= gt_d else -1.0
            elif loss_name == "l2":
                dl_dd = exp_d - gt_d
            elif loss_name == "absrel":
                dl_dd = (1.0 / gt_d) if exp_d >= gt_d else -(1.0 / gt_d)
            else:
                dl_dd = exp_d - gt_d
 
            dd_dsigma = [0.0] * count
 
            for i in range(count - 1, -1, -1):
                if i == count - 1:
                    dd_dsigma[i] = p_out_ray * max_d_ray
                else:
                    exp_neg = math.exp(-ray_cum_sd[i])
                    dd_dsigma[i] = dd_dsigma[i+1] - exp_neg * (ray_ds[i+1] - ray_ds[i])
 
            for i in range(count - 1, -1, -1):
                dd_dsigma[i] *= ray_deltas[i]
 
            for i in range(count - 1, -1, -1):
                dd_dsigma[i] -= ray_deltas[i] * p_out_ray * max_d_ray
 
            b = b_idx[ray_idx].item()
            t = t_idx[ray_idx].item()
 
            for i, (vx_i, vy_i, vz_i) in enumerate(ray_voxels):
                vx_c = max(0, min(int(vx_i), W-1))
                vy_c = max(0, min(int(vy_i), L-1))
                vz_c = max(0, min(int(vz_i), H-1))
                grad_sigma[b, t, vz_c, vy_c, vx_c] += dl_dd * dd_dsigma[i]
 
    return pred_dist_out, gt_dist_out, grad_sigma
 
class TestDVRRender(TestCase):
    def _generate_inputs(self, N, M, T, H, L, W, seed=42):
        np.random.seed(seed)
        sigma_np = np.random.rand(N, T, H, L, W).astype(np.float32) * 0.01
        origin_np = np.random.rand(N, T, 3).astype(np.float32)
        origin_np[:, :, 0] *= (W - 1)
        origin_np[:, :, 1] *= (L - 1)
        origin_np[:, :, 2] *= (H - 1)
        points_np = np.random.rand(N, M, 3).astype(np.float32)
        points_np[:, :, 0] *= (W - 1)
        points_np[:, :, 1] *= (L - 1)
        points_np[:, :, 2] *= (H - 1)
        tindex_np = np.random.randint(0, T, (N, M)).astype(np.int32)
        return sigma_np, origin_np, points_np, tindex_np
 
    def _compare(self, sigma_np, origin_np, points_np, tindex_np,
                 loss_name, grad_rtol=5e-3, grad_atol=5e-3):
        # PyTorch golden reference (float64 on CPU for maximum precision)
        sigma_t = torch.from_numpy(sigma_np).float()
        origin_t = torch.from_numpy(origin_np).float()
        points_t = torch.from_numpy(points_np).float()
        tindex_t = torch.from_numpy(tindex_np).long()
        golden_pred, golden_gt, golden_grad = render(
            sigma_t, origin_t, points_t, tindex_t, loss_name)
        golden_pred = golden_pred.detach().numpy()
        golden_gt = golden_gt.detach().numpy()
        golden_grad = golden_grad.detach().numpy()
 
        # NPU output: forward returns (pred_dist, gt_dist), grad via autograd backward
        sigma_npu = torch.from_numpy(sigma_np).npu()
        origin_npu = torch.from_numpy(origin_np).npu()
        points_npu = torch.from_numpy(points_np).npu()
        tindex_npu = torch.from_numpy(tindex_np).npu()
        sigma_npu.requires_grad_(True)
        pred_dist, gt_dist = ad_driving.dvr_render(
            sigma_npu, origin_npu, points_npu, tindex_npu, loss_name)
        # Trigger backward to compute grad_sigma (kernel computes dl_dd internally)
        pred_dist.backward(torch.ones_like(pred_dist))
        grad_sigma = sigma_npu.grad
        pred_np = pred_dist.detach().cpu().numpy()
        gt_np = gt_dist.detach().cpu().numpy()
        grad_np = grad_sigma.cpu().numpy()
 
        self.assertRtolEqual(golden_pred, pred_np)
        self.assertRtolEqual(golden_gt, gt_np)
        self.assertTrue(torch.allclose(torch.tensor(grad_np), torch.tensor(golden_grad), rtol=grad_rtol, atol=grad_atol))
 
    # ==================== l2 loss ====================
 
    def test_dvr_render_small_l2(self):
        N, M, T, H, L, W = 4, 1, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=0)
        self._compare(s, o, p, t, "l2")
 
    def test_dvr_render_medium_l2(self):
        N, M, T, H, L, W = 1, 128, 1, 30, 30, 30
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=10)
        self._compare(s, o, p, t, "l2")
 
    def test_dvr_render_large_l2_1(self):
        N, M, T, H, L, W = 1, 2000, 1, 50, 50, 50
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=20)
        self._compare(s, o, p, t, "l2")
 
    def test_dvr_render_large_l2_2(self):
        N, M, T, H, L, W = 4, 2000, 1, 50, 50, 50
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=20)
        self._compare(s, o, p, t, "l2", grad_rtol=2e-2, grad_atol=2e-2)
 
    # ==================== l1 loss ====================
 
    def test_dvr_render_small_l1(self):
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=1)
        self._compare(s, o, p, t, "l1")
 
    def test_dvr_render_medium_l1(self):
        N, M, T, H, L, W = 1, 128, 1, 30, 30, 30
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=11)
        self._compare(s, o, p, t, "l1")
 
    # ==================== bce loss ====================
 
    def test_dvr_render_small_bce(self):
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=2)
        self._compare(s, o, p, t, "bce")
 
    # ==================== absrel loss ====================
 
    def test_dvr_render_small_absrel(self):
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=3)
        self._compare(s, o, p, t, "absrel")
 
    def test_dvr_render_medium_absrel(self):
        N, M, T, H, L, W = 1, 128, 1, 30, 30, 30
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=12)
        self._compare(s, o, p, t, "absrel")
 
if __name__ == "__main__":
    run_tests()