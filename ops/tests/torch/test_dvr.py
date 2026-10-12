"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
 
import math
from pathlib import Path
import numpy as np
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
 
import ad_driving
 
torch_npu.npu.set_device(0)
 
MAX_D = 1446
 
class DVRVectorized(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sigma, origin, points, tindex, phase_name="train"):
        device = sigma.device
        N, T, H, L, W = sigma.shape
        M = points.size(1)
        R = N * M
 
        flat_idx = torch.arange(R, device=device)
        b_idx = flat_idx // M
        t_idx = tindex.flatten().clamp(0, T-1).long()
        origin_flat = origin[b_idx, t_idx]
        points_flat = points.reshape(-1, 3)
 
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
 
        tMaxX = torch.where(dir_x != 0, (vx.float() + (stepX > 0).long().float() - xo) / dir_x, torch.full((R,), float('inf'), device=device))
        tMaxY = torch.where(dir_y != 0, (vy.float() + (stepY > 0).long().float() - yo) / dir_y, torch.full((R,), float('inf'), device=device))
        tMaxZ = torch.where(dir_z != 0, (vz.float() + (stepZ > 0).long().float() - zo) / dir_z, torch.full((R,), float('inf'), device=device))
 
        tDeltaX = torch.where(dir_x != 0, stepX.float() / dir_x, torch.full((R,), float('inf'), device=device))
        tDeltaY = torch.where(dir_y != 0, stepY.float() / dir_y, torch.full((R,), float('inf'), device=device))
        tDeltaZ = torch.where(dir_z != 0, stepZ.float() / dir_z, torch.full((R,), float('inf'), device=device))
 
        valid = (tindex.flatten() >= 0)
 
        cum_sd = torch.zeros(R, device=device)
        last_d = torch.zeros(R, device=device)
        pred_dist = torch.zeros(R, device=device)
 
        was_inside = torch.zeros(R, dtype=torch.bool, device=device)
        active = valid.clone()
 
        step_ray_idx = []
        step_vox = []
        step_delta = []
        step_d = []
        step_cum_sd = []
 
        max_d_val = torch.zeros(R, device=device)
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
 
            x_min = (tMaxX <= tMaxY) & (tMaxX <= tMaxZ)
            y_min = ~x_min & (tMaxY <= tMaxZ)
            z_min = ~x_min & ~y_min
 
            tMin = torch.where(x_min, tMaxX, torch.where(y_min, tMaxY, tMaxZ))
 
            delta = (tMin - last_d).clamp(min=0.0)
 
            sigma_vals = sigma[b_idx, t_idx, vz.clamp(0, H-1), vy.clamp(0, L-1), vx.clamp(0, W-1)]
            sd = sigma_vals * delta
 
            p_inside = torch.exp(-cum_sd) * (1.0 - torch.exp(-sd))
 
            cum_sd_new = cum_sd + sd
            cum_sd = torch.where(cur_inside, cum_sd_new, cum_sd)
            pred_dist = torch.where(cur_inside, pred_dist + p_inside * tMin, pred_dist)
            last_d = torch.where(active, tMin, last_d)
 
            max_d_val = torch.where(cur_inside, tMin, max_d_val)
            max_d_set = max_d_set | cur_inside
 
            vx = torch.where(active & x_min, vx + stepX, vx)
            tMaxX = torch.where(active & x_min, tMaxX + tDeltaX, tMaxX)
 
            vy = torch.where(active & y_min, vy + stepY, vy)
            tMaxY = torch.where(active & y_min, tMaxY + tDeltaY, tMaxY)
 
            vz = torch.where(active & z_min, vz + stepZ, vz)
            tMaxZ = torch.where(active & z_min, tMaxZ + tDeltaZ, tMaxZ)
 
            if cur_inside.any():
                act_idx = torch.where(cur_inside)[0]
                step_ray_idx.append(act_idx)
                step_vox.append(torch.stack([vx[act_idx], vy[act_idx], vz[act_idx]], dim=1).clone())
                step_delta.append(delta[act_idx].clone())
                step_d.append(tMin[act_idx].clone())
                step_cum_sd.append(cum_sd[act_idx].clone())
 
        p_out = torch.exp(-cum_sd)
 
        max_d_val = torch.where(max_d_set, max_d_val, gt_dist)
 
        if phase_name == "train":
            gt_dist_out = torch.min(gt_dist, max_d_val)
        else:
            gt_dist_out = gt_dist.clone()
 
        pred_dist = pred_dist + p_out * max_d_val
        pred_dist[~valid] = -1.0
        gt_dist_out = gt_dist_out.clone()
        gt_dist_out[~valid] = -1.0
 
        ctx.save_for_backward(sigma)
        ctx.step_ray_idx = step_ray_idx
        ctx.step_vox = step_vox
        ctx.step_delta = step_delta
        ctx.step_d = step_d
        ctx.step_cum_sd = step_cum_sd
        ctx.N, ctx.T, ctx.H, ctx.L, ctx.W = N, T, H, L, W
        ctx.b_idx = b_idx
        ctx.t_idx = t_idx
        ctx.p_out = p_out
        ctx.max_d_val = max_d_val
        ctx.valid = valid
        ctx.phase_name = phase_name
 
        return pred_dist.reshape(N, M), gt_dist_out.reshape(N, M)
 
class TestDVR(TestCase):
    def _generate_inputs(self, N, M, T, H, L, W, seed=42):
        """Generate deterministic random inputs for DVR testing."""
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
        tindex_np = np.random.randint(0, T, (N,M)).astype(np.int32)
        return sigma_np, origin_np, points_np, tindex_np
 
    def _compare(self, sigma_np, origin_np, points_np, tindex_np,
                 phase_name="train"):
        """Compare NPU output with dvr_torch_vector_fixed.py golden reference."""
        sigma_t = torch.from_numpy(sigma_np).float()
        origin_t = torch.from_numpy(origin_np).float()
        points_t = torch.from_numpy(points_np).float()
        tindex_t = torch.from_numpy(tindex_np).long()
        golden_pred, golden_gt = DVRVectorized.apply(
            sigma_t, origin_t, points_t, tindex_t, phase_name)
        golden_pred = golden_pred.numpy()
        golden_gt = golden_gt.numpy()
 
        # NPU output
        sigma_npu = torch.from_numpy(sigma_np).npu()
        origin_npu = torch.from_numpy(origin_np).npu()
        points_npu = torch.from_numpy(points_np).npu()
        tindex_npu = torch.from_numpy(tindex_np).npu()
        pred_dist, gt_dist = ad_driving.dvr(
            sigma_npu, origin_npu, points_npu, tindex_npu, phase_name)
        pred_np = pred_dist.cpu().numpy()
        gt_np = gt_dist.cpu().numpy()
 
        self.assertRtolEqual(golden_pred, pred_np)
        self.assertRtolEqual(golden_gt, gt_np)
 
    # ==================== 小规模 ====================
 	 
    def test_dvr_small_10x10x10(self):
        """小规模: 10x10x10, 16 rays, train."""
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=0)
        self._compare(s, o, p, t, "train")
 
    def test_dvr_small_test_mode(self):
        """小规模: 10x10x10, test mode."""
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=1)
        self._compare(s, o, p, t, "test")
 
    def test_dvr_small_zero_density(self):
        """小规模: 10x10x10, sigma=0."""
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=2)
        s[:] = 0.0
        self._compare(s, o, p, t, "train")
 
    def test_dvr_small_high_density(self):
        """小规模: 10x10x10, sigma=1.0."""
        N, M, T, H, L, W = 1, 16, 1, 10, 10, 10
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=3)
        s[:] = 1.0
        self._compare(s, o, p, t, "train")
 
    # ==================== 中规模 ====================
 
    def test_dvr_medium_30x30x30(self):
        """中规模: 30x30x30, 128 rays."""
        N, M, T, H, L, W = 1, 128, 1, 30, 30, 30
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=10)
        self._compare(s, o, p, t, "train")
 
    def test_dvr_medium_50x50x50(self):
        """中规模: 50x50x50, 512 rays."""
        N, M, T, H, L, W = 2, 256, 1, 50, 50, 50
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=11)
        self._compare(s, o, p, t, "train")
 
    def test_dvr_medium_invalid_points(self):
        """中规模: 含无效射线 tindex<0."""
        N, M, T, H, L, W = 2, 64, 1, 30, 30, 30
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=12)
        t[0, 32:] = -1
        self._compare(s, o, p, t, "train")
 
    # ==================== 大规模 ====================
 
    def test_dvr_large_50x50x50(self):
        """大规模: 50x50x50, 2000 rays."""
        N, M, T, H, L, W = 1, 2000, 1, 50, 50, 50
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=20)
        self._compare(s, o, p, t, "train")
 
    def test_dvr_large_100x100x100(self):
        """大规模: 100x100x100, 8000 rays."""
        N, M, T, H, L, W = 2, 4000, 1, 100, 100, 100
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=21)
        self._compare(s, o, p, t, "train")
 
    def test_dvr_large_many_rays(self):
        """大规模: 100x100x100, 20000 rays."""
        N, M, T, H, L, W = 4, 5000, 1, 100, 100, 100
        s, o, p, t = self._generate_inputs(N, M, T, H, L, W, seed=22)
        self._compare(s, o, p, t, "train")
 
 
if __name__ == "__main__":
    run_tests()