"""Bbox2Delta 融合算子精度测试。

golden: 纯 torch 复刻 mmdet `delta_xywh_bbox_coder.bbox2delta`（同公式）。
custom: ad_driving 融合算子（AscendC kernel）。

运行（在已安装 ad_driving 的 NPU 环境）：
    cd tests/torch && python test_bbox2delta.py
"""
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import bbox2delta as npu_bbox2delta


def golden_bbox2delta(proposals, gt, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.)):
    """mmdet delta_xywh_bbox_coder.bbox2bbox 的纯 torch 复刻。"""
    assert proposals.size() == gt.size()
    proposals = proposals.float()
    gt = gt.float()
    px = (proposals[..., 0] + proposals[..., 2]) * 0.5
    py = (proposals[..., 1] + proposals[..., 3]) * 0.5
    pw = proposals[..., 2] - proposals[..., 0]
    ph = proposals[..., 3] - proposals[..., 1]

    gx = (gt[..., 0] + gt[..., 2]) * 0.5
    gy = (gt[..., 1] + gt[..., 3]) * 0.5
    gw = gt[..., 2] - gt[..., 0]
    gh = gt[..., 3] - gt[..., 1]

    dx = (gx - px) / pw
    dy = (gy - py) / ph
    dw = torch.log(gw / pw)
    dh = torch.log(gh / ph)
    deltas = torch.stack([dx, dy, dw, dh], dim=-1)

    means = deltas.new_tensor(means).unsqueeze(0)
    stds = deltas.new_tensor(stds).unsqueeze(0)
    deltas = deltas.sub_(means).div_(stds)
    return deltas


def make_boxes(n, device):
    """Generate random valid boxes [N, 4] in (x1, y1, x2, y2) format."""
    xy = torch.rand(n, 2, dtype=torch.float32) * 1000.0
    wh = torch.rand(n, 2, dtype=torch.float32) * 200.0 + 1.0
    return torch.cat([xy, xy + wh], dim=1).to(device)


def make_realistic_boxes(n, device, coord_range=(-20, 800), size_range=(5, 120)):
    """Generate boxes matching real model data: image coordinates with possible negatives."""
    lo, hi = coord_range
    slo, shi = size_range
    xy = torch.rand(n, 2, dtype=torch.float32) * (hi - lo) + lo
    wh = torch.rand(n, 2, dtype=torch.float32) * (shi - slo) + slo
    return torch.cat([xy, xy + wh], dim=1).to(device)


class TestBbox2Delta(TestCase):
    def _check(self, proposals, gt, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.),
               rtol=1e-3, atol=1e-3):
        proposals = proposals.npu()
        gt = gt.npu()

        ref = golden_bbox2delta(proposals, gt, means=means, stds=stds)
        out = npu_bbox2delta(proposals, gt, means=means, stds=stds)

        self.assertEqual(out.shape, ref.shape)
        ref_f = ref.float().cpu()
        out_f = out.float().cpu()
        max_abs = (ref_f - out_f).abs().max().item()
        print("\n--- debug: shape={} ---".format(tuple(ref.shape)))
        print("golden[:5] :", ref_f.flatten()[:5].tolist())
        print("npu[:5]    :", out_f.flatten()[:5].tolist())
        print("golden row0:", ref_f[0].tolist())
        print("npu row0   :", out_f[0].tolist())
        diff = (ref_f - out_f).abs()
        if not torch.allclose(out_f, ref_f, rtol=rtol, atol=atol):
            idx = torch.argmax(diff.flatten()).item()
            r, cidx = idx // ref_f.shape[1], idx % ref_f.shape[1]
            print("max_diff idx=({},{}) golden={:.6f} npu={:.6f} diff={:.3e}".format(
                r, cidx, ref_f[r, cidx].item(), out_f[r, cidx].item(),
                diff[r, cidx].item()))
        ok = torch.allclose(out_f, ref_f, rtol=rtol, atol=atol)
        self.assertTrue(ok, f"bbox2delta mismatch, max_abs_diff={max_abs:.3e}")

    def test_basic(self):
        n = 1000
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    def test_small_n(self):
        n = 32
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    def test_off_tile(self):
        n = 1100
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    def test_large_n(self):
        n = 2048
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    def test_means_stds(self):
        n = 800
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt,
                    means=(0., 0., 0., 0.), stds=(0.1, 0.1, 0.2, 0.2))

    def test_non_zero_means(self):
        n = 500
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt,
                    means=(1.0, 2.0, 3.0, 4.0), stds=(0.5, 0.5, 1.0, 1.0))

    def test_tiny_n(self):
        n = 8
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    def test_single_row(self):
        n = 1
        proposals = make_boxes(n, torch.device("cpu"))
        gt = make_boxes(n, torch.device("cpu"))
        self._check(proposals, gt)

    # ---- 匹配真实模型数据的测试用例 ----

    def test_real_n21(self):
        """匹配真实调用1: N=21, 坐标范围[-16, 790], means=(0,0,0,0), stds=(1,1,1,1)"""
        n = 21
        proposals = make_realistic_boxes(n, torch.device("cpu"),
                                          coord_range=(-20, 800), size_range=(5, 120))
        gt = make_realistic_boxes(n, torch.device("cpu"),
                                   coord_range=(0, 800), size_range=(5, 120))
        self._check(proposals, gt)

    def test_real_n13(self):
        """匹配真实调用2: N=13, 坐标范围[0, 720], means=(0,0,0,0), stds=(1,1,1,1)"""
        n = 13
        proposals = make_realistic_boxes(n, torch.device("cpu"),
                                          coord_range=(0, 700), size_range=(10, 200))
        gt = make_realistic_boxes(n, torch.device("cpu"),
                                   coord_range=(0, 720), size_range=(10, 200))
        self._check(proposals, gt)

    def test_negative_coords(self):
        """测试负坐标场景（真实数据中 proposals min=-16）"""
        n = 100
        proposals = make_realistic_boxes(n, torch.device("cpu"),
                                          coord_range=(-50, 800), size_range=(5, 150))
        gt = make_realistic_boxes(n, torch.device("cpu"),
                                   coord_range=(0, 800), size_range=(5, 150))
        self._check(proposals, gt)

    def test_real_with_stds_02(self):
        """匹配 BBoxHead 配置: stds=(0.1, 0.1, 0.2, 0.2), N=21"""
        n = 21
        proposals = make_realistic_boxes(n, torch.device("cpu"),
                                          coord_range=(-20, 800), size_range=(5, 120))
        gt = make_realistic_boxes(n, torch.device("cpu"),
                                   coord_range=(0, 800), size_range=(5, 120))
        self._check(proposals, gt,
                    means=(0., 0., 0., 0.), stds=(0.1, 0.1, 0.2, 0.2))


if __name__ == "__main__":
    run_tests()

