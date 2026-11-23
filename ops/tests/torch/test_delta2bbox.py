"""Delta2BBox 融合算子精度测试。

golden: 纯 torch 复刻 mmdet `delta_xywh_bbox_coder.delta2bbox`（同公式/同 clip 语义）。
custom: ad_driving 融合算子（AscendC kernel）。

运行（在已安装 ad_driving 的 NPU 环境）：
    cd tests/torch && python test_delta2bbox.py
"""
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

from ad_driving import delta2bbox as npu_delta2bbox


def golden_delta2bbox(rois, deltas, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.),
                      max_shape=None, wh_ratio_clip=16 / 1000, clip_border=True,
                      add_ctr_clamp=False, ctr_clamp=32):
    """mmdet delta_xywh_bbox_coder.delta2bbox 的纯 torch 复刻。"""
    num_bboxes, num_classes = deltas.size(0), deltas.size(1) // 4
    if num_bboxes == 0:
        return deltas
    deltas = deltas.reshape(-1, 4)
    means_t = deltas.new_tensor(means).view(1, -1)
    stds_t = deltas.new_tensor(stds).view(1, -1)
    denorm_deltas = deltas * stds_t + means_t

    dxy = denorm_deltas[:, :2]
    dwh = denorm_deltas[:, 2:]

    rois_ = rois.repeat(1, num_classes).reshape(-1, 4)
    pxy = (rois_[:, :2] + rois_[:, 2:]) * 0.5
    pwh = rois_[:, 2:] - rois_[:, :2]

    dxy_wh = pwh * dxy

    max_ratio = np.abs(np.log(wh_ratio_clip))
    if add_ctr_clamp:
        dxy_wh = torch.clamp(dxy_wh, max=ctr_clamp, min=-ctr_clamp)
        dwh = torch.clamp(dwh, max=max_ratio)
    else:
        dwh = dwh.clamp(min=-max_ratio, max=max_ratio)

    gxy = pxy + dxy_wh
    gwh = pwh * dwh.exp()
    x1y1 = gxy - (gwh * 0.5)
    x2y2 = gxy + (gwh * 0.5)
    bboxes = torch.cat([x1y1, x2y2], dim=-1)
    if clip_border and max_shape is not None:
        bboxes[..., 0::2].clamp_(min=0, max=max_shape[1])
        bboxes[..., 1::2].clamp_(min=0, max=max_shape[0])
    return bboxes.reshape(num_bboxes, -1)


def golden_backward(rois, deltas, grad_output, means=(0., 0., 0., 0.),
                    stds=(1., 1., 1., 1.), max_shape=None, wh_ratio_clip=16 / 1000,
                    clip_border=True, add_ctr_clamp=False, ctr_clamp=32):
    """torch.autograd 对纯 torch 复刻版求 ∂L/∂deltas、∂L/∂rois（金标准）。"""
    rois = rois.detach().clone().requires_grad_(True)
    deltas = deltas.detach().clone().requires_grad_(True)
    out = golden_delta2bbox(rois, deltas, means=means, stds=stds, max_shape=max_shape,
                            wh_ratio_clip=wh_ratio_clip, clip_border=clip_border,
                            add_ctr_clamp=add_ctr_clamp, ctr_clamp=ctr_clamp)
    grad_deltas, grad_rois = torch.autograd.grad(out, (deltas, rois), grad_outputs=grad_output)
    return grad_deltas, grad_rois


def make_rois(n, device):
    xy = torch.rand(n, 2, dtype=torch.float32) * 1000.0
    wh = torch.rand(n, 2, dtype=torch.float32) * 200.0 + 1.0
    return torch.cat([xy, xy + wh], dim=1).to(device)


class TestDelta2BBox(TestCase):
    def _check(self, rois, deltas, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.),
               max_shape=None, wh_ratio_clip=16 / 1000, clip_border=True,
               add_ctr_clamp=False, ctr_clamp=32, rtol=1e-3, atol=1e-3):
        rois = rois.npu()
        deltas = deltas.npu()

        ref = golden_delta2bbox(
            rois, deltas, means=means, stds=stds, max_shape=max_shape,
            wh_ratio_clip=wh_ratio_clip, clip_border=clip_border,
            add_ctr_clamp=add_ctr_clamp, ctr_clamp=ctr_clamp)
        out = npu_delta2bbox(
            rois, deltas, means=means, stds=stds, max_shape=max_shape,
            wh_ratio_clip=wh_ratio_clip, clip_border=clip_border,
            add_ctr_clamp=add_ctr_clamp, ctr_clamp=ctr_clamp)

        self.assertEqual(out.shape, ref.shape)
        ref_f = ref.float().cpu()
        out_f = out.float().cpu()
        max_abs = (ref_f - out_f).abs().max().item()
        # [debug] 打印 golden/npu 前 5 个值 + 首行 + 首个失配位置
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
            nan_cnt = int(torch.isnan(out_f).sum().item())
            print("npu nan count = {} / {}".format(nan_cnt, out_f.numel()))
        ok = torch.allclose(out_f, ref_f, rtol=rtol, atol=atol)
        self.assertTrue(ok, f"delta2bbox mismatch, max_abs_diff={max_abs:.3e}")

    def _check_backward(self, rois, deltas, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.),
                        max_shape=None, wh_ratio_clip=16 / 1000, clip_border=True,
                        add_ctr_clamp=False, ctr_clamp=32, rtol=1e-3, atol=1e-3):
        rois = rois.npu()
        deltas = deltas.npu()
        go = torch.randn(deltas.shape, dtype=torch.float32).npu()

        gd_ref, gr_ref = golden_backward(
            rois, deltas, go, means=means, stds=stds, max_shape=max_shape,
            wh_ratio_clip=wh_ratio_clip, clip_border=clip_border,
            add_ctr_clamp=add_ctr_clamp, ctr_clamp=ctr_clamp)

        rois_n = rois.detach().clone().requires_grad_(True)
        deltas_n = deltas.detach().clone().requires_grad_(True)
        out = npu_delta2bbox(rois_n, deltas_n, means=means, stds=stds, max_shape=max_shape,
                             wh_ratio_clip=wh_ratio_clip, clip_border=clip_border,
                             add_ctr_clamp=add_ctr_clamp, ctr_clamp=ctr_clamp)
        out.backward(go)
        gd = deltas_n.grad
        gr = rois_n.grad

        self.assertEqual(gd.shape, gd_ref.shape)
        self.assertEqual(gr.shape, gr_ref.shape)
        gd_diff = (gd.float().cpu() - gd_ref.float().cpu()).abs().max().item()
        gr_diff = (gr.float().cpu() - gr_ref.float().cpu()).abs().max().item()
        ok_d = torch.allclose(gd.float().cpu(), gd_ref.float().cpu(), rtol=rtol, atol=atol)
        ok_r = torch.allclose(gr.float().cpu(), gr_ref.float().cpu(), rtol=rtol, atol=atol)
        self.assertTrue(ok_d, f"grad_deltas mismatch, max_abs_diff={gd_diff:.3e}")
        self.assertTrue(ok_r, f"grad_rois mismatch, max_abs_diff={gr_diff:.3e}")

    def test_rpn_single_class(self):
        n = 1000
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.1
        self._check(rois, deltas, clip_border=False)

    def test_rpn_clip_border(self):
        n = 2048
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.2
        self._check(rois, deltas, max_shape=(900, 1600), clip_border=True)

    def test_rpn_add_ctr_clamp(self):
        n = 1024
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.5
        self._check(rois, deltas, max_shape=(640, 1280), clip_border=True,
                    add_ctr_clamp=True, ctr_clamp=32.0)

    def test_multi_class(self):
        n = 500
        c = 4
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.15
        self._check(rois, deltas, max_shape=(800, 1400), clip_border=True)

    def test_multi_class_c8_row_major(self):
        # BboxHead 实证主场景（profiling: [1000,4]+[1000,32]），行主序直通路径
        n = 1000
        c = 8
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.15
        self._check(rois, deltas, max_shape=(800, 1400), clip_border=True)

    def test_multi_class_c8_off_tile(self):
        # C=8 时 tileRows 缩水到 128（UB 预算），非对齐尾块走尾窗清零掩码
        n = 1100
        c = 8
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.2
        self._check(rois, deltas, max_shape=(600, 1200), clip_border=True,
                    add_ctr_clamp=True, ctr_clamp=32.0)

    def test_multi_class_c2_row_major(self):
        n = 300
        c = 2
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_multi_class_c16_transpose_path(self):
        # C=16（cols=64）不入直通白名单（OD-120 列组 keep=4 违规），走 csrc transpose 老路径
        n = 2048
        c = 16
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_multi_class_c3_transpose_path(self):
        # C=3（cols=12 不整除 64 窗）不进直通白名单，走 csrc transpose 老路径回归
        n = 700
        c = 3
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_square_deltas_transpose_path(self):
        # N==cols 方阵：kernel 无法区分行/通道主序双解释，csrc 归一 transpose
        n = 32
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 32, dtype=torch.float32) * 0.1
        self._check(rois, deltas, max_shape=(600, 1200), clip_border=True)

    def test_means_stds(self):
        n = 800
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.3
        self._check(rois, deltas,
                    means=(0., 0., 0., 0.), stds=(0.1, 0.1, 0.2, 0.2),
                    max_shape=(720, 1280), clip_border=True)

    def test_off_tile_rows(self):
        # 非 tile 对齐（1024 的尾块）
        n = 1100
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.1
        self._check(rois, deltas, max_shape=(600, 1200), clip_border=True)

    # ---------------- 反向 ----------------
    def test_bwd_single_class(self):
        n = 1000
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, clip_border=False)

    def test_bwd_clip_border(self):
        n = 2048
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.2
        self._check_backward(rois, deltas, max_shape=(900, 1600), clip_border=True)

    def test_bwd_add_ctr_clamp(self):
        n = 1024
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.5
        self._check_backward(rois, deltas, max_shape=(640, 1280), clip_border=True,
                             add_ctr_clamp=True, ctr_clamp=32.0)

    def test_bwd_multi_class_c4(self):
        n = 500
        c = 4
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.15
        self._check_backward(rois, deltas, max_shape=(800, 1400), clip_border=True)

    def test_bwd_multi_class_c8(self):
        n = 1100
        c = 8
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.2
        self._check_backward(rois, deltas, max_shape=(600, 1200), clip_border=True,
                             add_ctr_clamp=True, ctr_clamp=32.0)

    def test_bwd_multi_class_c16_transpose(self):
        n = 2048
        c = 16
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_bwd_multi_class_c2(self):
        # C=2（cols=8）行主序直通路径
        n = 300
        c = 2
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_bwd_multi_class_c3_transpose(self):
        # C=3（cols=12）不入直通白名单，走 csrc transpose 老路径回归
        n = 700
        c = 3
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, c * 4, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, max_shape=(720, 1280), clip_border=True)

    def test_bwd_square_deltas_transpose(self):
        # N==cols 方阵：kernel 无法区分行/通道主序双解释，csrc 归一 transpose 老路径
        n = 32
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 32, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, max_shape=(600, 1200), clip_border=True)

    def test_bwd_means_stds(self):
        n = 800
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.3
        self._check_backward(rois, deltas,
                             means=(0., 0., 0., 0.), stds=(0.1, 0.1, 0.2, 0.2),
                             max_shape=(720, 1280), clip_border=True)

    def test_bwd_off_tile_rows(self):
        n = 1100
        rois = make_rois(n, torch.device("cpu"))
        deltas = torch.randn(n, 4, dtype=torch.float32) * 0.1
        self._check_backward(rois, deltas, max_shape=(600, 1200), clip_border=True)


if __name__ == "__main__":
    run_tests()
