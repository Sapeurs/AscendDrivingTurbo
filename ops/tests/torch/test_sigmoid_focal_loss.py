import sys
import torch
import torch_npu

import ad_driving
from ad_driving.ops import sigmoid_focal_loss as ad_focal

PASS = 0
FAIL = 0
FAILED = []


def run_test(name, func):
    global PASS, FAIL
    try:
        func()
        PASS += 1
        print(f"  [PASS] {name}")
    except AssertionError as e:
        FAIL += 1
        FAILED.append(name)
        print(f"  [FAIL] {name}: {e}")
    except Exception as e:
        FAIL += 1
        FAILED.append(f"{name} ({e})")
        print(f"  [FAIL] {name}: EXCEPTION {e}")


def _ref(pred, onehot, gamma=2.0, alpha=0.25):
    """纯 Python fp32 参考实现 (与 mmdet py_sigmoid_focal_loss 同公式)"""
    p = pred.sigmoid()
    pt = (1 - p) * onehot + p * (1 - onehot)
    fw = (alpha * onehot + (1 - alpha) * (1 - onehot)) * pt.pow(gamma)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        pred, onehot, reduction="none") * fw


def _onehot(labels, c):
    oh = torch.zeros(labels.shape[0], c, dtype=torch.float32)
    oh[torch.arange(labels.shape[0]), labels] = 1.0
    return oh


def _grad_ref(logits, labels, gamma=2.0, alpha=0.25):
    x = logits.float().clone().requires_grad_(True)
    loss = _ref(x, _onehot(labels, logits.shape[1]), gamma, alpha).sum()
    loss.backward()
    return x.grad


print("=== 1. autocast fp16 (训练环境模拟, 旧 nan 触发场景) ===")


def t_autocast_fp16():
    torch.manual_seed(42)
    n, c = 512, 8
    logits_np = (torch.randn(n, c) * 15.0)
    labels_np = torch.randint(0, c, (n,))
    with torch.autocast(device_type='npu', dtype=torch.float16):
        pred = logits_np.npu()
        lab = labels_np.npu()
        out = ad_focal(pred, lab, 2.0, 0.25, None, "none")
        out = out.cpu().float().flatten()
    assert not torch.isnan(out).any(), "nan in autocast fp16"
    assert not torch.isinf(out).any(), "inf in autocast fp16"


run_test("autocast_fp16(512x8,scale=15)", t_autocast_fp16)


def t_autocast_convergence():
    torch.manual_seed(0)
    n, c = 1024, 8
    for scale in [0.1, 1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
        logits_np = torch.randn(n, c) * scale
        labels_np = torch.randint(0, c, (n,))
        with torch.autocast(device_type='npu', dtype=torch.float16):
            pred = logits_np.npu()
            lab = labels_np.npu()
            out = ad_focal(pred, lab, 2.0, 0.25, None, "none")
            out = out.cpu().float().flatten()
        assert not torch.isnan(out).any(), f"nan scale={scale}"
        assert not torch.isinf(out).any(), f"inf scale={scale}"


run_test("autocast_convergence(0.1->50)", t_autocast_convergence)


def t_autocast_high_conf():
    torch.manual_seed(123)
    n, c = 2048, 8
    logits = torch.randn(n, c) * 2.0
    mask = torch.rand(n) < 0.3
    logits[mask] = (logits[mask] * 15.0).clamp(-60, 60)
    labels = torch.randint(0, c, (n,))
    with torch.autocast(device_type='npu', dtype=torch.float16):
        pred = logits.npu()
        lab = labels.npu()
        out = ad_focal(pred, lab, 2.0, 0.25, None, "none")
        out = out.cpu().float().flatten()
    assert not torch.isnan(out).any(), "nan in high-conf autocast"
    assert not torch.isinf(out).any(), "inf in high-conf autocast"
    normal_mask = (~mask).unsqueeze(1).expand(logits.shape[0], c).flatten()
    ref = _ref(logits.float(), _onehot(labels, c)).flatten()
    if out.shape == ref.shape:
        diff = (out[normal_mask] - ref[normal_mask]).abs().max().item()
        assert diff < 0.15, f"max_diff={diff:.4f}"


run_test("autocast_high_conf(2048x8,30%饱和)", t_autocast_high_conf)

print("\n=== 2. 前向数值 (vs 纯Python fp32 参考) ===")


def t_match(n, c, scale, tag, seed=42):
    torch.manual_seed(seed)
    logits = (torch.randn(n, c) * scale).half()
    labels = torch.randint(0, c, (n,))
    pred = logits.npu()
    lab = labels.npu()
    out = ad_focal(pred, lab, 2.0, 0.25, None, "none").cpu().float().flatten()
    ref = _ref(logits.float(), _onehot(labels, c)).flatten()
    d = (out - ref).abs().max().item()
    assert d < 0.15, f"max_diff={d:.4f} {tag}"


run_test("match_normal(512x8,s=2)", lambda: t_match(512, 8, 2.0, "normal"))
run_test("match_saturated(512x8,s=15)", lambda: t_match(512, 8, 15.0, "sat"))
run_test("match_extreme(512x8,s=30)", lambda: t_match(512, 8, 30.0, "ext"))

print("\n=== 3. 反向数值 (vs 纯Python fp32 autograd 参考) ===")


def t_grad_match(scale, tag):
    torch.manual_seed(42)
    n, c = 512, 8
    logits = (torch.randn(n, c) * scale).half()
    labels = torch.randint(0, c, (n,))
    pred = logits.npu().requires_grad_(True)
    lab = labels.npu()
    out = ad_focal(pred, lab, 2.0, 0.25, None, "sum")
    out.backward()
    g = pred.grad.cpu().float().flatten()
    assert not torch.isnan(g).any(), f"nan grad {tag}"
    assert not torch.isinf(g).any(), f"inf grad {tag}"
    gr = _grad_ref(logits, labels).flatten()
    d = (g - gr).abs().max().item()
    assert d < 0.05, f"grad max_diff={d:.6f} {tag}"


run_test("grad_match_normal(s=2)", lambda: t_grad_match(2.0, "normal"))
run_test("grad_match_large(s=10)", lambda: t_grad_match(10.0, "large"))


def t_grad_extreme():
    torch.manual_seed(7)
    n, c = 1024, 8
    logits = (torch.randn(n, c) * 20.0).half()
    labels = torch.randint(0, c, (n,))
    pred = logits.npu().requires_grad_(True)
    lab = labels.npu()
    out = ad_focal(pred, lab, 2.0, 0.25, None, "sum")
    out.backward()
    g = pred.grad.cpu().float()
    assert not torch.isnan(g).any(), "nan grad extreme"
    assert not torch.isinf(g).any(), "inf grad extreme"


run_test("grad_extreme(s=20,1024x8)", t_grad_extreme)

print("\n=== 4. 精度定量测试 (纯Python fp32 参考, 收紧阈值) ===")


def t_prec_forward():
    """良好条件数据 (s=2): 前向绝对+相对误差定量校验"""
    torch.manual_seed(2026)
    n, c = 1024, 8
    logits = (torch.randn(n, c) * 2.0).half()
    labels = torch.randint(0, c, (n,))
    out = ad_focal(logits.npu(), labels.npu(), 2.0, 0.25, None, "none").cpu().float().flatten()
    ref = _ref(logits.float(), _onehot(labels, c)).flatten()
    abs_d = (out - ref).abs()
    max_abs = abs_d.max().item()
    assert max_abs < 0.01, f"forward max_abs={max_abs:.6f} (阈值0.01)"
    big = ref > 0.01
    if big.any():
        rel = (abs_d[big] / ref[big]).max().item()
        assert rel < 0.15, f"forward max_rel={rel:.4f} (阈值0.15)"


run_test("prec_forward_tight(s=2,abs<0.01,rel<15%)", t_prec_forward)


def t_prec_backward():
    """良好条件数据 (s=2): 反向梯度绝对+相对误差定量校验"""
    torch.manual_seed(2027)
    n, c = 1024, 8
    logits = (torch.randn(n, c) * 2.0).half()
    labels = torch.randint(0, c, (n,))
    pred = logits.npu().requires_grad_(True)
    ad_focal(pred, labels.npu(), 2.0, 0.25, None, "none").sum().backward()
    g = pred.grad.cpu().float().flatten()
    gr = _grad_ref(logits, labels).flatten()
    abs_d = (g - gr).abs()
    max_abs = abs_d.max().item()
    assert max_abs < 0.005, f"backward max_abs={max_abs:.6f} (阈值0.005)"
    big = gr.abs() > 0.005
    if big.any():
        rel = (abs_d[big] / gr.abs()[big]).max().item()
        assert rel < 0.2, f"backward max_rel={rel:.4f} (阈值0.2)"


run_test("prec_backward_tight(s=2,abs<0.005,rel<20%)", t_prec_backward)


def t_binary_cls():
    """二分类路径 (n_class=1): C++ binding 的 target_y=1-target 转换 vs 参考实现"""
    torch.manual_seed(2028)
    n = 512
    logits = (torch.randn(n, 1) * 3.0).half()
    labels = torch.randint(0, 2, (n,))
    out = ad_focal(logits.npu(), labels.npu(), 2.0, 0.25, None, "none").cpu().float().flatten()
    onehot = (1.0 - labels.float()).reshape(n, 1)
    ref = _ref(logits.float(), onehot).flatten()
    d = (out - ref).abs().max().item()
    assert d < 0.01, f"binary max_diff={d:.6f} (阈值0.01)"
    assert out.shape == ref.shape, f"shape {out.shape} vs {ref.shape}"


run_test("binary_cls(n_class=1)", t_binary_cls)


def t_reductions():
    """mean/sum reduction 与参考实现的一致性"""
    torch.manual_seed(2029)
    n, c = 512, 8
    logits = (torch.randn(n, c) * 2.0).half()
    labels = torch.randint(0, c, (n,))
    ref_none = _ref(logits.float(), _onehot(labels, c))
    ref_sum = ref_none.sum().item()
    ref_mean = ref_sum / n

    out_sum = ad_focal(logits.npu(), labels.npu(), 2.0, 0.25, None, "sum").cpu().float().item()
    out_mean = ad_focal(logits.npu(), labels.npu(), 2.0, 0.25, None, "mean").cpu().float().item()

    ds = abs(out_sum - ref_sum)
    dm = abs(out_mean - ref_mean)
    assert ds < 1.0, f"sum diff={ds:.4f} (ref={ref_sum:.2f})"
    assert dm < 0.005, f"mean diff={dm:.6f} (ref={ref_mean:.4f})"


run_test("reductions(sum/mean)", t_reductions)

print("\n=== 5. 训练式集成 (autocast + backward, 模拟AMP) ===")


def t_training_style():
    torch.manual_seed(2026)
    n, c = 2048, 8
    for scale in [2.0, 15.0, 30.0]:
        logits = (torch.randn(n, c) * scale)
        labels = torch.randint(0, c, (n,))
        with torch.autocast(device_type='npu', dtype=torch.float16):
            pred = logits.npu().requires_grad_(True)
            loss = ad_focal(pred, labels.npu(), 2.0, 0.25, None, "mean")
        loss.backward()
        g = pred.grad.cpu().float()
        assert not torch.isnan(g).any(), f"nan grad scale={scale}"
        assert not torch.isinf(g).any(), f"inf grad scale={scale}"
        assert g.abs().sum().item() > 0, f"zero grad scale={scale}"


run_test("training_style(3 scales, fwd+bwd)", t_training_style)

print("\n=== 6. 大规模与参数扫描 ===")


def t_large():
    torch.manual_seed(0)
    logits = (torch.randn(4096, 8) * 3.0).half().npu()
    labels = torch.randint(0, 8, (4096,)).npu()
    out = ad_focal(logits, labels, 2.0, 0.25, None, "none").cpu().float().flatten()
    assert not torch.isnan(out).any(), "nan"
    assert not torch.isinf(out).any(), "inf"


run_test("large_fp16(4096x8)", t_large)


def t_params():
    for g in [0.5, 1.0, 2.0, 5.0]:
        for a in [0.1, 0.25, 0.5, 0.9]:
            torch.manual_seed(42)
            logits = (torch.randn(256, 8) * 10.0).half().npu()
            labels = torch.randint(0, 8, (256,)).npu()
            out = ad_focal(logits, labels, g, a, None, "none").cpu().float().flatten()
            assert not torch.isnan(out).any(), f"nan g={g} a={a}"
            assert not torch.isinf(out).any(), f"inf g={g} a={a}"


run_test("extreme_params(16combos)", t_params)

print(f"\n{'=' * 50}")
print(f"Result: {PASS} PASS, {FAIL} FAIL")
if FAILED:
    for t in FAILED:
        print(f"  FAIL: {t}")
    sys.exit(1)
print("ALL PASS!")
sys.exit(0)
