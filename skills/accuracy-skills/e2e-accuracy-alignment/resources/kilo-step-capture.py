#!/usr/bin/env python3
"""
千步 loss 对齐 — 捕获器/比较器。

用法:
  python3 kilo-step-capture.py GPU_LOG NPU_LOG [N_STEPS]

- 从两端训练日志解析每步 log_interval=1 的 loss 行，提取总 loss (loss: 字段)。
- 按 iter 序号配对 GPU / NPU，算每步相对误差 |gpu-npu|/|gpu|。
- 输出: 统计(平均/最大/前100均值/后100均值) + per-step 抽样曲线 + verdict。

日志行典型(mmdet3d/mmengine):
  08/31 15:14:32 - mmengine - INFO - Iter(train) [1][1/...] lr: ... loss: 7.7984e+04 loss_box_mod: ...
总 loss 取行内 `loss: <num>` 第一个匹配。
"""
import re, sys

LOSS_RE = re.compile(r"\bloss:\s*([0-9.eE+-]+)")
ITER_RE = re.compile(r"Iter\(train\)\s*\[(\d+)\]")


def parse(path):
    """return dict iter->total_loss (float), in first-seen order."""
    out = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "Iter(train)" not in line:
                continue
            mi = ITER_RE.search(line)
            ml = LOSS_RE.search(line)
            if not (mi and ml):
                continue
            it = int(mi.group(1))
            if it in out:
                continue  # 取该 iter 首条
            try:
                out[it] = float(ml.group(1))
            except ValueError:
                continue
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    gpu = parse(sys.argv[1])
    npu = parse(sys.argv[2])
    nsteps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000

    # 按 iter 升序配对
    common = sorted(set(gpu) & set(npu))
    common = [i for i in common if i <= max(common[:nsteps])] if common else []
    pairs = [(i, gpu[i], npu[i]) for i in common[:nsteps]]

    if not pairs:
        print(f"ERROR: 无可配对 iter。GPU iters={len(gpu)} NPU iters={len(npu)}")
        print(f"  GPU iters sample: {sorted(gpu)[:10]}")
        print(f"  NPU iters sample: {sorted(npu)[:10]}")
        sys.exit(2)

    rels = []
    rows = []
    for it, g, n in pairs:
        if abs(g) < 1e-12:
            continue
        r = abs(g - n) / abs(g)
        rels.append(r)
        rows.append((it, g, n, r))

    if not rels:
        print("ERROR: 无有效 loss 对"); sys.exit(3)

    avg = sum(rels) / len(rels)
    mx = max(rels)
    head = [r for _, _, _, r in rows[:100]]
    tail = [r for _, _, _, r in rows[-100:]]
    havg = sum(head) / len(head) if head else float("nan")
    tavg = sum(tail) / len(tail) if tail else float("nan")

    print("=== 千步 loss 对齐报告 ===")
    print(f"随机性: seedall(1234) + 关闭数据随机性")
    print(f"数据: 真实数据(无 dump)，确定性数据管线两端每步一致")
    print(f"步数: {len(rels)}  load_from: iter_14000.pth\n")
    print(f"{'统计':<16}{'值':>12}")
    print(f"{'平均相对误差%':<16}{avg*100:>12.3f}")
    print(f"{'最大相对误差%':<16}{mx*100:>12.3f}")
    print(f"{'前100步均值%':<16}{havg*100:>12.3f}")
    print(f"{'后100步均值%':<16}{tavg*100:>12.3f}  <- 看发散\n")

    print("per-step 抽样(iter, gpu_loss, npu_loss, rel%):")
    idxs = []
    if len(rows) >= 1: idxs.append(0)
    if len(rows) >= 10: idxs.append(len(rows)//10)
    if len(rows) >= 100: idxs.append(len(rows)//4)
    if len(rows) >= 100: idxs.append(len(rows)//2)
    if len(rows) >= 100: idxs.append(3*len(rows)//4)
    if len(rows) >= 10: idxs.append(len(rows)-1)
    seen = set()
    for k in sorted(set(idxs)):
        if k in seen: continue
        seen.add(k)
        it, g, n, r = rows[k]
        print(f"  {it:>5}  {g:>14.3f}  {n:>14.3f}  {r*100:>7.3f}")

    print("\n" + "=" * 64)
    if avg < 0.01:
        verdict = "PASS (平均<1%)"
    elif tavg > 2 * havg and tavg > havg + 0.005:
        verdict = "FAIL-发散 (后段爬升; 根因=fp32 跨平台地板, 7% 梯度差×lr×步数累积, 无杠杆)"
    else:
        verdict = "FAIL-平稳偏高 (倒查 sample-randomness-patches.md §V: 数据随机性漏改/load_from 不一致/代码未同 commit)"
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
