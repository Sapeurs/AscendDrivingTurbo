#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
compare_resume.py - 断点续训恢复一致性对比脚本

对比"未中断对照组"与"中断恢复实验组"在恢复点之后的训练行为,
验证恢复后训练上下文与未中断情况严格等价。

输入:
    samples_A.jsonl  对照组(连续训练) 的样本索引记录
    samples_B.jsonl  实验组(中断恢复) 的样本索引记录
    每行格式: {"batch": <int>, "indices": [<dataset_index>, ...]}

用法:
    python compare_resume.py samples_A.jsonl samples_B.jsonl \
        --from-batch 500 [--tol 0.001]

判定:
    - 数据序列: 实验组恢复后序列 == 对照组对应序列 (严格接续)
    - loss:     若提供 --loss 文件, 对比 loss 偏差 (< tol 达标)
"""

import argparse
import json
import sys


def load_jsonl(path):
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def flatten_indices(records):
    """把 batch 级索引记录展开为样本索引序列。"""
    seq = []
    for r in records:
        seq.extend(r["indices"])
    return seq


def compare_sequences(seq_a, seq_b, start):
    """
    从 start 位置开始逐样本对比两条序列。
    返回 (matched, first_mismatch_index, first_mismatch_detail)。
    """
    a = seq_a[start:]
    b = seq_b[start:]
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i, (i, a[i], b[i])
    return n, None


def compare_losses(loss_a, loss_b, start, tol):
    """对比 loss 序列 (从 start 开始), 返回 (max_rel_diff, ok)。"""
    a = loss_a[start:]
    b = loss_b[start:]
    n = min(len(a), len(b))
    if n == 0:
        return 0.0, True
    max_rel = 0.0
    for i in range(n):
        denom = max(abs(a[i]), 1e-8)
        rel = abs(a[i] - b[i]) / denom
        max_rel = max(max_rel, rel)
    return max_rel, max_rel < tol


def main():
    ap = argparse.ArgumentParser(description="断点续训恢复一致性对比")
    ap.add_argument("samples_a", help="对照组样本索引 jsonl")
    ap.add_argument("samples_b", help="实验组(恢复)样本索引 jsonl")
    ap.add_argument("--from-batch", type=int, default=0,
                    help="从第几个 batch 开始对比 (恢复点之后)")
    ap.add_argument("--loss-a", help="对照组 loss jsonl (每行 float 或 {loss:x})")
    ap.add_argument("--loss-b", help="实验组 loss jsonl")
    ap.add_argument("--tol", type=float, default=0.001,
                    help="loss 相对偏差容差 (默认 0.001 = 0.1%%)")
    args = ap.parse_args()

    rec_a = load_jsonl(args.samples_a)
    rec_b = load_jsonl(args.samples_b)
    seq_a = flatten_indices(rec_a)
    seq_b = flatten_indices(rec_b)

    print("=" * 70)
    print("断点续训恢复一致性对比")
    print("=" * 70)
    print(f"对照组 batch 数: {len(rec_a)}, 样本数: {len(seq_a)}")
    print(f"实验组 batch 数: {len(rec_b)}, 样本数: {len(seq_b)}")
    print(f"对比起点: batch {args.from_batch}")

    # 序列对比
    matched, mismatch = compare_sequences(seq_a, seq_b, args.from_batch)
    if mismatch is None:
        print(f"[数据序列] ✅ 严格接续 (前 {matched} 个样本完全一致)")
        seq_ok = True
    else:
        idx, (i, va, vb) = mismatch
        print(f"[数据序列] ❌ 未严格接续! 首个不一致: 样本序号 {args.from_batch + i}")
        print(f"             对照组={va}  实验组={vb} (前 {idx} 个一致)")
        seq_ok = False

    # loss 对比 (可选)
    if args.loss_a and args.loss_b:
        loss_a = _load_losses(args.loss_a)
        loss_b = _load_losses(args.loss_b)
        max_rel, loss_ok = compare_losses(loss_a, loss_b, args.from_batch, args.tol)
        status = "✅" if loss_ok else "❌"
        print(f"[loss 偏差] {status} max_rel_diff={max_rel:.6f} "
              f"(tol={args.tol}, 通过={'是' if loss_ok else '否'})")
    else:
        loss_ok = None
        print("[loss 偏差] 未提供 --loss-a/--loss-b, 跳过")

    print("=" * 70)
    overall = seq_ok and (loss_ok in (True, None))
    print(f"结论: {'✅ 恢复一致性达标' if overall else '❌ 恢复一致性未达标'}")
    print("=" * 70)
    sys.exit(0 if overall else 1)


def _load_losses(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            v = json.loads(line)
            if isinstance(v, dict):
                v = v.get("loss", list(v.values())[0])
            out.append(float(v))
    return out


if __name__ == "__main__":
    main()
