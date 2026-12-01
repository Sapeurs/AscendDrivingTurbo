#!/usr/bin/env python3
"""Verify an edge-fetch retrofit from an artifacts document.

The project produces ``artifacts.json``; this script applies the acceptance
thresholds and writes both machine-readable and human-readable reports.  It
never talks to the object store itself, so it can run in CI without credentials.

Exit code: 0 when every gating check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: str):
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--out", default="reports/acceptance.json")
    parser.add_argument("--md", default="reports/acceptance.md")
    parser.add_argument("--max-disk-mb", type=float, default=5.0)
    parser.add_argument("--max-label-ratio", type=float, default=0.10)
    parser.add_argument("--max-train-ratio", type=float, default=0.60)
    parser.add_argument("--min-prefetch-improvement", type=float, default=0.10)
    parser.add_argument("--max-loss-delta", type=float, default=0.20)
    parser.add_argument("--max-acc-delta", type=float, default=0.05)
    parser.add_argument("--max-warm-startup-seconds", type=float, default=1.0)
    parser.add_argument("--max-fetch-error-ratio", type=float, default=0.01)
    parser.add_argument("--max-index-builds", type=int, default=1)
    args = parser.parse_args()

    art = load(args.artifacts)
    checks = []

    def check(name: str, ok: bool, value, threshold, detail: str = "") -> None:
        checks.append(
            {
                "name": name,
                "ok": bool(ok),
                "value": value,
                "threshold": threshold,
                "detail": detail,
            }
        )

    steps = art.get("steps") or []
    failed_steps = [s["name"] for s in steps if not s.get("ok")]
    check("实验步骤全部成功", not failed_steps and not art.get("failures"), failed_steps or "all ok", "no failures")

    compare = art.get("compare") or {}
    check(
        "样本逐元素一致",
        bool(compare.get("passed")) and int(compare.get("samples", 0)) >= 20,
        f"samples={compare.get('samples')} max_diff={compare.get('max_abs_diff')}",
        ">=20 samples, diff<=1e-6",
    )

    deterministic = art.get("deterministic") or {}
    check(
        "CPU 确定性收敛一致",
        bool(deterministic.get("passed")) and float(deterministic.get("abs_delta", 1)) <= 1e-4,
        f"baseline={deterministic.get('baseline_loss')} edge={deterministic.get('edge_loss')} delta={deterministic.get('abs_delta')}",
        "<= 1e-4",
    )

    base = art.get("baseline") or {}
    edge = art.get("edge") or {}
    base_loss, edge_loss = base.get("final_loss"), edge.get("final_loss")
    loss_delta = abs((edge_loss or 0) - (base_loss or 0)) / max(abs(base_loss or 0), 1e-6)
    check(
        "训练收敛一致（loss）",
        base_loss is not None and edge_loss is not None and loss_delta <= args.max_loss_delta,
        f"baseline={base_loss} edge={edge_loss} delta={loss_delta:.4f}",
        f"<= {args.max_loss_delta}",
    )
    acc_delta = abs((edge.get("final_acc") or 0) - (base.get("final_acc") or 0))
    check(
        "训练精度一致（acc）",
        base.get("final_acc") is not None and acc_delta <= args.max_acc_delta,
        f"baseline={base.get('final_acc')} edge={edge.get('final_acc')} delta={acc_delta:.4f}",
        f"<= {args.max_acc_delta}",
    )

    disk = art.get("disk") or {}
    disk_mb = float(disk.get("edge_cache_bytes", 0)) / 1024 / 1024
    check("本地盘仅保留索引", disk_mb <= args.max_disk_mb, f"{disk_mb:.3f} MiB", f"<= {args.max_disk_mb} MiB")
    suffixes = disk.get("edge_cache_suffixes") or {}
    payload = int(suffixes.get(".jpg", 0)) + int(suffixes.get(".pkl", 0)) + int(suffixes.get(".fpk", 0))
    check("本地盘无数据本体", payload == 0, f"jpg={suffixes.get('.jpg',0)} pkl={suffixes.get('.pkl',0)} fpk={suffixes.get('.fpk',0)}", "0 payload files")

    columns = art.get("columns") or {}
    label_ratio = float((columns.get("label_only") or {}).get("ratio", 1.0))
    train_ratio = float((columns.get("train_columns") or {}).get("ratio", 1.0))
    check("标签列裁剪", label_ratio <= args.max_label_ratio, f"{label_ratio:.4f}", f"<= {args.max_label_ratio}")
    check("训练列裁剪", train_ratio <= args.max_train_ratio, f"{train_ratio:.4f}", f"<= {args.max_train_ratio}")

    fault = art.get("fault_resample") or {}
    skip_ratio = float(fault.get("skip_ratio", 0))
    check(
        "坏帧重采样不中断",
        bool(fault.get("passed")) and 0.01 <= skip_ratio <= 0.30,
        f"skip_ratio={skip_ratio} crashed={fault.get('crashed')}",
        "1%..30% skipped, no crash",
    )
    fuse = art.get("fault_fuse") or {}
    check(
        "错误率熔断",
        bool(fuse.get("passed")) and bool(fuse.get("fused")),
        f"fused={fuse.get('fused')} ratio={fuse.get('error_ratio')}",
        "RuntimeError when > threshold",
    )

    prefetch = art.get("prefetch") or {}
    improvement = float(prefetch.get("p50_improvement", prefetch.get("p95_improvement", 0)))
    check(
        "预取降低 P50 延迟",
        improvement >= args.min_prefetch_improvement,
        f"p50 {improvement:.2%} (p95 {float(prefetch.get('p95_improvement', 0)):.2%})",
        f">= {args.min_prefetch_improvement:.0%}",
    )

    warm = art.get("warm_startup") or {}
    warm_seconds = float(warm.get("startup_seconds", 1e9))
    check(
        "热索引启动时间",
        warm_seconds <= args.max_warm_startup_seconds,
        f"{warm_seconds:.3f}s",
        f"<= {args.max_warm_startup_seconds:.1f}s",
    )

    stats = edge.get("worker_stats") or {}
    fetch_total = int(stats.get("fetch_total", 0))
    bytes_per_fetch = float(stats.get("bytes_read", 0)) / max(fetch_total, 1)
    avg_full = float(columns.get("avg_full_frame_bytes", 0) or 1)
    check(
        "按需字节核算",
        fetch_total > 0 and bytes_per_fetch <= avg_full * args.max_train_ratio * 1.3,
        f"{bytes_per_fetch:.0f} B/frame (full={avg_full:.0f} B)",
        f"<= {avg_full * args.max_train_ratio * 1.3:.0f} B/frame",
    )
    check(
        "无系统性拉取错误",
        float(stats.get("error_ratio", 0)) <= args.max_fetch_error_ratio,
        f"error_ratio={stats.get('error_ratio')}",
        f"<= {args.max_fetch_error_ratio}",
    )

    base_disk = float(base.get("disk_bytes", 0))
    raw_bytes = float(disk.get("raw_cache_bytes", 0) or 0)
    check(
        "原始工程确实落盘",
        base_disk >= 0.5 * raw_bytes and base_disk >= 10 * max(float(disk.get("edge_cache_bytes", 1)), 1),
        f"raw={base_disk/1024/1024:.1f} MiB, index={disk.get('edge_cache_bytes')} B",
        "raw >= 50% of dataset and 10x index",
    )

    builds = art.get("index_build_count")
    if builds is not None:
        check("索引单次构建", int(builds) <= args.max_index_builds, builds, f"<= {args.max_index_builds}")

    passed = sum(1 for c in checks if c["ok"])
    total = len(checks)
    report = {
        "artifacts": str(Path(args.artifacts).resolve()),
        "passed": passed == total,
        "checks": checks,
        "summary": {"passed": passed, "total": total},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 边拉边取验收报告", "", f"通过：{passed}/{total}", "", "| 检查项 | 结果 | 实测 | 阈值 |", "| --- | --- | --- | --- |"]
    for c in checks:
        lines.append(f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['value']} | {c['threshold']} |")
    md = Path(args.md)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
