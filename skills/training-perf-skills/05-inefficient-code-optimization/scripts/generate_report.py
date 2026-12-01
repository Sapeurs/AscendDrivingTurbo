#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Report - 低效代码优化汇总报告生成脚本

功能:
  1. 扫描 --results-dir 下的 .json 统计文件（按文件名排序），取第一个含
     "平均 time (s)" 的文件作为基线，其余文件相对该基线计算收益
  2. 生成 Markdown 格式的汇总对比报告（收益 > 1% 判为"保留"，否则"低收益"）
  3. 推荐最优方案

注意:
  --baseline-log 仅原样写入报告头部作为溯源引用，脚本不会解析该文件；
  真正的基线数值来自 results-dir 中按文件名排序的第一个 JSON
  （通常由 parse_log.py 产出，如 stats_baseline.json → stats_方案1.json ...）。

用法:
  python generate_report.py \\
    --baseline-log ./logs/baseline.log \\
    --results-dir ./logs/ \\
    --output ./reports/低效代码优化汇总报告.md
"""

import argparse
import json
import os
import sys
from datetime import datetime


def load_stats(results_dir):
    """加载所有方案的统计结果"""
    plans = []
    for f in sorted(os.listdir(results_dir)):
        if f.endswith(".json"):
            path = os.path.join(results_dir, f)
            with open(path, "r", encoding="utf-8") as fh:
                stats = json.load(fh)
                stats["file"] = f
                plans.append(stats)
    return plans


def generate_report(baseline_log, plans, output_path):
    """生成 Markdown 汇总报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("# 低效代码优化 — 汇总报告\n")
    lines.append(f"> 生成时间: {now}")
    lines.append(f"> 基线日志: `{baseline_log}`")
    lines.append(f"> 验证方案数: {len(plans)}")
    lines.append("")

    # 方案对比表
    lines.append("## 方案对比\n")
    lines.append("| 方案 | step 11~200 均值 | 收益 | 结论 |")
    lines.append("|------|-----------------|------|------|")

    baseline_avg = None
    best_plan = None
    best_time = float("inf")

    for plan in plans:
        name = plan.get("file", "unknown").replace(".json", "")
        avg_time = plan.get("平均 time (s)")
        if avg_time is not None:
            if baseline_avg is None:
                baseline_avg = avg_time
                lines.append(f"| {name} (基线) | {avg_time:.3f}s | — | — |")
            else:
                benefit = (baseline_avg - avg_time) / baseline_avg * 100
                conclusion = "✅ 保留" if benefit > 1 else "❌ 低收益"
                lines.append(f"| {name} | {avg_time:.3f}s | ↓{benefit:.1f}% | {conclusion} |")
                if avg_time < best_time:
                    best_time = avg_time
                    best_plan = name

    lines.append("")

    # 最优方案推荐
    if best_plan and baseline_avg:
        overall_benefit = (baseline_avg - best_time) / baseline_avg * 100
        lines.append("## ★ 最优方案\n")
        lines.append(f"- **方案**: {best_plan}")
        lines.append(f"- **step 11~200 均值**: {best_time:.3f}s")
        lines.append(f"- **收益**: ↓{overall_benefit:.1f}%")
        lines.append(f"- **建议**: {'✅ 强烈建议实施' if overall_benefit > 5 else '⚠️ 根据项目情况决定'}")
        lines.append("")

    # 收益评估
    lines.append("## 是否有必要修改？\n")
    lines.append("| 收益范围 | 建议 |")
    lines.append("|---------|------|")
    lines.append("| > 5% | ✅ 建议修改 |")
    lines.append("| 2-5% | ⚠️ 根据项目时间安排 |")
    lines.append("| < 2% | ❌ 暂不建议 |")
    lines.append("")

    report = "\n".join(lines)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[INFO] 报告已生成: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="低效代码优化汇总报告生成")
    parser.add_argument("--baseline-log", required=True,
                        help="基线日志文件路径（仅写入报告头部作溯源引用，不参与统计；"
                             "实际基线=results-dir 中按文件名排序的第一个 JSON）")
    parser.add_argument("--results-dir", required=True,
                        help="各方案统计结果目录（按文件名排序，第一个 JSON 即基线）")
    parser.add_argument("--output", default="./reports/低效代码优化汇总报告.md", help="输出报告路径")

    args = parser.parse_args()

    plans = load_stats(args.results_dir)
    if not plans:
        print(f"[ERROR] 未找到统计结果: {args.results_dir}")
        sys.exit(1)

    generate_report(args.baseline_log, plans, args.output)


if __name__ == "__main__":
    main()
