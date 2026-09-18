#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse Log - 训练日志解析脚本（封装 Skill 03 的 parse_training_log.py）

功能:
  1. 调用 Skill 03 的 parse_training_log.py 生成对比 Excel
  2. 提取 step 11~300 的平均单步耗时
  3. 输出 JSON 格式的统计结果

用法:
  python parse_log.py --log <log_file> [--baseline <baseline_log>] \\
    --skill03-dir <skill03_path> --output <output.json> \\
    --skip 10 --max-step 300
"""

import argparse
import json
import os
import subprocess
import sys


def find_skill03_script(skill03_dir):
    """查找 Skill 03 的 parse_training_log.py 脚本"""
    candidates = [
        os.path.join(skill03_dir, "scripts", "parse_training_log.py"),
        os.path.join(skill03_dir, "log_analysis_skill", "scripts", "parse_training_log.py"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def run_skill03(script, log1, log2, output_xlsx, skip=10, max_step=300):
    """调用 Skill 03 生成对比 Excel"""
    cmd = [
        sys.executable, script,
        log1, log2,
        "-o", output_xlsx,
        "-skip", str(skip),
        "-max", str(max_step),
    ]
    print(f"[INFO] 执行: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        print(f"[ERROR] Skill 03 执行失败: {result.stderr}")
        return False
    print(f"[INFO] Excel 已生成: {output_xlsx}")
    return True


def extract_stats_from_excel(output_xlsx):
    """从 Excel 汇总统计 Sheet 提取关键指标"""
    try:
        import openpyxl
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "openpyxl", "-q"])
        import openpyxl

    wb = openpyxl.load_workbook(output_xlsx)
    ws = wb.worksheets[3]  # 汇总统计 Sheet

    stats = {}
    for row in ws.iter_rows(values_only=True):
        if row[0] and isinstance(row[0], str):
            key = row[0].strip()
            if len(row) > 1 and row[1] is not None:
                try:
                    stats[key] = float(row[1])
                except (ValueError, TypeError):
                    stats[key] = row[1]
            if len(row) > 2 and row[2] is not None:
                try:
                    stats[f"{key}_log2"] = float(row[2])
                except (ValueError, TypeError):
                    stats[f"{key}_log2"] = row[2]

    return stats


def main():
    parser = argparse.ArgumentParser(description="训练日志解析（封装 Skill 03）")
    parser.add_argument("--log", required=True, help="训练日志文件路径")
    parser.add_argument("--baseline", default=None, help="基线日志文件路径（可选）")
    parser.add_argument("--skill03-dir", required=True, help="Skill 03 目录路径")
    parser.add_argument("--output", default="./log_stats.json", help="输出 JSON 文件路径")
    parser.add_argument("--excel-output", default=None, help="Excel 输出路径")
    parser.add_argument("--skip", type=int, default=10, help="跳过前 N 步预热")
    parser.add_argument("--max-step", type=int, default=300, help="最大统计步数")

    args = parser.parse_args()

    # 查找 Skill 03 脚本
    script = find_skill03_script(args.skill03_dir)
    if not script:
        print(f"[ERROR] 未找到 Skill 03 脚本: {args.skill03_dir}")
        sys.exit(1)

    # 确定 Excel 输出路径
    if args.excel_output:
        excel_output = args.excel_output
    else:
        excel_output = args.output.replace(".json", ".xlsx")

    # 确定对比日志
    log2 = args.baseline if args.baseline else args.log

    # 执行 Skill 03
    success = run_skill03(script, args.log, log2, excel_output, args.skip, args.max_step)
    if not success:
        sys.exit(1)

    # 提取统计
    stats = extract_stats_from_excel(excel_output)
    stats["log_file"] = args.log
    stats["baseline_file"] = args.baseline or args.log
    stats["excel_file"] = excel_output
    stats["skip"] = args.skip
    stats["max_step"] = args.max_step

    # 输出 JSON
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 统计结果: {args.output}")

    # 打印关键指标
    for key in ["平均 time (s)", "平均 data_time (s)"]:
        if key in stats:
            print(f"  {key}: {stats[key]:.3f}")


if __name__ == "__main__":
    main()
