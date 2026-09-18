#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智驾大模型训练性能调优 — Skill 一键导出工具

将全部 Skill（总控 + 5 个原子 Skill）打包为 zip 文件，
方便分发到其他项目或机器。

用法:
  python export_skills.py [--output OUTPUT_ZIP] [--skill-dir SKILL_DIR]

示例:
  python export_skills.py
  python export_skills.py --output ./my_skills.zip
  python export_skills.py --skill-dir /path/to/workdir/skill
"""

import argparse
import os
import sys
import zipfile
import tempfile
import shutil
from datetime import datetime


# 要打包的 Skill 目录（按编号排序）
SKILL_DIRS = [
    "00-training-perf-orchestration",
    "01-cpu-core-binding",
    "02-data-preprocessing-optimization",
    "03-memory-optimization",
    "04-communication-optimization",
    "05-inefficient-code-optimization",
    "06-training-debug-log-framework",
    "07-step-data-comparison-tool",
]

# 排除的文件/目录模式
EXCLUDE_PATTERNS = [
    "__pycache__",
    ".pyc",
    ".git",
    ".DS_Store",
    "test/input",  # 排除测试数据（通常很大）
]


def should_exclude(filepath):
    """检查文件是否应该被排除"""
    for pattern in EXCLUDE_PATTERNS:
        if pattern in filepath:
            return True
    return False


def export_skills(skill_dir, output_path):
    """导出所有 Skill 到 zip 文件"""

    if not os.path.isdir(skill_dir):
        print(f"ERROR: Skill 目录不存在: {skill_dir}")
        sys.exit(1)

    # 检查各 Skill 目录是否存在
    found_skills = []
    missing_skills = []
    for sd in SKILL_DIRS:
        full_path = os.path.join(skill_dir, sd)
        if os.path.isdir(full_path):
            found_skills.append(sd)
        else:
            missing_skills.append(sd)

    if missing_skills:
        print(f"WARNING: 以下 Skill 目录未找到（将跳过）:")
        for ms in missing_skills:
            print(f"  - {ms}")

    if not found_skills:
        print("ERROR: 没有找到任何 Skill 目录")
        sys.exit(1)

    # 创建临时目录
    tmp_dir = tempfile.mkdtemp(prefix="skills_export_")
    archive_name = "training_perf_tuning_skills"
    archive_dir = os.path.join(tmp_dir, archive_name)
    os.makedirs(archive_dir)

    total_files = 0
    total_size = 0

    try:
        # 复制各 Skill 目录
        for sd in found_skills:
            src = os.path.join(skill_dir, sd)
            dst = os.path.join(archive_dir, sd)
            print(f"  打包: {sd}/")

            for root, dirs, files in os.walk(src):
                # 过滤排除的目录
                dirs[:] = [d for d in dirs if not should_exclude(os.path.join(root, d))]

                for f in files:
                    src_file = os.path.join(root, f)
                    if should_exclude(src_file):
                        continue

                    rel_path = os.path.relpath(src_file, src)
                    dst_file = os.path.join(dst, rel_path)
                    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    total_files += 1
                    total_size += os.path.getsize(src_file)

        # 创建 zip 文件
        print(f"\n  生成 zip: {output_path}")
        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(archive_dir):
                for f in files:
                    file_path = os.path.join(root, f)
                    arcname = os.path.relpath(file_path, tmp_dir)
                    zf.write(file_path, arcname)

        zip_size = os.path.getsize(output_path)

        print(f"\n{'='*60}")
        print(f"  导出完成!")
        print(f"  Skill 数量: {len(found_skills)}")
        print(f"  文件总数:   {total_files}")
        print(f"  原始大小:   {total_size / 1024 / 1024:.1f} MB")
        print(f"  压缩包大小: {zip_size / 1024 / 1024:.1f} MB")
        print(f"  输出文件:   {output_path}")
        print(f"{'='*60}")

    finally:
        # 清理临时目录
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="智驾大模型训练性能调优 — Skill 一键导出")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="输出 zip 文件路径（默认: training_perf_tuning_skills_YYYYMMDD.zip）"
    )
    parser.add_argument(
        "--skill-dir", "-d",
        default=None,
        help="Skill 根目录（默认: 当前脚本所在的 skill/ 目录）"
    )
    args = parser.parse_args()

    # 确定 Skill 目录
    if args.skill_dir:
        skill_dir = args.skill_dir
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        skill_dir = os.path.dirname(os.path.dirname(script_dir))  # scripts/ -> 00 总控/ -> skill/

    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        date_str = datetime.now().strftime("%Y%m%d")
        output_path = f"training_perf_tuning_skills_{date_str}.zip"

    print(f"智驾大模型训练性能调优 — Skill 一键导出")
    print(f"{'='*60}")
    print(f"  Skill 目录: {skill_dir}")
    print(f"  输出文件:   {output_path}")
    print()

    export_skills(skill_dir, output_path)


if __name__ == "__main__":
    main()
