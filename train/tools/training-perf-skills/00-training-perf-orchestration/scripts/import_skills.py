#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智驾大模型训练性能调优 — Skill 一键导入工具

从 zip 文件中导入全部 Skill 到目标目录。

用法:
  python import_skills.py --zip <zip_file> [--target <target_dir>]

示例:
  python import_skills.py --zip ./training_perf_tuning_skills.zip
  python import_skills.py --zip ./training_perf_tuning_skills.zip --target /path/to/project/skill/
"""

import argparse
import os
import sys
import zipfile
import shutil
import tempfile


def import_skills(zip_path, target_dir):
    """从 zip 文件导入 Skill 到目标目录"""

    if not os.path.isfile(zip_path):
        print(f"ERROR: zip 文件不存在: {zip_path}")
        sys.exit(1)

    if not zipfile.is_zipfile(zip_path):
        print(f"ERROR: 不是有效的 zip 文件: {zip_path}")
        sys.exit(1)

    # 创建目标目录
    os.makedirs(target_dir, exist_ok=True)

    # 先解压到临时目录检查结构
    tmp_dir = tempfile.mkdtemp(prefix="skills_import_")

    try:
        print(f"  解压检查中...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(tmp_dir)

        # 查找 Skill 根目录（可能有一层包裹目录）
        contents = os.listdir(tmp_dir)
        if len(contents) == 1 and os.path.isdir(os.path.join(tmp_dir, contents[0])):
            skill_root = os.path.join(tmp_dir, contents[0])
        else:
            skill_root = tmp_dir

        # 列出要导入的 Skill
        skill_dirs = [d for d in os.listdir(skill_root)
                      if os.path.isdir(os.path.join(skill_root, d)) and d.startswith(("00", "01", "02", "03", "04", "05", "06", "07"))]
        skill_dirs.sort()

        if not skill_dirs:
            print("ERROR: zip 中未找到 Skill 目录（期望以 00-07 开头的目录）")
            sys.exit(1)

        print(f"\n  发现 {len(skill_dirs)} 个 Skill:")
        for sd in skill_dirs:
            print(f"    - {sd}")

        # 检查目标目录是否已有同名 Skill
        existing = []
        for sd in skill_dirs:
            target_path = os.path.join(target_dir, sd)
            if os.path.exists(target_path):
                existing.append(sd)

        if existing:
            print(f"\n  WARNING: 目标目录已存在以下 Skill:")
            for e in existing:
                print(f"    - {e}")
            print(f"  将覆盖已有文件。")

        # 执行导入
        print(f"\n  导入中...")
        total_files = 0
        for sd in skill_dirs:
            src = os.path.join(skill_root, sd)
            dst = os.path.join(target_dir, sd)

            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

            # 统计文件数
            for root, dirs, files in os.walk(dst):
                total_files += len(files)
            print(f"    [OK] {sd}/")

        print(f"\n{'='*60}")
        print(f"  导入完成!")
        print(f"  Skill 数量: {len(skill_dirs)}")
        print(f"  文件总数:   {total_files}")
        print(f"  目标目录:   {target_dir}")
        print(f"{'='*60}")
        print(f"\n  使用方式:")
        print(f"  1. 全流程调优: 在对话中输入 '帮我做全流程训练性能调优'")
        print(f"  2. 单项优化:   在对话中输入具体需求，如 '帮我做 CPU 绑核优化'")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="智驾大模型训练性能调优 — Skill 一键导入")
    parser.add_argument(
        "--zip", "-z",
        required=True,
        help="输入 zip 文件路径"
    )
    parser.add_argument(
        "--target", "-t",
        default=None,
        help="目标 Skill 目录（默认: 当前目录下的 skill/）"
    )
    args = parser.parse_args()

    # 确定目标目录
    if args.target:
        target_dir = args.target
    else:
        target_dir = os.path.join(os.getcwd(), "skill")

    print(f"智驾大模型训练性能调优 — Skill 一键导入")
    print(f"{'='*60}")
    print(f"  zip 文件:   {args.zip}")
    print(f"  目标目录:   {target_dir}")
    print()

    import_skills(args.zip, target_dir)


if __name__ == "__main__":
    main()
