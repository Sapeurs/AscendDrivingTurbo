#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
func_diff_runner.py - Python 函数差异检测工具执行器

功能：
    - 读取 JSON 配置文件，解析任务列表
    - 对每个任务执行差异检测（调用 core 模块）
    - 输出详细变动报告（终端打印 + 文件备份）
    - 生成 CHANGES.md 记录变动摘要

使用方式：
    python func_diff_runner.py [配置文件路径]

依赖：
    本文件需要同目录下的 func_diff_core.py 模块。
"""

import os
import sys
import json
import shutil
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

# 导入核心模块的函数
from func_diff_core import (
    log_message,
    parse_file,
    replace_env_var,
    calculate_statistics,
    detect_changes
)

# ==============
# 全局配置（运行环境相关）
# ==============
DEFAULT_CONFIG = "./config.json"          # 默认配置文件路径
CURRENT_BASE = "/path/to/current"         # 当前版本代码根目录前缀（可通过环境变量覆盖）


def load_config(config_path: str) -> Optional[Dict[str, Any]]:
    """
    加载并解析 JSON 配置文件

    参数:
        config_path (str): 配置文件完整路径

    返回:
        Optional[Dict[str, Any]]: 解析后的配置字典，失败返回 None

    说明:
        配置文件格式示例：
        {
            "output_dir": "./changes",
            "tasks": [
                {
                    "name": "任务1",
                    "baseline": "path/to/base.py",
                    "current": "path/to/current.py",
                    "functions": ["func1", "func2"],
                    "classes": {"MyClass": ["method1"]}
                }
            ]
        }
    """
    if not os.path.exists(config_path):
        error_msg = f"配置文件不存在：{config_path}"
        print(error_msg)
        log_message(error_msg)
        return None

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
            log_message(str(config))   # 记录配置内容到日志
            return config
    except json.JSONDecodeError as e:
        error_msg = f"配置文件格式错误（JSON 解析失败）：{e}"
        print(error_msg)
        log_message(error_msg)
        return None
    except Exception as e:
        error_msg = f"配置文件读取错误：{e}"
        print(error_msg)
        log_message(error_msg)
        return None


def resolve_task_paths(
    task: Dict[str, Any],
    config_dir: str
) -> Optional[Tuple[str, str]]:
    """
    解析任务配置中的基线和当前文件路径

    路径规则：
        - 绝对路径：直接使用
        - 相对路径：基线基于配置目录，当前基于 CURRENT_BASE
        - 支持环境变量：如 ${HOME}/file.py 或 $HOME/file.py

    参数:
        task (Dict[str, Any]): 任务配置字典，必须包含 "baseline" 和 "current" 字段
        config_dir (str): 配置文件所在目录

    返回:
        Optional[Tuple[str, str]]: (基线路径，当前路径) 元组，失败返回 None
    """
    try:
        baseline_rel = task.get("baseline", "")
        current_rel_raw = task.get("current", "")
        current_rel = replace_env_var(current_rel_raw)   # 替换环境变量

        # 处理基线路径
        if os.path.isabs(baseline_rel):
            baseline_path = baseline_rel
        else:
            baseline_path = os.path.abspath(os.path.join(config_dir, baseline_rel))

        # 处理当前路径
        if os.path.isabs(current_rel):
            current_path = current_rel
        else:
            current_path = os.path.abspath(os.path.join(CURRENT_BASE, current_rel))

        return baseline_path, current_path

    except Exception as e:
        task_name = task.get("name", "未命名任务")
        error_msg = f"任务 [{task_name}] 路径解析失败：{e}"
        print(error_msg)
        log_message(error_msg)
        return None


def copy_changed_files(
    file_path: str,
    task_name: str,
    output_dir: str,
    added: List[str],
    removed: List[str],
    modified: List[str],
    file_type: str = "baseline"
) -> Optional[str]:
    """
    将有变动的文件复制到输出目录，并生成变动记录文件

    参数:
        file_path (str): 源文件完整路径
        task_name (str): 任务名称，用于创建子目录
        output_dir (str): 输出根目录
        added (List[str]): 新增项目列表
        removed (List[str]): 删除项目列表
        modified (List[str]): 修改项目列表
        file_type (str): 文件类型标识，默认"baseline"，可选"current"

    返回:
        Optional[str]: 复制后的文件路径，失败返回 None

    说明:
        复制后的文件名格式：原文件名_类型[时间戳].扩展名
        并在任务子目录下生成/追加 CHANGES.md 文件记录变动摘要。
    """
    try:
        # 清理任务名，避免非法字符
        safe_task_name = ''.join(c for c in task_name if c.isalnum() or c in (' ', '_', '-')).rstrip()
        task_output_dir = os.path.join(output_dir, safe_task_name)
        os.makedirs(task_output_dir, exist_ok=True)

        source_filename = os.path.basename(file_path)
        name, ext = os.path.splitext(source_filename)
        base_filename = f"{name}_{file_type}{ext}"
        dest_filepath = os.path.join(task_output_dir, base_filename)

        # 若目标文件已存在，添加时间戳避免覆盖
        if os.path.exists(dest_filepath):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_filename = f"{name}_{file_type}_{timestamp}{ext}"
            dest_filepath = os.path.join(task_output_dir, new_filename)

        shutil.copy2(file_path, dest_filepath)

        # 追加变动记录到 CHANGES.md
        changes_file = os.path.join(task_output_dir, "CHANGES.md")
        with open(changes_file, 'a', encoding='utf-8') as f:
            f.write(f"# 变动记录 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"源文件：{file_path}\n")
            f.write(f"复制到：{dest_filepath}\n\n")

            if removed:
                f.write("## 删除的项目\n")
                for item in removed:
                    f.write(f"- {item}\n")
                f.write("\n")

            if added:
                f.write("## 新增的项目\n")
                for item in added:
                    f.write(f"- {item}\n")
                f.write("\n")

            if modified:
                f.write("## 修改的项目\n")
                for item in modified:
                    f.write(f"- {item}\n")
                f.write("\n")

            f.write("---\n\n")

        return dest_filepath

    except Exception as e:
        error_msg = f"复制变动文件失败：{e}"
        print(f"警告 {error_msg}")
        log_message(f"警告 [{task_name}] {error_msg}")
        return None


def output_change_details(
    task_name: str,
    data1: Dict[str, Any],
    data2: Dict[str, Any],
    added: List[str],
    removed: List[str],
    modified: List[str]
) -> None:
    """
    输出变动的详细代码内容到终端

    输出格式：
        - 新增：显示完整新代码，每行前加 "│ +"
        - 删除：显示完整旧代码，每行前加 "│ -"
        - 修改：显示 unified diff 差异，每行前加 "│ "

    参数:
        task_name (str): 任务名称
        data1 (Dict[str, Any]): 基线文件解析结果
        data2 (Dict[str, Any]): 当前文件解析结果
        added (List[str]): 新增项目列表
        removed (List[str]): 删除项目列表
        modified (List[str]): 修改项目列表
    """
    # 输出新增
    for item in added:
        if item.startswith("函数 "):
            name = item[3:]
            print(f"   新增 函数：{name}")
            print(f"   " + "─" * 40)
            for line in data2["functions"][name].splitlines():
                print(f"   │ +{line}")
            print(f"   " + "─" * 40)
        elif item.startswith("类 "):
            parts = item[2:].split(".", 1)
            if len(parts) != 2:
                print(f"   错误 无法解析类方法：{item}")
                continue
            cls, method = parts
            code = data2["classes"].get(cls, {}).get(method, "")
            print(f"   新增 方法：{cls}.{method}")
            print(f"   " + "─" * 40)
            for line in code.splitlines():
                print(f"   │ +{line}")
            print(f"   " + "─" * 40)

    # 输出删除
    for item in removed:
        if item.startswith("函数 "):
            name = item[3:]
            print(f"   删除 函数：{name}")
            print(f"   " + "─" * 40)
            for line in data1["functions"][name].splitlines():
                print(f"   │ -{line}")
            print(f"   " + "─" * 40)
        elif item.startswith("类 "):
            parts = item[2:].split(".", 1)
            if len(parts) != 2:
                print(f"   错误 无法解析类方法：{item}")
                continue
            cls, method = parts
            code = data1["classes"].get(cls, {}).get(method, "")
            print(f"   删除 方法：{cls}.{method}")
            print(f"   " + "─" * 40)
            for line in code.splitlines():
                print(f"   │ -{line}")
            print(f"   " + "─" * 40)

    # 输出修改（使用 unified diff）
    for item in modified:
        if item.startswith("函数 "):
            name = item[3:]
            print(f"   修改 函数：{name}")
            try:
                from difflib import unified_diff
                diff = unified_diff(
                    data1["functions"][name].splitlines(keepends=True),
                    data2["functions"][name].splitlines(keepends=True),
                    fromfile=f"{name} (旧)",
                    tofile=f"{name} (新)",
                    lineterm=""
                )
                print(f"   " + "─" * 40)
                for line in diff:
                    print(f"   │ {line.rstrip()}")
                print(f"   " + "─" * 40)
            except Exception as e:
                print(f"   错误 生成 diff 失败：{e}")
        elif item.startswith("类 "):
            parts = item[2:].split(".", 1)
            if len(parts) != 2:
                print(f"   错误 无法解析类方法：{item}")
                continue
            cls, method = parts
            print(f"   修改 方法：{cls}.{method}")
            try:
                from difflib import unified_diff
                c1 = data1["classes"].get(cls, {}).get(method, "")
                c2 = data2["classes"].get(cls, {}).get(method, "")
                diff = unified_diff(
                    c1.splitlines(keepends=True),
                    c2.splitlines(keepends=True),
                    fromfile=f"{cls}.{method} (旧)",
                    tofile=f"{cls}.{method} (新)",
                    lineterm=""
                )
                print(f"   " + "─" * 40)
                for line in diff:
                    print(f"   │ {line.rstrip()}")
                print(f"   " + "─" * 40)
            except Exception as e:
                print(f"   错误 生成 diff 失败：{e}")


def run_task(
    task: Dict[str, Any],
    config_dir: str,
    output_dir: str
) -> Optional[Dict[str, Any]]:
    """
    执行单个检测任务

    执行流程：
        1. 解析文件路径（基线 + 当前）
        2. 检查两个文件是否存在
        3. 解析两个文件的 AST 并提取代码项
        4. 计算统计信息（总数、通过、失败）

    参数:
        task (Dict[str, Any]): 任务配置字典
        config_dir (str): 配置文件所在目录
        output_dir (str): 输出目录（目前仅用于记录，实际复制在 output_task_result 中）

    返回:
        Optional[Dict[str, Any]]: 任务结果字典，包含解析数据和统计信息，失败返回 None
    """
    task_name = task.get("name", "未命名任务")

    # 解析路径
    paths = resolve_task_paths(task, config_dir)
    if not paths:
        return None

    baseline_path, current_path = paths

    # 检查文件是否存在
    if not os.path.exists(baseline_path):
        error_msg = f"跳过 基线文件不存在：{baseline_path}"
        print(error_msg)
        log_message(error_msg)
        return None

    if not os.path.exists(current_path):
        error_msg = f"跳过 当前文件不存在：{current_path}"
        print(error_msg)
        log_message(error_msg)
        return None

    # 解析文件
    data1 = parse_file(baseline_path)
    data2 = parse_file(current_path)
    if not data1 or not data2:
        error_msg = "跳过 文件解析失败"
        print(error_msg)
        log_message(error_msg)
        return None

    # 计算统计
    total_items, passed_items, failed_items = calculate_statistics(data1, data2, task)

    return {
        "task": task,
        "data1": data1,
        "data2": data2,
        "total": total_items,
        "passed": passed_items,
        "failed": failed_items,
        "baseline_path": baseline_path
    }


def output_task_result(
    item: Dict[str, Any],
    output_dir: str,
    config_dir: str
) -> bool:
    """
    输出任务检测结果并备份变动文件

    参数:
        item (Dict[str, Any]): run_task 返回的任务结果字典
        output_dir (str): 输出目录
        config_dir (str): 配置文件所在目录

    返回:
        bool: 是否有变动（True=有变动，False=无变动）
    """
    task = item["task"]
    data1 = item["data1"]
    data2 = item["data2"]
    task_name = task.get("name", "未命名任务")

    print(f"\n 任务：{task_name}")
    print(f"检测统计：{item['total']}项，通过：{item['passed']}项，未通过:{item['failed']}项")

    # 检测变动
    added, removed, modified = detect_changes(data1, data2, task)

    # 无变动直接返回
    if not added and not removed and not modified:
        print(f"   状态 无变动")
        log_message(f"[{task_name}] 无变动")
        return False

    # 备份基线文件
    baseline_path = item.get("baseline_path", "")
    copied_file = copy_changed_files(baseline_path, task_name, output_dir, added, removed, modified, file_type="baseline")
    if copied_file:
        print(f"文件 已复制基线文件到：{copied_file}")

    # 备份当前文件
    copied_current = copy_changed_files(
        baseline_path, task_name, output_dir, added, removed, modified, file_type="current"
    )
    if copied_current:
        print(f"文件 已复制当前文件到：{copied_current}")

    # 输出变动摘要
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    changes = []
    if removed:
        changes.append(f"删除：{', '.join(removed)}")
    if added:
        changes.append(f"新增：{', '.join(added)}")
    if modified:
        changes.append(f"修改：{', '.join(modified)}")
    summary = f"[{task_name}] 变动检测 [{time_str}] -> {'; '.join(changes)}"
    print(f"   {summary}")
    log_message(summary)

    # 输出详细变动代码
    output_change_details(task_name, data1, data2, added, removed, modified)

    return True


def main() -> None:
    """
    主函数：协调执行所有检测任务

    执行流程：
        1. 确定配置文件路径（命令行参数或默认）
        2. 加载并解析配置
        3. 创建输出目录
        4. 遍历执行所有任务
        5. 输出统计汇总
        6. 输出详细变动报告

    退出码：
        0 - 所有任务无变动
        1 - 存在变动
    """
    # 确定配置文件路径
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
        if not os.path.isabs(config_path):
            config_path = os.path.abspath(config_path)
    else:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_CONFIG)

    # 加载配置
    config = load_config(config_path)
    if not config:
        return

    # 获取输出目录
    output_dir = config.get("output_dir", "./changes")
    if not os.path.isabs(output_dir):
        config_dir = os.path.dirname(config_path)
        output_dir = os.path.abspath(os.path.join(config_dir, output_dir))

    os.makedirs(output_dir, exist_ok=True)

    # 获取任务列表
    tasks = config.get("tasks", [])
    if not tasks:
        warn_msg = "警告 配置文件中未定义任何任务"
        print(warn_msg)
        log_message(warn_msg)
        return

    # 执行所有任务
    config_dir = os.path.dirname(config_path)
    parsed_tasks = []

    for task in tasks:
        result = run_task(task, config_dir, output_dir)
        if result:
            parsed_tasks.append(result)

    # 输出总统计
    total_items_all = sum(t["total"] for t in parsed_tasks)
    passed_items_all = sum(t["passed"] for t in parsed_tasks)
    failed_items_all = sum(t["failed"] for t in parsed_tasks)

    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    print(f"\n[{start_time}] 开始执行{len(parsed_tasks)}个监控任务")
    print(f"检测统计：{total_items_all}项，通过：{passed_items_all}项，未通过:{failed_items_all}项")
    print("=" * 50)
    log_message(f"执行{len(parsed_tasks)}个任务 | 总项数：{total_items_all}项 | 通过：{passed_items_all}项 | 未通过:{failed_items_all}项")

    # 输出详细结果
    any_change = False
    for item in parsed_tasks:
        has_change = output_task_result(item, output_dir, config_dir)
        if has_change:
            any_change = True

    # 执行完成
    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n" + "=" * 50)
    print(f"[{end_time}] 任务执行完成")
    log_message("任务执行完成")

    # 退出码：有变动返回 1，无变动返回 0
    sys.exit(1 if any_change else 0)


if __name__ == "__main__":
    main()