#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
func_diff_core.py - Python 函数差异检测工具核心模块

提供以下核心功能：
    - 读取 Python 文件并解析为 AST 语法树
    - 提取顶层函数和类方法的完整代码
    - 计算代码项的统计信息（总数、通过、失败）
    - 检测新增、删除、修改的函数和方法
    - 写入日志消息（支持自动创建日志目录）
    - 辅助工具：提取导入语句、代码度量等

本模块不包含配置加载、任务调度、文件备份和终端输出等高层逻辑，
这些功能由 func_diff_runner.py 实现。

"""

import ast
import sys
import os
import json
import traceback
import shutil
import re
from datetime import datetime
from difflib import unified_diff
from typing import Dict, List, Tuple, Optional, Any, Union, TypeAlias

# ==============
# 类型别名 (提高代码可读性)
# ==============
FunctionDict: TypeAlias = Dict[str, str]            # 函数名 -> 函数源码
ClassDict: TypeAlias = Dict[str, FunctionDict]      # 类名 -> {方法名: 方法源码}
ParseResult: TypeAlias = Dict[str, Union[FunctionDict, ClassDict]]  # parse_file 返回类型

# ==============
# 模块元信息
# ==============
__version__ = "1.0.0"
__author__ = "CodeDiff Team"
__license__ = "Proprietary"

# ==============
# 自定义异常
# ==============
class PyFuncDiffError(Exception):
    """函数差异检测工具的基础异常类"""
    pass

class FileParseError(PyFuncDiffError):
    """文件解析失败时抛出的异常"""
    pass

class ConfigurationError(PyFuncDiffError):
    """配置文件错误时抛出的异常"""
    pass

# ==============
# 全局配置（核心模块独立使用）
# ==============
LOG_FILE = "./logs/pyfuncdiff.log"          # 日志文件路径，由 log_message 使用


def log_message(msg: str) -> None:
    """
    写入日志文件，自动创建目录，添加日期时间前缀

    参数:
        msg (str): 要写入的日志消息内容

    异常:
        捕获所有异常并在控制台打印错误信息（不影响主流程）

    说明:
        日志文件路径由全局变量 LOG_FILE 指定，若目录不存在则自动创建。
        每条日志格式为：[YYYY-MM-DD HH:MM:SS.mmm]消息内容

    示例:
        log_message("任务执行成功")
    """
    try:
        # 确保日志目录存在
        log_dir = os.path.dirname(LOG_FILE)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        # 生成毫秒级时间戳
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_content = f"[{time_str}]{msg}"
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{log_content}\n")
    except Exception as e:
        error_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{error_time}] 日志写入失败：{e}")


def get_source_lines(file_path: str) -> Optional[List[str]]:
    """
    读取文件所有行，兼容 UTF-8/GBK 编码

    参数:
        file_path (str): 要读取的文件完整路径

    返回:
        Optional[List[str]]: 文件行列表，读取失败返回 None

    说明:
        依次尝试 utf-8 和 gbk 编码，若均失败则返回 None。
        遇到其他异常（如文件不存在）也会返回 None 并打印错误。
    """
    encodings = ["utf-8", "gbk"]
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.readlines()
        except UnicodeDecodeError:
            continue  # 编码不匹配，尝试下一种
        except Exception as e:
            print(f"无法读取文件{file_path}：{e}")
            return None
    print(f"无法读取文件{file_path}（编码错误）")
    return None


def get_code(node: ast.AST, lines: List[str]) -> Optional[str]:
    """
    从 AST 节点提取完整代码，修复行号截断问题

    参数:
        node (ast.AST): AST 语法树节点（必须具有 lineno 和 end_lineno 属性）
        lines (List[str]): 文件原始行列表

    返回:
        Optional[str]: 提取的代码字符串，失败返回 None

    说明:
        使用 node.lineno 和 node.end_lineno 准确定位代码范围。
        若 end_lineno 不存在（旧版 Python 可能没有），则使用 lineno。
    """
    try:
        start = node.lineno - 1
        end = getattr(node, 'end_lineno', node.lineno)
        # 防止索引越界
        if end > len(lines):
            end = len(lines)
        return ''.join(lines[start:end])
    except Exception as e:
        print(f"提取代码失败：{e}")
        return None


def attach_parent(tree: ast.AST) -> ast.AST:
    """
    为 AST 树中所有节点附加父节点引用

    参数:
        tree (ast.AST): AST 语法树根节点

    返回:
        ast.AST: 已附加父节点引用的语法树（原地修改并返回）

    说明:
        添加 .parent 属性后，可以从子节点反向查找父节点，
        用于判断一个 FunctionDef 是顶层函数还是类方法。
    """
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node
    return tree


def parse_file(file_path: str) -> Optional[ParseResult]:
    """
    解析 Python 文件，提取顶层函数和类方法

    参数:
        file_path (str): Python 文件完整路径

    返回:
        Optional[ParseResult]: 解析结果字典，结构如下：
            {
                "functions": {函数名: 函数完整代码},
                "classes": {类名: {方法名: 方法完整代码}}
            }
            解析失败返回 None

    说明:
        仅提取顶层函数（不在类中的函数）和类中的方法。
        方法包括类的所有函数定义，但不包括嵌套函数。
    """
    lines = get_source_lines(file_path)
    if not lines:
        return None
    try:
        tree = ast.parse(''.join(lines))
        tree = attach_parent(tree)
        functions = {}
        classes = {}

        # 遍历所有节点，提取顶层函数和类方法
        for node in ast.walk(tree):
            # 顶层函数：FunctionDef 且父节点不是 ClassDef
            if isinstance(node, ast.FunctionDef):
                if not isinstance(getattr(node, 'parent', None), ast.ClassDef):
                    func_code = get_code(node, lines)
                    if func_code:
                        functions[node.name] = func_code
            # 类定义：提取其中的所有方法
            elif isinstance(node, ast.ClassDef):
                methods = {}
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        method_code = get_code(item, lines)
                        if method_code:
                            methods[item.name] = method_code
                classes[node.name] = methods

        return {"functions": functions, "classes": classes}
    except Exception as e:
        print(f"解析文件失败{file_path}:{e}")
        traceback.print_exc()
        return None


def replace_env_var(path: str) -> str:
    """
    替换路径中的环境变量

    支持格式：
        - ${VAR_NAME}
        - $VAR_NAME

    参数:
        path (str): 包含环境变量的路径字符串

    返回:
        str: 替换后的路径，环境变量不存在则保留原样

    说明:
        使用正则表达式匹配 ${VAR} 或 $VAR，变量名需由字母、数字、下划线组成。
    """
    def repl(match):
        var = match.group(1) or match.group(2)
        return os.environ.get(var, match.group(0))
    return re.sub(r'\$\{(\w+)\}|\$(\w+)', repl, path)


def calculate_statistics(
    data1: ParseResult,
    data2: ParseResult,
    task: Dict[str, Any]
) -> Tuple[int, int, int]:
    """
    计算任务的代码项统计信息（总数、通过数、失败数）

    参数:
        data1 (ParseResult): 基线文件解析结果（来自 parse_file）
        data2 (ParseResult): 当前文件解析结果
        task (Dict[str, Any]): 任务配置，可包含 "functions" 和 "classes" 过滤项

    返回:
        Tuple[int, int, int]: (总项数，通过数，失败数)

    说明:
        通过的定义：函数/方法在基线和新版本中都存在且代码完全相同。
        失败的定义：函数/方法被删除、新增或代码发生变更。
        若任务配置中指定了 functions 或 classes 列表，则只统计这些项。
    """
    total_items = 0
    passed_items = 0
    failed_items = 0

    # 统计顶层函数
    target_funcs = task.get("functions", None)
    if target_funcs is None:
        # 未指定则取基线和当前版本的并集
        target_funcs = set(data1["functions"].keys()) | set(data2["functions"].keys())
    else:
        target_funcs = set(target_funcs)

    total_items += len(target_funcs)
    for name in target_funcs:
        in_old = name in data1["functions"]
        in_new = name in data2["functions"]
        if in_old and not in_new:
            failed_items += 1          # 删除
        elif in_new and not in_old:
            failed_items += 1          # 新增
        elif in_new and in_old:
            if data1["functions"][name] == data2["functions"][name]:
                passed_items += 1      # 相同
            else:
                failed_items += 1      # 修改

    # 统计类方法
    target_classes = task.get("classes", {})
    for cls_name, methods in target_classes.items():
        cls1 = data1["classes"].get(cls_name, {})
        cls2 = data2["classes"].get(cls_name, {})

        # 确定需要检测的方法名集合
        if methods is None:
            method_names = set(cls1.keys()) | set(cls2.keys())
        else:
            method_names = set(methods)

        total_items += len(method_names)
        for method in method_names:
            in_old = method in cls1
            in_new = method in cls2
            if in_old and not in_new:
                failed_items += 1
            elif in_new and not in_old:
                failed_items += 1
            elif in_new and in_old:
                if cls1[method] == cls2[method]:
                    passed_items += 1
                else:
                    failed_items += 1

    return total_items, passed_items, failed_items


def detect_changes(
    data1: ParseResult,
    data2: ParseResult,
    task: Dict[str, Any]
) -> Tuple[List[str], List[str], List[str]]:
    """
    检测函数和方法的变动情况（新增、删除、修改）

    参数:
        data1 (ParseResult): 基线文件解析结果
        data2 (ParseResult): 当前文件解析结果
        task (Dict[str, Any]): 任务配置

    返回:
        Tuple[List[str], List[str], List[str]]: (新增列表，删除列表，修改列表)

    说明:
        返回的列表元素为字符串标识，例如：
            "函数 foo"
            "类 MyClass.method"
        若某类在基线和当前版本中均未定义，会打印警告并跳过该类。
    """
    added, removed, modified = [], [], []

    # 检测顶层函数变动
    target_funcs = task.get("functions", None)
    if target_funcs is None:
        target_funcs = set(data1["functions"].keys()) | set(data2["functions"].keys())
    else:
        target_funcs = set(target_funcs)

    for name in target_funcs:
        in_old = name in data1["functions"]
        in_new = name in data2["functions"]
        if in_old and not in_new:
            removed.append(f"函数{name}")
        elif in_new and not in_old:
            added.append(f"函数{name}")
        elif in_new and in_old and data1["functions"][name] != data2["functions"][name]:
            modified.append(f"函数{name}")

    # 检测类方法变动
    target_classes = task.get("classes", {})
    for cls_name, methods in target_classes.items():
        cls1 = data1["classes"].get(cls_name)
        cls2 = data2["classes"].get(cls_name)

        if cls1 is None and cls2 is None:
            warn_msg = f"警告 跳过：类 '{cls_name}' 在基线和当前版本中均未定义"
            print(warn_msg)
            log_message(warn_msg)   # 记录到日志文件
            continue

        # 确定需要检测的方法名集合
        if methods is None:
            method_names = set()
            if cls1:
                method_names |= set(cls1.keys())
            if cls2:
                method_names |= set(cls2.keys())
        else:
            method_names = set(methods)

        for method in method_names:
            in_old = method in cls1 if cls1 is not None else False
            in_new = method in cls2 if cls2 is not None else False
            full_name = f"类 {cls_name}.{method}"

            if in_old and not in_new:
                removed.append(full_name)
            elif in_new and not in_old:
                added.append(full_name)
            elif in_old and in_new:
                if cls1[method] != cls2[method]:
                    modified.append(full_name)

    return added, removed, modified

def extract_function_line_range(node: ast.FunctionDef) -> Tuple[int, int]:
    """
    提取函数或方法的起始行号和结束行号

    参数:
        node (ast.FunctionDef): AST 函数定义节点

    返回:
        Tuple[int, int]: (起始行号, 结束行号)
    """
    start = node.lineno
    end = getattr(node, 'end_lineno', start)
    return start, end
