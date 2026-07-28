#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
ascend_env_core.py - 昇腾 NPU 训练环境变量优化工具核心模块

提供以下核心功能：
    - 昇腾训练环境变量的元数据登记（名称、默认值、取值范围、分类、说明）
    - 面向不同训练场景的预设配置（标准训练/性能调优/通信压测/单卡推理/调试）
    - 环境变量健康检查（取值范围、枚举值、格式校验、互斥/依赖关系）
    - 环境变量诊断（对比"配置预期值"与"实际生效值"，输出差异报告）
    - 生成可被 source 的环境变量脚本

本模块不包含命令行参数解析与终端交互逻辑，这些功能由
ascend_env_runner.py 实现。本模块仅依赖 Python 标准库，可在无 NPU
环境下安全运行（诊断时自动降级为仅展示未设置项）。

痛点背景：
    1. 环境变量在 dist_train.sh / train.sh / swin_inference.sh / run_hccl_stress.sh
       等多个脚本中分散硬编码，同一变量取值不一致（如 ACLNN_CACHE_LIMIT
       在 dist_train.sh 为 100000，在 QCNet 脚本为 500000）。
    2. 不同场景（训练/压测/推理/调试）所需变量组合不同，缺乏统一预设。
    3. 环境变量设置后无校验机制，无法确认是否真正生效，多节点配置
       不一致时难以排查。
    4. 训练出现 OOM/通信超时时，无法快速 dump 出全部关键变量的实际值。
"""

import os
import re
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union, TypeAlias

# ==============
# 类型别名 (提高代码可读性)
# ==============
EnvMeta: TypeAlias = Dict[str, Any]            # 单个环境变量元数据
EnvRegistry: TypeAlias = Dict[str, EnvMeta]    # 环境变量名 -> 元数据
SceneProfile: TypeAlias = Dict[str, Any]       # 场景预设配置

# ==============
# 模块元信息
# ==============
__version__ = "1.0.0"
__author__ = "AscendDrivingTurbo Team"
__license__ = "Proprietary"

# ==============
# 自定义异常
# ==============
class AscendEnvError(Exception):
    """昇腾环境变量工具的基础异常类"""
    pass


class ProfileNotFoundError(AscendEnvError):
    """场景预设不存在时抛出的异常"""
    pass


# ==============
# 全局配置
# ==============
LOG_FILE = "./logs/ascend_env.log"   # 日志文件路径

# 诊断状态枚举（对应报告中的符号）
STATE_OK = "ok"                  # 配置正确
STATE_WARN = "warn"              # 配置可优化
STATE_ERROR = "error"            # 配置错误（超范围/格式错误）
STATE_UNSET = "unset"            # 未设置（使用默认值）
STATE_INFO = "info"              # 仅信息展示

# 状态符号（终端友好，避免 emoji 在部分终端乱码）
STATE_SYMBOL = {
    STATE_OK: "[OK]    ",
    STATE_WARN: "[WARN]  ",
    STATE_ERROR: "[ERROR] ",
    STATE_UNSET: "[UNSET] ",
    STATE_INFO: "[INFO]  ",
}


def log_message(msg: str) -> None:
    """
    写入日志文件，自动创建目录，添加日期时间前缀

    参数:
        msg (str): 要写入的日志消息内容

    说明:
        日志文件路径由全局变量 LOG_FILE 指定，若目录不存在则自动创建。
        每条日志格式为：[YYYY-MM-DD HH:MM:SS.mmm]消息内容
    """
    try:
        log_dir = os.path.dirname(LOG_FILE)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{time_str}]{msg}\n")
    except Exception as e:
        print(f"日志写入失败：{e}")


# ==============
# 环境变量分类
# ==============
CAT_PERF = "performance"      # 性能优化
CAT_MEM = "memory"            # 内存管理
CAT_HCCL = "hccl"             # HCCL 通信
CAT_RDMA = "rdma"             # RDMA 通信
CAT_DEVICE = "device"         # 设备控制
CAT_DIST = "distributed"      # 分布式基础


# ==============
# 环境变量元数据登记表
# ==============
ENV_REGISTRY: EnvRegistry = {
    # ---- 性能优化类 ----
    "ACLNN_CACHE_LIMIT": {
        "category": CAT_PERF,
        "default": "10000",
        "value_range": (1, 10000000),
        "value_type": "int",
        "description": "ACLNN 算子缓存上限，减少重复编译开销",
        "note": "端到端模型算子种类多时建议调大；QCNet 等计算密集型可用 500000",
        "scenes": ["train", "perf", "inference"],
    },
    "ASCEND_ENHANCE_ENABLE": {
        "category": CAT_PERF,
        "default": "0",
        "allowed_values": ["0", "1"],
        "value_type": "int",
        "description": "启用昇腾硬件增强功能，充分利用 NPU 特性",
        "note": "1=启用；启用后可获得额外性能增益，需 CANN 8.0+ 支持",
        "scenes": ["train", "perf"],
    },
    "TASK_QUEUE_ENABLE": {
        "category": CAT_PERF,
        "default": "0",
        "allowed_values": ["0", "1", "2"],
        "value_type": "int",
        "description": "任务队列优化，提升算子调度效率",
        "note": "0=关闭 1=开启 2=流水优化(推荐，减少 kernel launch 开销)",
        "scenes": ["train", "perf"],
    },
    "CPU_AFFINITY_CONF": {
        "category": CAT_PERF,
        "default": "0",
        "allowed_values": ["0", "1", "2"],
        "value_type": "int",
        "description": "CPU 绑核配置，降低 CPU-NPU 调度抖动",
        "note": "0=关闭 1=粗粒度绑核 2=细粒度绑核",
        "scenes": ["perf"],
    },
    "LD_PRELOAD": {
        "category": CAT_PERF,
        "default": "",
        "value_type": "path",
        "description": "预加载内存分配库（如 tcmalloc），加速多线程内存分配",
        "note": "需确认库文件存在，否则可能导致进程启动失败",
        "scenes": ["perf", "train"],
    },

    # ---- 内存管理类 ----
    "PYTORCH_NPU_ALLOC_CONF": {
        "category": CAT_MEM,
        "default": "",
        "required_format": r"^expandable_segments:(True|False)(,.*)?$",
        "value_type": "string",
        "description": "PyTorch NPU 显存分配策略",
        "note": "推荐 expandable_segments:True，减少显存碎片，缓解 OOM",
        "scenes": ["train", "perf", "inference"],
    },
    "MULTI_STREAM_MEMORY_REUSE": {
        "category": CAT_MEM,
        "default": "0",
        "allowed_values": ["0", "1"],
        "value_type": "int",
        "description": "多流内存复用，降低显存占用峰值",
        "note": "1=启用；适合多任务并发训练场景",
        "scenes": ["train", "perf"],
    },

    # ---- HCCL 通信类 ----
    "HCCL_EXEC_TIMEOUT": {
        "category": CAT_HCCL,
        "default": "1800",
        "value_range": (0, 2147483647),
        "value_type": "int",
        "description": "HCCL 集合通信执行超时时间（秒）",
        "note": "0=禁用超时；长时间训练建议 7200；压测场景可设 0",
        "scenes": ["train", "perf", "bench"],
    },
    "HCCL_CONNECT_TIMEOUT": {
        "category": CAT_HCCL,
        "default": "1800",
        "value_range": (1, 2147483647),
        "value_type": "int",
        "description": "HCCL 集合通信建链超时时间（秒）",
        "note": "大规模集群启动慢时建议 7200，应对建链延迟",
        "scenes": ["train", "perf", "bench"],
    },
    "HCCL_IF_BASE_PORT": {
        "category": CAT_HCCL,
        "default": "0",
        "value_range": (0, 65535),
        "value_type": "int",
        "description": "HCCL 通信起始端口，固定端口便于防火墙配置",
        "note": "多节点必须保持一致；0 表示由系统分配",
        "scenes": ["train", "perf"],
    },
    "HCCL_WHITELIST_DISABLE": {
        "category": CAT_HCCL,
        "default": "0",
        "allowed_values": ["0", "1"],
        "value_type": "int",
        "description": "禁用 HCCL 白名单校验",
        "note": "1=禁用白名单；压测/调试场景常用",
        "scenes": ["bench"],
    },

    # ---- RDMA 通信类 ----
    "HCCL_RDMA_TIMEOUT": {
        "category": CAT_RDMA,
        "default": "60",
        "value_range": (1, 3600),
        "value_type": "int",
        "description": "RDMA 单次操作超时时间（秒）",
        "note": "高负载网络建议 20，平衡响应速度与稳定性",
        "scenes": ["train", "perf"],
    },
    "HCCL_RDMA_RETRY_CNT": {
        "category": CAT_RDMA,
        "default": "3",
        "value_range": (0, 20),
        "value_type": "int",
        "description": "RDMA 操作失败重试次数",
        "note": "应对网络抖动，建议 7",
        "scenes": ["train", "perf"],
    },
    "HCCL_RDMA_TC": {
        "category": CAT_RDMA,
        "default": "0",
        "value_range": (0, 255),
        "value_type": "int",
        "description": "RDMA Traffic Class，影响路由优先级",
        "note": "132=低延迟优先级；依赖集群网络配置，部分集群可能无效果",
        "scenes": ["train", "perf"],
    },
    "HCCL_RDMA_SL": {
        "category": CAT_RDMA,
        "default": "0",
        "value_range": (0, 15),
        "value_type": "int",
        "description": "RDMA Service Level",
        "note": "4 适合大规模分布式训练场景",
        "scenes": ["train", "perf"],
    },

    # ---- 设备控制类 ----
    "ASCEND_RT_VISIBLE_DEVICES": {
        "category": CAT_DEVICE,
        "default": "",
        "value_type": "string",
        "description": "可见 NPU 设备 ID 列表（逗号分隔）",
        "note": "多卡训练用于隔离设备；推理单卡常用单值",
        "scenes": ["inference", "debug", "train"],
    },
    "ASCEND_DEVICE_ID": {
        "category": CAT_DEVICE,
        "default": "0",
        "value_range": (0, 63),
        "value_type": "int",
        "description": "当前进程使用的 NPU 设备 ID",
        "note": "单卡脚本常用；与 ASCEND_RT_VISIBLE_DEVICES 配合使用",
        "scenes": ["inference", "debug"],
    },
    "ASCEND_LAUNCH_BLOCKING": {
        "category": CAT_DEVICE,
        "default": "0",
        "allowed_values": ["0", "1"],
        "value_type": "int",
        "description": "同步启动模式，算子立即执行",
        "note": "1=启用同步；调试/推理定位问题时使用，会降低性能",
        "scenes": ["inference", "debug"],
    },

    # ---- 分布式基础类 ----
    "LOCAL_RANK": {
        "category": CAT_DIST,
        "default": "0",
        "value_range": (0, 511),
        "value_type": "int",
        "description": "当前节点内的进程序号",
        "note": "由 torch.distributed.launch 自动注入，一般无需手动设置",
        "scenes": ["train", "perf"],
    },
    "MASTER_ADDR": {
        "category": CAT_DIST,
        "default": "127.0.0.1",
        "value_type": "string",
        "description": "分布式训练主节点地址",
        "note": "多节点训练时所有 worker 需指向同一主节点",
        "scenes": ["train", "perf"],
    },
    "MASTER_PORT": {
        "category": CAT_DIST,
        "default": "29500",
        "value_range": (1024, 65535),
        "value_type": "int",
        "description": "分布式训练主节点通信端口",
        "note": "同一节点多任务并行时需分配不同端口避免冲突",
        "scenes": ["train", "perf"],
    },
}


# ==============
# 场景预设配置
# ==============
SCENE_PROFILES: Dict[str, SceneProfile] = {
    "train": {
        "name": "train",
        "description": "标准分布式训练：平衡性能与稳定性，适合长时间端到端训练",
        "envs": {
            "ACLNN_CACHE_LIMIT": "100000",
            "ASCEND_ENHANCE_ENABLE": "1",
            "TASK_QUEUE_ENABLE": "2",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "MULTI_STREAM_MEMORY_REUSE": "1",
            "HCCL_EXEC_TIMEOUT": "7200",
            "HCCL_CONNECT_TIMEOUT": "7200",
            "HCCL_RDMA_TIMEOUT": "20",
            "HCCL_RDMA_RETRY_CNT": "7",
            "HCCL_RDMA_TC": "132",
            "HCCL_RDMA_SL": "4",
            "HCCL_IF_BASE_PORT": "64001",
        },
        "notes": "对应 dist_train.sh 当前默认配置，是大规模训练的推荐基线",
    },
    "perf": {
        "name": "perf",
        "description": "性能极致调优：在 train 基础上启用绑核、tcmalloc、更大算子缓存",
        "envs": {
            "ACLNN_CACHE_LIMIT": "500000",
            "ASCEND_ENHANCE_ENABLE": "1",
            "TASK_QUEUE_ENABLE": "2",
            "CPU_AFFINITY_CONF": "1",
            "LD_PRELOAD": "/usr/local/lib/libtcmalloc.so.4",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "MULTI_STREAM_MEMORY_REUSE": "1",
            "HCCL_EXEC_TIMEOUT": "7200",
            "HCCL_CONNECT_TIMEOUT": "7200",
            "HCCL_RDMA_TIMEOUT": "20",
            "HCCL_RDMA_RETRY_CNT": "7",
            "HCCL_RDMA_TC": "132",
            "HCCL_RDMA_SL": "4",
            "HCCL_IF_BASE_PORT": "64001",
        },
        "notes": "参考 QCNet train.sh；LD_PRELOAD 需确认 tcmalloc 库已安装",
    },
    "bench": {
        "name": "bench",
        "description": "通信压测：禁用超时与白名单，用于 HCCL 通信压力测试",
        "envs": {
            "HCCL_EXEC_TIMEOUT": "0",
            "HCCL_CONNECT_TIMEOUT": "7200",
            "HCCL_WHITELIST_DISABLE": "1",
        },
        "notes": "参考 run_hccl_stress.sh；HCCL_EXEC_TIMEOUT=0 表示禁用执行超时",
    },
    "inference": {
        "name": "inference",
        "description": "单卡推理：最小化配置，固定设备，可选同步启动便于定位",
        "envs": {
            "ASCEND_RT_VISIBLE_DEVICES": "0",
            "ASCEND_DEVICE_ID": "0",
            "ASCEND_LAUNCH_BLOCKING": "1",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        },
        "notes": "参考 swin_inference.sh；生产推理可关闭 ASCEND_LAUNCH_BLOCKING 提升吞吐",
    },
    "debug": {
        "name": "debug",
        "description": "调试模式：关闭性能优化，同步执行，便于定位算子与通信问题",
        "envs": {
            "ASCEND_LAUNCH_BLOCKING": "1",
            "TASK_QUEUE_ENABLE": "0",
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        },
        "notes": "关闭任务队列与异步优化，牺牲性能换取可调试性",
    },
}


# ==============
# 健康检查规则
# ==============
def _to_int(value: str) -> Optional[int]:
    """安全将字符串转为 int，失败返回 None"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def check_env_health(env_key: str, actual_value: str) -> Tuple[str, str]:
    """
    对单个环境变量的实际生效值进行健康检查

    参数:
        env_key (str): 环境变量名
        actual_value (str): 实际生效值（字符串）

    返回:
        Tuple[str, str]: (状态, 说明)
            状态取值: STATE_OK / STATE_WARN / STATE_ERROR / STATE_UNSET / STATE_INFO

    说明:
        检查顺序：
            1. 未设置 -> STATE_UNSET
            2. 枚举校验 (allowed_values) -> 不在枚举则 ERROR
            3. 数值范围校验 (value_range) -> 超范围 ERROR，非整数 ERROR
            4. 格式校验 (required_format) -> 不匹配 ERROR
            5. 通过校验 -> STATE_OK
        若元数据无任何校验规则，则返回 STATE_INFO（仅展示无法判定对错）
    """
    meta = ENV_REGISTRY.get(env_key)
    if meta is None:
        return STATE_INFO, "未登记的环境变量"

    # 未设置
    if actual_value is None or actual_value == "":
        return STATE_UNSET, f"未设置，使用默认值: {meta.get('default', '(空)')}"

    allowed = meta.get("allowed_values")
    value_range = meta.get("value_range")
    fmt = meta.get("required_format")

    # 枚举校验
    if allowed is not None:
        if actual_value not in allowed:
            return STATE_ERROR, f"取值非法，允许值: {allowed}，当前: {actual_value}"
        return STATE_OK, f"取值合法: {actual_value}"

    # 数值范围校验
    if value_range is not None:
        num = _to_int(actual_value)
        if num is None:
            return STATE_ERROR, f"非整数: {actual_value}"
        lo, hi = value_range
        if num < lo or num > hi:
            return STATE_ERROR, f"超出范围 [{lo}, {hi}]，当前: {actual_value}"
        return STATE_OK, f"在范围内 [{lo}, {hi}]: {actual_value}"

    # 格式校验
    if fmt is not None:
        if not re.match(fmt, actual_value):
            return STATE_ERROR, f"格式不匹配 {fmt}，当前: {actual_value}"
        return STATE_OK, f"格式正确: {actual_value}"

    # 无校验规则，仅信息展示
    return STATE_INFO, f"已设置: {actual_value}"


# ==============
# 诊断核心逻辑
# ==============
def collect_actual_envs() -> Dict[str, str]:
    """
    收集当前环境中所有已登记环境变量的实际生效值

    返回:
        Dict[str, str]: 环境变量名 -> 实际值（未设置则为空字符串）
    """
    actual = {}
    for key in ENV_REGISTRY:
        actual[key] = os.environ.get(key, "")
    return actual


def get_profile(profile_name: str) -> SceneProfile:
    """
    获取指定场景预设配置

    参数:
        profile_name (str): 场景名（train/perf/bench/inference/debug）

    返回:
        SceneProfile: 场景预设配置字典

    异常:
        ProfileNotFoundError: 场景名不存在
    """
    profile = SCENE_PROFILES.get(profile_name)
    if profile is None:
        raise ProfileNotFoundError(
            f"场景预设不存在: {profile_name}，可用: {list(SCENE_PROFILES.keys())}"
        )
    return profile


def diagnose_against_profile(
    profile_name: str,
    actual_envs: Optional[Dict[str, str]] = None
) -> List[Dict[str, str]]:
    """
    对比场景预设与实际生效值，生成诊断报告

    参数:
        profile_name (str): 场景名
        actual_envs (Optional[Dict[str, str]]): 实际环境值，None 则自动采集

    返回:
        List[Dict[str, str]]: 诊断条目列表，每项含：
            env / category / expected / actual / state / message

    说明:
        对预设中的每个变量：
            - 实际值 == 预期值 -> STATE_OK
            - 实际值 != 预期值 -> STATE_WARN（不一致，可能影响性能/稳定性）
        此外对实际值做健康检查，若健康检查为 ERROR 则覆盖为 ERROR（最高优先级）
    """
    profile = get_profile(profile_name)
    expected_envs = profile["envs"]

    if actual_envs is None:
        actual_envs = collect_actual_envs()

    report = []
    for env_key, expected_val in expected_envs.items():
        actual_val = actual_envs.get(env_key, "")
        meta = ENV_REGISTRY.get(env_key, {})
        category = meta.get("category", "unknown")

        if actual_val == expected_val:
            state, message = STATE_OK, "与预设一致"
        elif actual_val == "":
            state, message = STATE_UNSET, f"未设置，预期: {expected_val}"
        else:
            state = STATE_WARN
            message = f"不一致，预期: {expected_val}，实际: {actual_val}"

        # 健康检查（ERROR 优先级最高，可覆盖 WARN）
        health_state, health_msg = check_env_health(env_key, actual_val)
        if health_state == STATE_ERROR:
            state, message = health_state, health_msg
        elif health_state == STATE_UNSET and state != STATE_UNSET:
            # 实际有值但健康检查判定 unset 的情况一般不会出现，保留
            pass

        report.append({
            "env": env_key,
            "category": category,
            "expected": expected_val,
            "actual": actual_val if actual_val != "" else "(未设置)",
            "state": state,
            "message": message,
        })

    return report


def diagnose_all_registered(actual_envs: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """
    对所有已登记环境变量做健康检查诊断（不限定场景）

    参数:
        actual_envs (Optional[Dict[str, str]]): 实际环境值，None 则自动采集

    返回:
        List[Dict[str, str]]: 诊断条目列表
    """
    if actual_envs is None:
        actual_envs = collect_actual_envs()

    report = []
    for env_key, meta in ENV_REGISTRY.items():
        actual_val = actual_envs.get(env_key, "")
        state, message = check_env_health(env_key, actual_val)
        report.append({
            "env": env_key,
            "category": meta.get("category", "unknown"),
            "expected": "(场景预设)",
            "actual": actual_val if actual_val != "" else "(未设置)",
            "default": meta.get("default", ""),
            "state": state,
            "message": message,
        })
    return report


def render_source_script(profile_name: str) -> str:
    """
    将场景预设渲染为可被 source 的 shell 脚本文本

    参数:
        profile_name (str): 场景名

    返回:
        str: shell 脚本文本

    说明:
        生成内容包含：
            - shebang 与说明注释
            - CANN 环境变量加载提示（set_env.sh）
            - 各环境变量 export 语句（带分类注释）
        空值变量会被跳过（如 LD_PRELOAD 在某些 profile 为空）
    """
    profile = get_profile(profile_name)
    envs = profile["envs"]

    lines = [
        "#!/usr/bin/env bash",
        f"# 昇腾训练环境变量预设: {profile_name}",
        f"# 说明: {profile['description']}",
        f"# 注意: {profile['notes']}",
        "# 生成工具: ascend_env_runner.py",
        "",
        "# 加载 CANN 环境变量（如未加载请取消注释）",
        "# source /usr/local/Ascend/ascend-toolkit/set_env.sh",
        "",
    ]

    # 按分类分组输出
    by_category: Dict[str, List[Tuple[str, str]]] = {}
    for env_key, value in envs.items():
        if value == "":
            continue
        cat = ENV_REGISTRY.get(env_key, {}).get("category", "other")
        by_category.setdefault(cat, []).append((env_key, value))

    category_titles = {
        CAT_PERF: "性能优化",
        CAT_MEM: "内存管理",
        CAT_HCCL: "HCCL 通信",
        CAT_RDMA: "RDMA 通信",
        CAT_DEVICE: "设备控制",
        CAT_DIST: "分布式基础",
        "other": "其他",
    }

    for cat in [CAT_PERF, CAT_MEM, CAT_HCCL, CAT_RDMA, CAT_DEVICE, CAT_DIST, "other"]:
        items = by_category.get(cat, [])
        if not items:
            continue
        lines.append(f"# ---- {category_titles.get(cat, cat)} ----")
        for env_key, value in items:
            lines.append(f"export {env_key}={value}")
        lines.append("")

    return "\n".join(lines)


def detect_inconsistencies() -> List[Dict[str, str]]:
    """
    检测同一环境变量在不同场景预设间的不一致取值

    返回:
        List[Dict[str, str]]: 不一致条目列表，每项含：
            env / profiles（{场景: 值}）/ distinct_values

    说明:
        用于发现"同一变量在不同脚本中取值不同"的痛点。
        例如 ACLNN_CACHE_LIMIT 在 train=100000、perf=500000 会被标记为不一致。
        不一致不一定是错误（可能是场景差异），但需开发者知悉。
    """
    env_values: Dict[str, Dict[str, str]] = {}
    for profile_name, profile in SCENE_PROFILES.items():
        for env_key, value in profile["envs"].items():
            env_values.setdefault(env_key, {})[profile_name] = value

    inconsistencies = []
    for env_key, profiles in env_values.items():
        distinct = set(profiles.values())
        if len(distinct) > 1:
            inconsistencies.append({
                "env": env_key,
                "profiles": profiles,
                "distinct_values": sorted(distinct),
            })
    return inconsistencies


if __name__ == "__main__":
    # 模块独立运行时，输出环境变量登记表摘要
    print(f"昇腾环境变量登记表（共 {len(ENV_REGISTRY)} 项）")
    print(f"场景预设（共 {len(SCENE_PROFILES)} 个）: {list(SCENE_PROFILES.keys())}")
    print()
    print("跨场景取值不一致项:")
    for item in detect_inconsistencies():
        print(f"  {item['env']}: {item['profiles']}")
