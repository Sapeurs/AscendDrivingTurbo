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
        "check_file_exists": True,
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
            5. 文件存在性校验 (check_file_exists) -> 不存在 ERROR
            6. 通过校验 -> STATE_OK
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
    check_file = meta.get("check_file_exists", False)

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

    # 文件存在性校验（如 LD_PRELOAD 指向的库）
    if check_file:
        missing = [p for p in actual_value.split(":") if p and not os.path.exists(p)]
        if missing:
            return STATE_ERROR, f"文件不存在: {missing}"
        return STATE_OK, f"文件存在: {actual_value}"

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


# ==============
# 冲突规则与组合规则
# ==============
CONFLICT_RULES: List[Dict[str, Any]] = [
    {
        "name": "同步启动与流水线优化冲突",
        "vars": {"ASCEND_LAUNCH_BLOCKING": "1", "TASK_QUEUE_ENABLE": "2"},
        "reason": "ASCEND_LAUNCH_BLOCKING=1 同步执行会破坏任务队列流水线优化，"
                  "性能大幅下降，仅调试场景使用",
    },
    {
        "name": "同步启动与多流内存复用冲突",
        "vars": {"ASCEND_LAUNCH_BLOCKING": "1", "MULTI_STREAM_MEMORY_REUSE": "1"},
        "reason": "同步模式下多流复用失去意义，可能产生冲突",
    },
    {
        "name": "训练场景禁用执行超时",
        "vars": {"HCCL_EXEC_TIMEOUT": "0"},
        "reason": "HCCL_EXEC_TIMEOUT=0 禁用执行超时，训练场景无法发现真实通信故障",
        "scene_filter": "train",
    },
    {
        "name": "多分配器预加载冲突",
        "vars": {},
        "reason": "LD_PRELOAD 同时包含 tcmalloc/jemalloc 等多个分配器会冲突或失效",
        "check": "preload_conflict",
    },
    {
        "name": "可见设备不含当前设备 ID",
        "vars": {},
        "reason": "ASCEND_DEVICE_ID 不在 ASCEND_RT_VISIBLE_DEVICES 可见集合内，"
                  "会导致找不到设备错误",
        "check": "device_visibility",
    },
]

COMBO_RULES: List[Dict[str, Any]] = [
    {
        "name": "RDMA 容错",
        "vars": ["HCCL_RDMA_TIMEOUT", "HCCL_RDMA_RETRY_CNT"],
        "reason": "超时与重试配合构成 RDMA 容错策略，建议同时设置",
    },
    {
        "name": "RDMA 优先级",
        "vars": ["HCCL_RDMA_TC", "HCCL_RDMA_SL"],
        "reason": "Traffic Class 与 Service Level 共同标识 QoS 优先级，必须配套使用",
    },
    {
        "name": "HCCL 双超时",
        "vars": ["HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT"],
        "reason": "建链+执行双保险，长时间训练必须同时设置",
    },
    {
        "name": "单卡设备",
        "vars": ["ASCEND_RT_VISIBLE_DEVICES", "ASCEND_DEVICE_ID"],
        "reason": "VISIBLE_DEVICES 限定可见集，DEVICE_ID 选当前卡，需配合使用",
    },
    {
        "name": "性能组合",
        "vars": ["TASK_QUEUE_ENABLE", "CPU_AFFINITY_CONF"],
        "reason": "任务队列流水 + CPU 绑核，最大化吞吐",
    },
    {
        "name": "内存组合",
        "vars": ["LD_PRELOAD", "PYTORCH_NPU_ALLOC_CONF"],
        "reason": "分配器替换 + 显存策略，降低分配与碎片开销",
    },
]


def detect_conflicts(
    actual_envs: Optional[Dict[str, str]] = None,
    scene: Optional[str] = None
) -> List[Dict[str, str]]:
    """
    检测当前环境中的冲突配置

    参数:
        actual_envs (Optional[Dict[str, str]]): 实际环境值，None 则自动采集
        scene (Optional[str]): 当前场景名，用于 scene_filter 过滤规则

    返回:
        List[Dict[str, str]]: 冲突条目列表，每项含 name / reason / detail
    """
    if actual_envs is None:
        actual_envs = collect_actual_envs()

    conflicts = []
    for rule in CONFLICT_RULES:
        # 场景过滤
        scene_filter = rule.get("scene_filter")
        if scene_filter is not None and scene != scene_filter:
            continue

        check_type = rule.get("check")
        if check_type == "preload_conflict":
            preload = actual_envs.get("LD_PRELOAD", "")
            if not preload:
                continue
            allocators = [a for a in ["tcmalloc", "jemalloc", "valgrind"] if a in preload]
            if len(allocators) > 1:
                conflicts.append({
                    "name": rule["name"],
                    "reason": rule["reason"],
                    "detail": f"LD_PRELOAD={preload}，检测到多个分配器: {allocators}",
                })
            continue

        if check_type == "device_visibility":
            visible = actual_envs.get("ASCEND_RT_VISIBLE_DEVICES", "")
            dev_id = actual_envs.get("ASCEND_DEVICE_ID", "")
            if not visible or not dev_id:
                continue
            visible_set = {x.strip() for x in visible.split(",") if x.strip()}
            if dev_id not in visible_set:
                conflicts.append({
                    "name": rule["name"],
                    "reason": rule["reason"],
                    "detail": f"DEVICE_ID={dev_id} 不在 VISIBLE_DEVICES={visible} 中",
                })
            continue

        # 通用：所有 vars 条件同时满足才算冲突
        rule_vars = rule.get("vars", {})
        if not rule_vars:
            continue
        matched = all(actual_envs.get(k) == v for k, v in rule_vars.items())
        if matched:
            detail = ", ".join(f"{k}={v}" for k, v in rule_vars.items())
            conflicts.append({
                "name": rule["name"],
                "reason": rule["reason"],
                "detail": detail,
            })
    return conflicts


def detect_incomplete_combinations(
    actual_envs: Optional[Dict[str, str]] = None
) -> List[Dict[str, str]]:
    """
    检测未完整配置的组合（部分设置）

    参数:
        actual_envs (Optional[Dict[str, str]]): 实际环境值，None 则自动采集

    返回:
        List[Dict[str, str]]: 不完整组合列表，每项含 name / reason / missing / set
    """
    if actual_envs is None:
        actual_envs = collect_actual_envs()

    incomplete = []
    for rule in COMBO_RULES:
        combo_vars = rule["vars"]
        set_vars = [v for v in combo_vars if actual_envs.get(v, "") != ""]
        missing_vars = [v for v in combo_vars if actual_envs.get(v, "") == ""]

        # 只有部分设置（既非全设也非全未设）才报告
        if set_vars and missing_vars:
            incomplete.append({
                "name": rule["name"],
                "reason": rule["reason"],
                "set": set_vars,
                "missing": missing_vars,
            })
    return incomplete


# ==============
# 环境变量快照
# ==============
def save_snapshot(
    output_path: Optional[str] = None,
    label: Optional[str] = None
) -> str:
    """
    保存当前环境变量快照到 JSON 文件

    参数:
        output_path (Optional[str]): 输出路径，None 则默认 ./ascend_env_snapshots/<时间戳>.json
        label (Optional[str]): 快照标签（如训练任务名），便于识别

    返回:
        str: 实际保存的文件绝对路径

    说明:
        快照内容包含：
            - meta: 时间戳、标签、主机名
            - envs: 所有已登记环境变量的实际值
            - conflicts: 当前冲突配置
            - incomplete: 当前不完整组合
    """
    actual_envs = collect_actual_envs()
    import socket

    snapshot = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "label": label or "",
            "hostname": socket.gethostname(),
        },
        "envs": actual_envs,
        "conflicts": detect_conflicts(actual_envs),
        "incomplete": detect_incomplete_combinations(actual_envs),
    }

    if output_path is None:
        os.makedirs("./ascend_env_snapshots", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"snapshot_{ts}.json"
        if label:
            fname = f"snapshot_{label}_{ts}.json"
        output_path = os.path.join("./ascend_env_snapshots", fname)

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    return output_path


def load_snapshot(path: str) -> Dict[str, Any]:
    """
    加载环境变量快照 JSON 文件

    参数:
        path (str): 快照文件路径

    返回:
        Dict[str, Any]: 快照内容字典

    异常:
        AscendEnvError: 文件不存在或格式错误
    """
    if not os.path.exists(path):
        raise AscendEnvError(f"快照文件不存在: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise AscendEnvError(f"快照文件格式错误: {e}")


def compare_snapshots(path1: str, path2: str) -> List[Dict[str, str]]:
    """
    对比两个环境变量快照的差异

    参数:
        path1 (str): 快照 1 路径（基线）
        path2 (str): 快照 2 路径（当前）

    返回:
        List[Dict[str, str]]: 差异条目列表，每项含 env / before / after / change
            change 取值: added / removed / modified

    说明:
        仅对比已登记环境变量。值相同的不输出。
    """
    snap1 = load_snapshot(path1)
    snap2 = load_snapshot(path2)
    envs1 = snap1.get("envs", {})
    envs2 = snap2.get("envs", {})

    diffs = []
    all_keys = sorted(set(envs1.keys()) | set(envs2.keys()))
    for key in all_keys:
        v1 = envs1.get(key, "")
        v2 = envs2.get(key, "")
        if v1 == v2:
            continue
        if v1 == "" and v2 != "":
            change = "added"
        elif v1 != "" and v2 == "":
            change = "removed"
        else:
            change = "modified"
        diffs.append({
            "env": key,
            "before": v1 if v1 != "" else "(未设置)",
            "after": v2 if v2 != "" else "(未设置)",
            "change": change,
        })
    return diffs


# ==============
# 场景自动匹配
# ==============
def match_profile(
    actual_envs: Optional[Dict[str, str]] = None,
    top_n: int = 3
) -> List[Dict[str, Any]]:
    """
    根据当前环境变量，自动匹配最接近的场景预设

    参数:
        actual_envs (Optional[Dict[str, str]]): 实际环境值，None 则自动采集
        top_n (int): 返回前 N 个最匹配的场景

    返回:
        List[Dict[str, Any]]: 按匹配度降序排列的场景，每项含：
            profile / description / match_score / matched / mismatched / unset

    说明:
        匹配度 = (已设置且与预设一致的变量数) / 预设变量总数
        仅当某变量已设置时才参与匹配判定；未设置的变量记为 unset（不扣分）
    """
    if actual_envs is None:
        actual_envs = collect_actual_envs()

    results = []
    for profile_name, profile in SCENE_PROFILES.items():
        expected = profile["envs"]
        total = len(expected)
        matched = 0
        mismatched = []
        unset = []
        for env_key, exp_val in expected.items():
            actual_val = actual_envs.get(env_key, "")
            if actual_val == "":
                unset.append(env_key)
            elif actual_val == exp_val:
                matched += 1
            else:
                mismatched.append({"env": env_key, "expected": exp_val, "actual": actual_val})
        score = matched / total if total > 0 else 0.0
        results.append({
            "profile": profile_name,
            "description": profile["description"],
            "match_score": round(score, 4),
            "matched_count": matched,
            "total": total,
            "mismatched": mismatched,
            "unset": unset,
        })

    results.sort(key=lambda x: x["match_score"], reverse=True)
    return results[:top_n]


# ==============
# 当前环境导出为自定义预设
# ==============
def export_current_profile(
    output_path: Optional[str] = None,
    name: str = "custom",
    description: str = ""
) -> str:
    """
    将当前环境中已设置的已登记变量导出为 JSON 预设文件

    参数:
        output_path (Optional[str]): 输出路径，None 则默认 ./ascend_env_profiles/<name>.json
        name (str): 预设名称
        description (str): 预设描述

    返回:
        str: 实际保存的文件绝对路径

    说明:
        导出格式与 SCENE_PROFILES 一致，可作为自定义预设被加载复用。
        仅导出已设置的变量；未设置的变量会被跳过。
    """
    actual_envs = collect_actual_envs()
    envs = {k: v for k, v in actual_envs.items() if v != ""}

    profile = {
        "name": name,
        "description": description or f"自定义预设，导出于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "envs": envs,
        "notes": "由 export 命令从当前环境生成",
    }

    if output_path is None:
        os.makedirs("./ascend_env_profiles", exist_ok=True)
        output_path = os.path.join("./ascend_env_profiles", f"{name}.json")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    return output_path


# ==============
# 从元数据自动生成文档
# ==============
def generate_reference_doc() -> str:
    """
    从 ENV_REGISTRY 与 SCENE_PROFILES 自动生成 Markdown 参考文档

    返回:
        str: Markdown 文档内容

    说明:
        保证文档与代码登记表一致，避免文档过期。
        覆盖：分类总览、变量详情、场景预设、组合与冲突规则。
    """
    category_titles = {
        CAT_PERF: "性能优化", CAT_MEM: "内存管理", CAT_HCCL: "HCCL 通信",
        CAT_RDMA: "RDMA 通信", CAT_DEVICE: "设备控制", CAT_DIST: "分布式基础",
    }
    cat_order = [CAT_PERF, CAT_MEM, CAT_HCCL, CAT_RDMA, CAT_DEVICE, CAT_DIST]

    lines = [
        "# 昇腾 NPU 训练环境变量参考文档（自动生成）",
        "",
        f"> 本文档由 `ascend_env_runner.py gen-doc` 从 ENV_REGISTRY 自动生成，共 {len(ENV_REGISTRY)} 项变量。",
        "",
        "## 一、环境变量分类总览",
        "",
        "| 分类 | 变量数 |",
        "|------|--------|",
    ]
    by_cat: Dict[str, List[str]] = {}
    for key in ENV_REGISTRY:
        cat = ENV_REGISTRY[key].get("category", "unknown")
        by_cat.setdefault(cat, []).append(key)
    for cat in cat_order + ["unknown"]:
        keys = by_cat.get(cat, [])
        if keys:
            lines.append(f"| {category_titles.get(cat, cat)} | {len(keys)} |")
    lines.append("")

    # 变量详情
    lines.append("## 二、环境变量详情")
    lines.append("")
    for cat in cat_order + ["unknown"]:
        keys = by_cat.get(cat, [])
        if not keys:
            continue
        lines.append(f"### {category_titles.get(cat, cat)}")
        lines.append("")
        lines.append("| 变量 | 默认值 | 约束 | 说明 | 场景 |")
        lines.append("|------|--------|------|------|------|")
        for key in keys:
            meta = ENV_REGISTRY[key]
            default = meta.get("default", "")
            allowed = meta.get("allowed_values")
            vr = meta.get("value_range")
            fmt = meta.get("required_format")
            if allowed is not None:
                constraint = f"枚举: {allowed}"
            elif vr is not None:
                constraint = f"范围: [{vr[0]}, {vr[1]}]"
            elif fmt is not None:
                constraint = "格式校验"
            elif meta.get("check_file_exists"):
                constraint = "文件存在性校验"
            else:
                constraint = "-"
            scenes = ", ".join(meta.get("scenes", []))
            desc = meta.get("description", "")
            lines.append(f"| `{key}` | `{default}` | {constraint} | {desc} | {scenes} |")
        lines.append("")

    # 场景预设
    lines.append("## 三、场景预设")
    lines.append("")
    for pname, profile in SCENE_PROFILES.items():
        lines.append(f"### {pname}")
        lines.append(f"> {profile['description']}")
        lines.append("")
        lines.append("| 变量 | 取值 |")
        lines.append("|------|------|")
        for ek, ev in profile["envs"].items():
            lines.append(f"| `{ek}` | `{ev}` |")
        lines.append(f"注意: {profile['notes']}")
        lines.append("")

    # 组合与冲突规则
    lines.append("## 四、组合使用规则")
    lines.append("")
    lines.append("| 组合 | 成员 | 说明 |")
    lines.append("|------|------|------|")
    for rule in COMBO_RULES:
        members = ", ".join(f"`{v}`" for v in rule["vars"])
        lines.append(f"| {rule['name']} | {members} | {rule['reason']} |")
    lines.append("")
    lines.append("## 五、冲突与互斥规则")
    lines.append("")
    lines.append("| 规则 | 触发条件 | 说明 |")
    lines.append("|------|----------|------|")
    for rule in CONFLICT_RULES:
        cond = ", ".join(f"`{k}={v}`" for k, v in rule.get("vars", {}).items()) or rule.get("check", "")
        lines.append(f"| {rule['name']} | {cond} | {rule['reason']} |")
    lines.append("")

    # 场景推荐配置
    lines.append("## 六、场景推荐配置")
    lines.append("")
    lines.append("| 场景 | 关键变量 | 适用 |")
    lines.append("|------|----------|------|")
    scene_hints = [
        ("train", "TASK_QUEUE=2, ACLNN=100000, 全套 RDMA/HCCL 超时", "长时间端到端训练"),
        ("perf", "train 基础 + CPU_AFFINITY=1, LD_PRELOAD, ACLNN=500000", "计算密集型模型"),
        ("bench", "HCCL_EXEC_TIMEOUT=0, WHITELIST_DISABLE=1", "HCCL 通信压力测试"),
        ("inference", "VISIBLE_DEVICES=0, LAUNCH_BLOCKING=1", "模型推理与问题定位"),
        ("debug", "LAUNCH_BLOCKING=1, TASK_QUEUE=0", "算子与通信问题定位"),
    ]
    for s, key_vars, usage in scene_hints:
        lines.append(f"| **{s}** | {key_vars} | {usage} |")
    lines.append("")
    lines.append("使用方式：")
    lines.append("```bash")
    lines.append("python tools/ascend_env_runner.py dump train -o env_train.sh")
    lines.append("source env_train.sh")
    lines.append("python tools/ascend_env_runner.py diagnose train")
    lines.append("```")
    lines.append("")

    # 风险与注意事项
    lines.append("## 七、风险与注意事项")
    lines.append("")
    risks = [
        "CANN 版本兼容：部分变量（如 ASCEND_ENHANCE_ENABLE）需 CANN 8.0+，旧版会被忽略。",
        "多节点一致性：HCCL_IF_BASE_PORT、MASTER_ADDR、MASTER_PORT、RDMA 参数必须在所有节点保持一致，否则建链失败。",
        "取值范围校验：超范围值可能导致 NPU 运行时异常，使用 diagnose 命令可自动校验。",
        "跨场景取值差异：ACLNN_CACHE_LIMIT 在 train=100000、perf=500000，是场景差异而非错误。",
        "生产环境关闭调试变量：ASCEND_LAUNCH_BLOCKING、HCCL_LOG_LEVEL=debug 在生产环境会拖慢训练。",
    ]
    for i, r in enumerate(risks, 1):
        lines.append(f"{i}. {r}")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    # 模块独立运行时，输出环境变量登记表摘要
    print(f"昇腾环境变量登记表（共 {len(ENV_REGISTRY)} 项）")
    print(f"场景预设（共 {len(SCENE_PROFILES)} 个）: {list(SCENE_PROFILES.keys())}")
    print()
    print("跨场景取值不一致项:")
    for item in detect_inconsistencies():
        print(f"  {item['env']}: {item['profiles']}")
