"""Reward 配置的加载与合并。

优先级（后者覆盖前者）：
    1. reward/defaults.py 里的 REWARD_SPEC
    2. spec_path 指向的 .toml / .json（只需写要改的项）
    3. 代码里传入的 overrides 字典
"""

import copy
import json
import os

from reward.defaults import REWARD_SPEC

try:  # Python 3.11+
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并字典，override 优先。"""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_file(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"reward 配置不存在: {path}")

    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".toml":
        if tomllib is None:
            raise RuntimeError("读取 .toml 需要 Python 3.11+（tomllib），请改用 .json")
        with open(path, "rb") as f:
            return tomllib.load(f)
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError("reward 配置只支持 .toml / .json")


def load_spec(path: str = None, overrides: dict = None) -> dict:
    """返回合并后的完整配置。"""
    spec = copy.deepcopy(REWARD_SPEC)
    if path:
        spec = deep_merge(spec, _read_file(path))
    if overrides:
        spec = deep_merge(spec, overrides)
    return spec
