from __future__ import annotations

import sys
from typing import Optional

import psutil

from ..config import ModelConfig


def _estimate_model_bytes(config: ModelConfig) -> int:
    num_params = 0

    embed_params = config.vocab_size * config.hidden_size
    num_params += embed_params

    per_layer = 0
    qkv_params = (config.num_heads + 2 * config.kv_heads) * config.head_dim * config.hidden_size
    per_layer += qkv_params
    o_params = config.hidden_size * config.hidden_size
    per_layer += o_params
    ffn_params = 3 * config.hidden_size * config.ffn_hidden_size
    per_layer += ffn_params
    ln_params = 4 * config.hidden_size
    per_layer += ln_params

    num_params += per_layer * config.num_layers

    final_ln = config.hidden_size
    num_params += final_ln

    if not config.tie_word_embeddings:
        num_params += config.vocab_size * config.hidden_size

    bytes_per_param = 2
    return num_params * bytes_per_param


def gate_resources(
    config: ModelConfig,
    tp_size: int = 1,
    pp_size: int = 1,
    output_dir: Optional[str] = None,
    simulated_memory_gb: Optional[float] = None,
    simulated_cpus: Optional[int] = None,
    exit_on_failure: bool = False,
) -> dict:
    model_bytes = _estimate_model_bytes(config)
    per_tp_bytes = model_bytes // tp_size
    overhead_factor = 3.0
    required_ram = int(model_bytes * overhead_factor)

    if simulated_memory_gb is not None:
        available_ram = int(simulated_memory_gb * (1024 ** 3))
    else:
        available_ram = psutil.virtual_memory().available

    if simulated_cpus is not None:
        available_cpus = simulated_cpus
    else:
        available_cpus = psutil.cpu_count(logical=True) or 1

    required_cpus = max(1, tp_size * pp_size)

    ram_ok = available_ram >= required_ram
    cpus_ok = available_cpus >= required_cpus

    disk_ok = True
    disk_required = model_bytes * 2
    if output_dir:
        import shutil
        disk_usage = shutil.disk_usage(output_dir)
        disk_ok = disk_usage.free >= disk_required

    vram_ok = True
    vram_available = 0
    try:
        import torch
        if torch.cuda.is_available():
            vram_available = torch.cuda.get_device_properties(0).total_memory
            vram_required = per_tp_bytes * 2
            vram_ok = vram_available >= vram_required
    except ImportError:
        pass

    passed = ram_ok and cpus_ok and disk_ok and vram_ok

    result = {
        "passed": passed,
        "model_size_bytes": model_bytes,
        "required_ram_bytes": required_ram,
        "available_ram_bytes": available_ram,
        "sufficient_memory": ram_ok,
        "sufficient_cpus": cpus_ok,
        "required_cpus": required_cpus,
        "available_cpus": available_cpus,
        "disk_required_bytes": disk_required,
        "disk_ok": disk_ok,
        "vram_ok": vram_ok,
        "vram_available_bytes": vram_available,
    }

    if not passed and exit_on_failure:
        print(f"Error: insufficient resources", file=sys.stderr)
        sys.exit(2)

    return result
