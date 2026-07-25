---
slug: "ascend-npu-cpu-affinity-optimization"
createdAt: "2026-07-25T11:07:27.736Z"
---

# Proposal: Ascend NPU CPU Affinity Optimization

## Why

Current CPU affinity support for Ascend NPU training has several gaps:

1. **Training process binding is tied to torch elastic launcher**: The Docker image's `local_elastic_agent.py` patch only works with `torchrun`/elastic launch. The e2e framework uses `torch.distributed.launch` via `dist_train.sh` + MMEngine Runner, so the `numactl` binding never triggers.

2. **DataLoader worker binding lives in Docker image only**: The `worker.py` patch in the Docker image binds torchdata stateful DataLoader workers, but the e2e framework uses mmengine's standard `DataLoader` which lacks this binding.

3. **Hardcoded affinity maps**: Both patches use hardcoded `CPU_AFFINITY_MAP` arrays assuming a specific CPU topology (160 cores, 20-core groups). This breaks on different hardware configurations (different core counts, different NUMA layouts).

4. **No NUMA awareness**: The current mapping does not consider NUMA node topology, which can result in cross-NUMA memory access penalties for both DataLoader workers and training processes.

5. **No configuration mechanism**: There is no way to configure CPU affinity strategy per training run. Users must modify Docker image source code to adjust.

6. **Ascend CPU_AFFINITY_CONF alone is insufficient**: The `CPU_AFFINITY_CONF=1` env var (Ascend built-in) provides basic uniform binding, but does not cover DataLoader workers or follow the NUMA topology.

## What

Integrate a comprehensive, configurable CPU affinity optimization into the e2e training framework:

1. **CPU topology detection**: Auto-detect CPU/NUMA topology at runtime (core count, NUMA nodes, core-to-NUMA mapping, hyperthreading siblings).

2. **Configurable affinity strategies**: Support multiple strategies (NUMA-aware, round-robin, compact, scatter) configurable via the training config or environment variables.

3. **Training process binding**: Bind each NPU training process to its optimal CPU cores, working with `torch.distributed.launch` (the `dist_train.sh` path).

4. **DataLoader worker binding**: Bind DataLoader worker subprocesses to CPU cores close to their owning NPU device.

5. **MMEngine hook integration**: Provide a `CpuAffinityHook` that runs `before_train` to apply CPU affinity settings, fully integrated with the MMEngine hook system and configurable via `custom_hooks` in the training config.

6. **Ascend environment variable management**: Automatically export `CPU_AFFINITY_CONF` and related Ascend environment variables based on detected topology and chosen strategy.

## Impact

**New:**
- `project/mmdet3d_plugin/engine/hooks/cpu_affinity_hook.py` — Core CPU affinity hook
- `project/mmdet3d_plugin/engine/utils/cpu_topology.py` — CPU topology detection utilities
- `project/mmdet3d_plugin/engine/utils/affinity_strategy.py` — Affinity strategy implementations
- `docs/cpu_affinity_optimization.md` — Usage documentation

**Modified:**
- `project/mmdet3d_plugin/engine/hooks/__init__.py` — Register new hook
- `project/configs/_base_/default_runtime.py` — Add default affinity config (disabled by default)
- Training entry configs that want to enable affinity

**No change to:**
- Existing model architectures or training logic
- Docker image build scripts (the image patches remain as fallback)
- QCNet scripts (they already have their own mechanism)
