# Design: ascend-npu-cpu-affinity-optimization

## Overview

This change integrates a configurable CPU affinity system into the e2e MMEngine-based training framework for Ascend NPU training. It replaces the Docker-image-level hardcoded affinity patches with a runtime-configurable, topology-aware solution that works with the standard `dist_train.sh` / `torch.distributed.launch` launch path.

## Goals

- Support `torch.distributed.launch` launch path (not just elastic/torchrun)
- Auto-detect CPU/NUMA topology instead of hardcoded maps
- Provide configurable strategies via MMEngine hooks
- Bind both training processes and DataLoader workers
- Integrate with Ascend `CPU_AFFINITY_CONF` environment variable
- Zero overhead when disabled (opt-in by default)

## Constraints

1. **No modification to Docker image**: All logic lives in the e2e framework codebase
2. **No modification to mmengine or PyTorch source**: Use hook mechanism and `worker_init_fn`
3. **Compatibility with future Ascend CANN versions**: Avoid version-specific logic
4. **Must handle container environments**: `/sys` access may be restricted
5. **Must work with both single-node and multi-node training**: Per-node binding is independent

## Technical Approach

### Component Architecture

```
CpuAffinityHook (MMEngine Hook)
  ├── CpuTopologyDetector       (auto-detect CPU/NUMA/NPU topology)
  ├── AffinityStrategy          (compute core assignment per rank)
  ├── ProcessBinder             (os.sched_setaffinity for current process)
  └── DataLoaderPatcher         (inject worker_init_fn into DataLoaders)
```

### CpuTopologyDetector (`engine/utils/cpu_topology.py`)

Reads `/sys/devices/system/cpu/` entries:
- `/sys/devices/system/cpu/cpuN/topology/core_id` — physical core ID
- `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` — SMT siblings
- `/sys/devices/system/cpu/cpuN/nodeN` — NUMA node membership
- `/sys/devices/system/node/nodeN/meminfo` — memory per NUMA node

Fallback: when `/sys` is restricted, use `os.cpu_count()` and simple round-robin.

NPU-to-NUMA mapping: Parse `ASCEND_RT_VISIBLE_DEVICES` or iterate `/dev/npuN` and check proximity via `libnuma` (`nodemask`).

Output: `CpuTopology` dataclass with fields:
- `total_cores`, `cores_per_numa`, `numa_nodes`, `smt_threads_per_core`
- `npu_to_numa_map: Dict[int, int]`
- `assigned_cores: Dict[int, List[int]]`

### AffinityStrategy (`engine/utils/affinity_strategy.py`)

Strategy interface:
```python
class AffinityStrategy(ABC):
    def assign_cores(self, topology: CpuTopology, local_rank: int, world_size: int) -> List[int]:
        ...
```

Implementations:

| Strategy | Description |
|----------|-------------|
| `NUMA-aware` | Pin rank to cores on the NUMA node closest to its NPU device. If multiple ranks share a NUMA node, divide cores evenly. |
| `Compact` | Pack all processes onto the fewest NUMA nodes — good for small models with high communication overhead. |
| `Scatter` | Spread each process across cores from all NUMA nodes — maximizes memory bandwidth for large models. |
| `Round-robin` | Assign cores cyclically across ranks — simple and uniform. |
| `Manual` | Accept explicit core list via `CPU_AFFINITY_CORES_<RANK>` env var or config. |

### ProcessBinder

Applies `os.sched_setaffinity(0, core_list)` to the current process.

Also calls `torch.set_num_threads(len(core_list))` and sets `OMP_NUM_THREADS`.

### DataLoaderPatcher (`engine/utils/data_loader_binder.py`)

Wraps mmengine's DataLoader build process to inject `worker_init_fn`:

```python
def _affinity_worker_init_fn(worker_id):
    """Called inside each DataLoader worker subprocess."""
    local_rank = int(os.environ['LOCAL_RANK'])
    worker_cores = assigned_cores[local_rank][worker_id::num_workers]
    os.sched_setaffinity(0, worker_cores)
```

This ensures each worker is bound to a subset of its parent rank's assigned cores, avoiding hyperthread contention.

### CpuAffinityHook (`engine/hooks/cpu_affinity_hook.py`)

MMEngine hook with `priority = 'VERY_HIGH'`:

```
before_train:
  1. Detect topology (R1)
  2. Identify strategy from cfg.custom_hooks or env var (R2)
  3. Compute core assignment (R2)
  4. Bind current process (R3)
  5. Patch DataLoader construction for worker binding (R4)
  6. Export Ascend env vars (R5)
  7. Log assignment (R6)
```

Configuration in `default_runtime.py` (disabled by default):
```python
custom_hooks = [
    dict(type='CpuAffinityHook', strategy='numa_aware', enable=False)
]
```

Per-training override in `entry.py`:
```python
custom_hooks = [
    dict(type='CpuAffinityHook', strategy='numa_aware', enable=True)
]
```

Environment variable overrides:
- `CPU_AFFINITY_STRATEGY=scatter` — override strategy
- `CPU_AFFINITY_DISABLE=1` — disable entirely
- `CPU_AFFINITY_CORES_0=0-3,8-11` — manual core list for rank 0

## Alternatives Considered

### Option A: Keep affinity in Docker image only
**Rejected.** The Docker image patches only cover elastic launch + torchdata. The e2e framework uses neither. Users would need to modify the image for different hardware.

### Option B: Wrapper script that calls numactl
**Rejected.** Adding `numactl` to `dist_train.sh` would work for training processes but cannot bind DataLoader workers (they are spawned after Python starts). Also breaks Windows/containers without `numactl`.

### Option C: Use torch.backends.xeon or similar built-ins
**Rejected.** No standard PyTorch API exists for per-process CPU affinity in distributed training. Intel's `torch.backends.xeon` is specific to Intel hardware.

### Option D: Python-level ctypes calls to libnuma
**Considered but deferred.** For the initial implementation, `os.sched_setaffinity` is sufficient and cross-platform. NUMA memory policy binding (via `mbind`) could be added later but requires deeper integration and testing.

## Impacted Files / Modules

| File | Change |
|------|--------|
| `project/mmdet3d_plugin/engine/hooks/cpu_affinity_hook.py` | New — CpuAffinityHook |
| `project/mmdet3d_plugin/engine/utils/cpu_topology.py` | New — CpuTopologyDetector |
| `project/mmdet3d_plugin/engine/utils/affinity_strategy.py` | New — AffinityStrategy + implementations |
| `project/mmdet3d_plugin/engine/utils/data_loader_binder.py` | New — worker_init_fn injection |
| `project/mmdet3d_plugin/engine/utils/__init__.py` | New — utils package |
| `project/mmdet3d_plugin/engine/hooks/__init__.py` | Update — register CpuAffinityHook |
| `project/configs/_base_/default_runtime.py` | Update — add default CpuAffinityHook config |
| `train/e2e/README.md` | Update — document affinity configuration |

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Wrong core assignment degrades performance | Training slowdown | Default disabled (opt-in); thorough benchmark comparison; easy rollback by removing hook |
| Cross-NUMA binding from failed detection | Memory access penalty | NUMA detection validated with both `/sys` and `libnuma`; fallback uses conservative round-robin |
| Container without `sched_setaffinity` permission | Hook crashes | Catch `PermissionError` and log warning; skip binding but continue training |
| Hyperthread sibling contention | No performance gain | Detect SMT and avoid assigning sibling cores to different ranks |
| Multiple hooks or conflicting env vars | Unexpected behavior | Precedence: env var > config > default. Log final configuration at startup |
