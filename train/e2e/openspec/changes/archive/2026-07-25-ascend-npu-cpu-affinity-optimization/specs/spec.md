# Spec: ascend-npu-cpu-affinity-optimization

## Requirements

### R1: CPU Topology Detection

- **R1.1** Auto-detect number of physical CPU cores and threads per core
- **R1.2** Auto-detect NUMA node layout: number of NUMA nodes, core-to-NUMA mapping, memory node distance
- **R1.3** Auto-detect NPU-to-NUMA proximity (which NUMA node each NPU device is attached to)
- **R1.4** Provide fallback when detection fails (e.g., inside a container without full `/sys` access)
- **R1.5** Cache detection results to avoid repeated syscalls

### R2: Configurable Affinity Strategies

- **R2.1** Support `NUMA-aware` strategy: pin each NPU process+workers to cores on the same NUMA node as the NPU
- **R2.2** Support `compact` strategy: pack processes onto as few cores/sockets as possible (maximum data locality)
- **R2.3** Support `scatter` strategy: spread processes across all available cores evenly
- **R2.4** Support `round-robin` strategy: assign cores round-robin across NPUs
- **R2.5** Support `manual` strategy: accept an explicit core list per NPU rank
- **R2.6** Allow strategy selection via training config (`custom_hooks`) and environment variable (`CPU_AFFINITY_STRATEGY`)

### R3: Training Process Binding

- **R3.1** Bind each NPU training process (the main Python process per NPU) to dedicated CPU cores
- **R3.2** Work with `torch.distributed.launch` launch path (`dist_train.sh`), not only elastic launch
- **R3.3** Apply binding at the earliest safe point during runner initialization (`before_train` hook)
- **R3.4** Set `torch.set_num_threads` based on the number of cores assigned to this process
- **R3.5** Set `OMP_NUM_THREADS` if applicable

### R4: DataLoader Worker Binding

- **R4.1** Bind each DataLoader worker subprocess to CPU cores close to the NPU owning that process
- **R4.2** Apply via `worker_init_fn` on each DataLoader, so it works with mmengine's standard DataLoader construction
- **R4.3** Distribute DataLoader workers across available cores within the NPU's assigned core set
- **R4.4** Avoid binding the same logical CPU (hyperthread sibling) to both a training process and a worker simultaneously

### R5: Ascend Environment Integration

- **R5.1** Automatically export `CPU_AFFINITY_CONF` based on detected topology when using Ascend NPU
- **R5.2** Ensure compatibility with existing `TASK_QUEUE_ENABLE`, `ACLNN_CACHE_LIMIT` settings
- **R5.3** Do not override user-set environment variables

### R6: Configuration Interface

- **R6.1** Provide configuration via `custom_hooks` in the training config (MMEngine convention)
- **R6.2** Support override via environment variables for quick experimentation
- **R6.3** Default to disabled (no affinity binding) to avoid surprising changes
- **R6.4** Log the applied affinity configuration at training start

## Behavior

1. On runner startup, `CpuAffinityHook.before_train` is called
2. Hook detects CPU/NUMA topology (R1), caches results
3. Hook identifies NPU devices visible to this process via `ASCEND_RT_VISIBLE_DEVICES` or local rank
4. Hook selects strategy (R2) from config or env var
5. Hook computes core assignment for this rank based on strategy (R2)
6. Hook binds current process to assigned cores via `os.sched_setaffinity` (R3)
7. Hook wraps DataLoader construction to inject `worker_init_fn` (R4)
8. Hook exports Ascend env vars (R5)
9. Hook logs the assignment for debugging (R6.4)

## Acceptance Criteria

### AC1: Topology Detection

- [ ] Running on a 2-NUMA / 128-core system outputs correct topology
- [ ] Running inside a Docker container with limited `/sys` fallback works
- [ ] Detection runs in < 100ms

### AC2: Training Process Binding

- [ ] With 8 NPUs and `NUMA-aware` strategy, each process is bound to cores on its nearest NUMA node
- [ ] `torch.set_num_threads` equals the number of cores per assigned group
- [ ] No cross-NUMA memory access in steady training state (verified via `numactl --show`)

### AC3: DataLoader Worker Binding

- [ ] Workers for rank 0 are on the same NUMA node as rank 0
- [ ] Workers are evenly distributed across available cores
- [ ] No worker is bound to the same hyperthread as the training process

### AC4: Configuration

- [ ] `CpuAffinityHook` is configurable via `custom_hooks = [dict(type='CpuAffinityHook', strategy='numa_aware')]`
- [ ] Setting `export CPU_AFFINITY_STRATEGY=compact` overrides the config value
- [ ] Setting `export CPU_AFFINITY_DISABLE=1` completely disables the hook

### AC5: Performance

- [ ] Training throughput with `NUMA-aware` strategy is >= baseline (no affinity) on single-node 8-NPU
- [ ] Training throughput with affinity shows measurable improvement (> 5%) on NUMA systems
- [ ] DataLoader worker I/O latency with affinity binding is <= baseline
