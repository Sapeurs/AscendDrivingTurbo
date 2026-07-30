# Ascend 训练绑核优化指南 (PyTorch 2.7.1)

本文档详细说明了在昇腾（Ascend）服务器上，如何通过 CPU 绑核（CPU Affinity）和内存绑定（Membind）来优化大模型训练性能。

## ⚠️ 注意事项
1. **PyTorch 版本限制**：本补丁及相关绑核脚本**仅支持 PyTorch 2.7.1**。
2. **执行权限**：Host 绑核（Inqueue/Dequeue）必须在**宿主机**（Host）上以 `root` 权限执行。
3. **路径检查**：执行代码修改前，请务必核对文件路径是否与你当前的 Python 虚拟环境（如 `BiSheng_251_PGO`）一致。

---

## 目录
- [1. 宿主机绑核 (Host Binding)](#1-宿主机绑核-host-binding)
- [2. 代码层绑核 (Code Binding)](#2-代码层绑核-code-binding)
  - [场景 A：使用后 8 卡 (NPU ID 8-15)](#场景-a使用后-8-卡-npu-id-8-15)
  - [场景 B：使用全 16 卡](#场景-b使用全-16-卡)
  - [场景 C：毕昇编译镜像 (支持 ASCEND_RT_VISIBLE_DEVICES)](#场景-c毕昇编译镜像-支持-ascend_rt_visible_devices)
- [3. 环境变量与配置优化](#3-环境变量与配置优化)

---

## 1. 宿主机绑核 (Host Binding)
**作用对象**：NPU 的 Dequeue & Inqueue 队列。
**执行位置**：宿主机（Host OS）。

### 绑定 1-16 卡
```bash
# 1-8卡
echo "00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,0000000f" > /sys/devices/virtual/workqueue/dev0_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00f00000" > /sys/devices/virtual/workqueue/dev1_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000f00,00000000" > /sys/devices/virtual/workqueue/dev2_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,f0000000,00000000" > /sys/devices/virtual/workqueue/dev3_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,00000000,000f0000,00000000,00000000" > /sys/devices/virtual/workqueue/dev4_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,000000f0,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev5_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,00000000,0f000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev6_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00000000,0000f000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev7_sq_send_wq/cpumask
# 9-16卡
echo "00000000,00000000,00000000,00000000,0000000f,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev8_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000000,00f00000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev9_sq_send_wq/cpumask
echo "00000000,00000000,00000000,00000f00,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev10_sq_send_wq/cpumask
echo "00000000,00000000,00000000,f0000000,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev11_sq_send_wq/cpumask
echo "00000000,00000000,000f0000,00000000,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev12_sq_send_wq/cpumask
echo "00000000,000000f0,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev13_sq_send_wq/cpumask
echo "00000000,0f000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev14_sq_send_wq/cpumask
echo "0000f000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000" > /sys/devices/virtual/workqueue/dev15_sq_send_wq/cpumask
```

### 取消绑核 (恢复默认)
```bash
# 1-16卡全部恢复
for i in $(seq 0 15); do
    echo "ffffffff,ffffffff,ffffffff,ffffffff,ffffffff,ffffffff,ffffffff,ffffffff,ffffffff,ffffffff" > /sys/devices/virtual/workqueue/dev${i}_sq_send_wq/cpumask
done
```

---

## 2. 代码层绑核 (Code Binding)
**作用对象**：Python 进程（Worker）和 DataLoader 进程。
**前置依赖**：需要安装 `numactl` (`yum install -y numactl`)。

> 请根据你的实际使用场景（后8卡、全16卡、或毕昇镜像）选择以下**其中一种**方案进行修改。

### 场景 A：使用后 8 卡 (NPU ID 8-15)

#### A1. 修改 Python 进程与 Membind
**文件路径**：`.../site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py`
**修改位置**：`def _start_workers(...)` 函数内部。

```python
# ... 前面的代码 ...
            worker_args = macros.substitute(worker_args, str(local_rank))
            worker_args.insert(0, spec.entrypoint)
            
            # [新增] 计算后8卡的 CPU 绑定范围
            cpu_idx = int(int(local_rank) + 8)
            cpu_start = int(cpu_idx * 20 + 4)
            cpu_end = int(cpu_start) + 4
            cpu_list = str(cpu_start) + '-' + str(cpu_end)

            worker_args.insert(0, "--physcpubind=" + cpu_list)
            worker_args.insert(0, "--membind=" + str(int(local_rank/2) + 4))
            args[local_rank] = tuple(worker_args)

        self._setup_local_watchdog(envs=envs)
        self._setup_healthcheck()

        assert spec.entrypoint is not None
        assert self._logs_specs is not None
        self._pcontext = start_processes(
            name=spec.role,
            entrypoint="numactl",    # [修改] 将原 entrypoint 替换为 numactl
            args=args,
            envs=envs,
            logs_specs=self._logs_specs,
            log_line_prefixes=log_line_prefixes,
            start_method=self._start_method,
        )
```

#### A2. 修改 DataLoader 进程绑核
**文件路径**：`.../site-packages/torch/utils/data/_utils/worker.py`
**修改位置**：`def _worker_loop(...)` 函数内部。

```python
# ... 前面的代码 ...
        torch.multiprocessing._set_thread_name("pt_data_worker")

        # [新增] DataLoader 绑核逻辑
        import os
        local_rank = os.environ.get("LOCAL_RANK")
        start = int(local_rank) + 8
        start_cpu = start * 20 + 9
        end_cpu = start_cpu + 7
        cpus = [i for i in range(start_cpu, end_cpu)]
        os.sched_setaffinity(0, cpus)
        
        torch.set_num_threads(1)
```

---

### 场景 B：使用全 16 卡

#### B1. 修改 Python 进程与 Membind
**文件路径**：`.../site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py`

```python
# ... 前面的代码 ...
            worker_args = macros.substitute(worker_args, str(local_rank))
            worker_args.insert(0, spec.entrypoint)
            
            # [修改] 全16卡 CPU 绑定范围 (0-15)
            cpu_idx = int(local_rank)    
            cpu_start = int(cpu_idx * 20 + 4)    # 预留4个给INQUEUE和DEQUEUE
            cpu_end = int(cpu_start) + 4         # 预留4个给k8s
            cpu_list = str(cpu_start) + '-' + str(cpu_end)

            worker_args.insert(0, "--physcpubind=" + cpu_list)
            worker_args.insert(0, "--membind=" + str(int(local_rank/2)))    # numa_node数量是8个
            args[local_rank] = tuple(worker_args)

        self._setup_local_watchdog(envs=envs)
        self._setup_healthcheck()

        # ... 中间代码 ...
        self._pcontext = start_processes(
            name=spec.role,
            entrypoint="numactl",    # [修改] 将原 entrypoint 替换为 numactl
            args=args,
            # ... 后面的参数 ...
```

#### B2. 修改 DataLoader 进程绑核
**文件路径**：`.../site-packages/torch/utils/data/_utils/worker.py`

```python
# ... 前面的代码 ...
        torch.multiprocessing._set_thread_name("pt_data_worker")

        # [修改] 全16卡 DataLoader 绑核逻辑
        import os
        local_rank = os.environ.get("LOCAL_RANK")
        start = int(local_rank)
        start_cpu = start * 20 + 9    # 预留8核 4个给dequeue 4个给k8s
        end_cpu = start_cpu + 7       # 预留7核给dataloader
        cpus = [i for i in range(start_cpu, end_cpu)]
        os.sched_setaffinity(0, cpus)

        torch.set_num_threads(1)
```

---

### 场景 C：毕昇编译镜像 (支持 ASCEND_RT_VISIBLE_DEVICES)
*此方案支持通过环境变量动态指定 NPU 卡，灵活性最高。*

#### C1. 宿主机绑核
同 [1. 宿主机绑核 (Host Binding)](#1-宿主机绑核-host-binding)。

#### C2. 修改 Python 进程与 Membind
**文件路径**：`.../site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py`

**第一步：在类中新增辅助函数**
```python
    def _get_npu_id_from_local_rank(self, local_rank, npu_visible_devices):
        npu_ids = [int(x.strip()) for x in npu_visible_devices.split(',')]
        npu_id = npu_ids[int(local_rank)]
        return npu_id
```

**第二步：修改 `def _start_workers(...)` 函数**
```python
# ... 前面的代码 ...
            worker_args = macros.substitute(worker_args, str(local_rank))
            worker_args.insert(0, spec.entrypoint)
            
            # [新增] 动态解析 NPU ID
            npu_visible_devices = os.getenv('ASCEND_RT_VISIBLE_DEVICES')
            if npu_visible_devices is None:
                real_npu_rank = local_rank
            else:
                real_npu_rank = self._get_npu_id_from_local_rank(local_rank, npu_visible_devices)

            # [新增] 根据真实 NPU Rank 计算绑核
            CPU_AFFINITY_MAP = [f"{4 + i * 20}-{8 + i * 20}" for i in range(16)]
            cpu_list = CPU_AFFINITY_MAP[int(real_npu_rank)]
            worker_args.insert(0, "--physcpubind=" + cpu_list)
            
            MEM_AFFINITY_MAP = [str(i // 2) for i in range(16)]
            mem_id = MEM_AFFINITY_MAP[int(real_npu_rank)]
            worker_args.insert(0, "--membind=" + mem_id) 

            args[local_rank] = tuple(worker_args)

        # ... 中间代码 ...
        self._pcontext = start_processes(
            name=spec.role,
            entrypoint="numactl",    # [修改] 替换为 numactl
            args=args,
            # ... 后面的参数 ...
```

#### C3. 修改 DataLoader 进程绑核
**文件路径**：`.../site-packages/torch/utils/data/_utils/worker.py`

**第一步：在文件顶部或函数外新增辅助函数**
```python
def _get_npu_id_from_local_rank(local_rank, npu_visible_devices):
    npu_ids = [int(x.strip()) for x in npu_visible_devices.split(',')]
    npu_id = npu_ids[int(local_rank)]
    return npu_id
```

**第二步：修改 `def _worker_loop(...)` 函数**
```python
# ... 前面的代码 ...
        torch.multiprocessing._set_thread_name("pt_data_worker")

        # [新增] 动态解析并绑核
        import os
        local_rank = os.getenv("LOCAL_RANK")
        npu_visible_devices = os.getenv('ASCEND_RT_VISIBLE_DEVICES')
        if npu_visible_devices is None:
            real_npu_rank = local_rank
        else:
            real_npu_rank = _get_npu_id_from_local_rank(local_rank, npu_visible_devices)

        CPU_AFFINITY_MAP = [list(range(9 + i * 20, 16 + i * 20)) for i in range(16)]
        cpus = CPU_AFFINITY_MAP[int(real_npu_rank)]
        os.sched_setaffinity(0, cpus)

        torch.set_num_threads(1)
```

#### C4. 修改启动脚本 (动态生成环境变量)
在你的训练启动 Bash 脚本中加入以下逻辑：

```bash
if [ "$CC" = "clang" ]; then
    FIRST_NPU_ID=0
    if [ -n "$ASCEND_RT_VISIBLE_DEVICES" ]; then
        FIRST_NPU_ID=$(echo $ASCEND_RT_VISIBLE_DEVICES | cut -d',' -f1)
    fi
    
    CPU_AFFINITY_VALUE="CPU_AFFINITY_CONF=1"
    NPU_ID=${FIRST_NPU_ID}
    for ((i=0; i<GPUS; i++)); do
        start=$((16 + 20 * ${NPU_ID}))
        end=$((19 + 20 * ${NPU_ID}))
        CPU_AFFINITY_VALUE="${CPU_AFFINITY_VALUE},npu${NPU_ID}:${start}-${end}"
        NPU_ID=$((NPU_ID + 1))
    done
    export "${CPU_AFFINITY_VALUE}"
else
    export CPU_AFFINITY_CONF=1
fi
```

---

## 3. 环境变量与配置优化

### 绑核环境变量 (手动配置时生效)
如果你没有使用上述的启动脚本动态生成，可以手动 export：

```bash
# 未使用卡绑核 (绑后 8 卡)
export CPU_AFFINITY_CONF=1,npu0:176-179,npu1:196-199,npu2:216-219,npu3:236-239,npu4:256-259,npu5:276-279,npu6:296-299,npu7:316-319

# 绑 16 卡
export CPU_AFFINITY_CONF=1,npu0:16-19,npu1:36-39,npu2:56-59,npu3:76-79,npu4:96-99,npu5:116-119,npu6:136-139,npu7:156-159,npu8:176-179,npu9:196-199,npu10:216-219,npu11:236-239,npu12:256-259,npu13:276-279,npu14:296-299,npu15:316-319
```

### 其他性能优化环境变量
```bash
export ACLNN_CACHE_LIMIT=1000000
export OMP_NUM_THREADS=1
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_INTRA_PCIE_ENABLE=0
export HCCL_BUFFSIZE=512
export DYNAMO_CACHE_SIZE_LIMIT=8
export HCCL_OP_EXPANSION_MODE='AIV'
export LD_PRELOAD=/usr/local/lib/libjemalloc.so:$LD_PRELOAD
```

### 其他代码级优化
**1. 修改模型 Wrapper 配置**
在使用的配置文件内（如 `projects/e2e/configs/.../config_base_newmap_...py`）添加：
```python
model_wrapper_cfg = dict(
    bucket_cap_mb=208,
)
```

**2. 修改训练入口**
在 `tools/train.py` 的 `main` 函数内添加：
```python
torch.distributed._DEFAULT_FIRST_BUCKET_BYTES=208
```
