# 昇腾 NPU 训练环境变量参考文档（自动生成）

> 本文档由 `ascend_env_runner.py gen-doc` 从 ENV_REGISTRY 自动生成，共 21 项变量。

## 一、环境变量分类总览

| 分类 | 变量数 |
|------|--------|
| 性能优化 | 5 |
| 内存管理 | 2 |
| HCCL 通信 | 4 |
| RDMA 通信 | 4 |
| 设备控制 | 3 |
| 分布式基础 | 3 |

## 二、环境变量详情

### 性能优化

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `ACLNN_CACHE_LIMIT` | `10000` | 范围: [1, 10000000] | ACLNN 算子缓存上限，减少重复编译开销 | train, perf, inference |
| `ASCEND_ENHANCE_ENABLE` | `0` | 枚举: ['0', '1'] | 启用昇腾硬件增强功能，充分利用 NPU 特性 | train, perf |
| `TASK_QUEUE_ENABLE` | `0` | 枚举: ['0', '1', '2'] | 任务队列优化，提升算子调度效率 | train, perf |
| `CPU_AFFINITY_CONF` | `0` | 枚举: ['0', '1', '2'] | CPU 绑核配置，降低 CPU-NPU 调度抖动 | perf |
| `LD_PRELOAD` | `` | 文件存在性校验 | 预加载内存分配库（如 tcmalloc），加速多线程内存分配 | perf, train |

### 内存管理

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `PYTORCH_NPU_ALLOC_CONF` | `` | 格式校验 | PyTorch NPU 显存分配策略 | train, perf, inference |
| `MULTI_STREAM_MEMORY_REUSE` | `0` | 枚举: ['0', '1'] | 多流内存复用，降低显存占用峰值 | train, perf |

### HCCL 通信

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `HCCL_EXEC_TIMEOUT` | `1800` | 范围: [0, 2147483647] | HCCL 集合通信执行超时时间（秒） | train, perf, bench |
| `HCCL_CONNECT_TIMEOUT` | `1800` | 范围: [1, 2147483647] | HCCL 集合通信建链超时时间（秒） | train, perf, bench |
| `HCCL_IF_BASE_PORT` | `0` | 范围: [0, 65535] | HCCL 通信起始端口，固定端口便于防火墙配置 | train, perf |
| `HCCL_WHITELIST_DISABLE` | `0` | 枚举: ['0', '1'] | 禁用 HCCL 白名单校验 | bench |

### RDMA 通信

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `HCCL_RDMA_TIMEOUT` | `60` | 范围: [1, 3600] | RDMA 单次操作超时时间（秒） | train, perf |
| `HCCL_RDMA_RETRY_CNT` | `3` | 范围: [0, 20] | RDMA 操作失败重试次数 | train, perf |
| `HCCL_RDMA_TC` | `0` | 范围: [0, 255] | RDMA Traffic Class，影响路由优先级 | train, perf |
| `HCCL_RDMA_SL` | `0` | 范围: [0, 15] | RDMA Service Level | train, perf |

### 设备控制

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `ASCEND_RT_VISIBLE_DEVICES` | `` | - | 可见 NPU 设备 ID 列表（逗号分隔） | inference, debug, train |
| `ASCEND_DEVICE_ID` | `0` | 范围: [0, 63] | 当前进程使用的 NPU 设备 ID | inference, debug |
| `ASCEND_LAUNCH_BLOCKING` | `0` | 枚举: ['0', '1'] | 同步启动模式，算子立即执行 | inference, debug |

### 分布式基础

| 变量 | 默认值 | 约束 | 说明 | 场景 |
|------|--------|------|------|------|
| `LOCAL_RANK` | `0` | 范围: [0, 511] | 当前节点内的进程序号 | train, perf |
| `MASTER_ADDR` | `127.0.0.1` | - | 分布式训练主节点地址 | train, perf |
| `MASTER_PORT` | `29500` | 范围: [1024, 65535] | 分布式训练主节点通信端口 | train, perf |

## 三、场景预设

### train
> 标准分布式训练：平衡性能与稳定性，适合长时间端到端训练

| 变量 | 取值 |
|------|------|
| `ACLNN_CACHE_LIMIT` | `100000` |
| `ASCEND_ENHANCE_ENABLE` | `1` |
| `TASK_QUEUE_ENABLE` | `2` |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` |
| `MULTI_STREAM_MEMORY_REUSE` | `1` |
| `HCCL_EXEC_TIMEOUT` | `7200` |
| `HCCL_CONNECT_TIMEOUT` | `7200` |
| `HCCL_RDMA_TIMEOUT` | `20` |
| `HCCL_RDMA_RETRY_CNT` | `7` |
| `HCCL_RDMA_TC` | `132` |
| `HCCL_RDMA_SL` | `4` |
| `HCCL_IF_BASE_PORT` | `64001` |
注意: 对应 dist_train.sh 当前默认配置，是大规模训练的推荐基线

### perf
> 性能极致调优：在 train 基础上启用绑核、tcmalloc、更大算子缓存

| 变量 | 取值 |
|------|------|
| `ACLNN_CACHE_LIMIT` | `500000` |
| `ASCEND_ENHANCE_ENABLE` | `1` |
| `TASK_QUEUE_ENABLE` | `2` |
| `CPU_AFFINITY_CONF` | `1` |
| `LD_PRELOAD` | `/usr/local/lib/libtcmalloc.so.4` |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` |
| `MULTI_STREAM_MEMORY_REUSE` | `1` |
| `HCCL_EXEC_TIMEOUT` | `7200` |
| `HCCL_CONNECT_TIMEOUT` | `7200` |
| `HCCL_RDMA_TIMEOUT` | `20` |
| `HCCL_RDMA_RETRY_CNT` | `7` |
| `HCCL_RDMA_TC` | `132` |
| `HCCL_RDMA_SL` | `4` |
| `HCCL_IF_BASE_PORT` | `64001` |
注意: 参考 QCNet train.sh；LD_PRELOAD 需确认 tcmalloc 库已安装

### bench
> 通信压测：禁用超时与白名单，用于 HCCL 通信压力测试

| 变量 | 取值 |
|------|------|
| `HCCL_EXEC_TIMEOUT` | `0` |
| `HCCL_CONNECT_TIMEOUT` | `7200` |
| `HCCL_WHITELIST_DISABLE` | `1` |
注意: 参考 run_hccl_stress.sh；HCCL_EXEC_TIMEOUT=0 表示禁用执行超时

### inference
> 单卡推理：最小化配置，固定设备，可选同步启动便于定位

| 变量 | 取值 |
|------|------|
| `ASCEND_RT_VISIBLE_DEVICES` | `0` |
| `ASCEND_DEVICE_ID` | `0` |
| `ASCEND_LAUNCH_BLOCKING` | `1` |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` |
注意: 参考 swin_inference.sh；生产推理可关闭 ASCEND_LAUNCH_BLOCKING 提升吞吐

### debug
> 调试模式：关闭性能优化，同步执行，便于定位算子与通信问题

| 变量 | 取值 |
|------|------|
| `ASCEND_LAUNCH_BLOCKING` | `1` |
| `TASK_QUEUE_ENABLE` | `0` |
| `ASCEND_RT_VISIBLE_DEVICES` | `0` |
注意: 关闭任务队列与异步优化，牺牲性能换取可调试性

## 四、组合使用规则

| 组合 | 成员 | 说明 |
|------|------|------|
| RDMA 容错 | `HCCL_RDMA_TIMEOUT`, `HCCL_RDMA_RETRY_CNT` | 超时与重试配合构成 RDMA 容错策略，建议同时设置 |
| RDMA 优先级 | `HCCL_RDMA_TC`, `HCCL_RDMA_SL` | Traffic Class 与 Service Level 共同标识 QoS 优先级，必须配套使用 |
| HCCL 双超时 | `HCCL_EXEC_TIMEOUT`, `HCCL_CONNECT_TIMEOUT` | 建链+执行双保险，长时间训练必须同时设置 |
| 单卡设备 | `ASCEND_RT_VISIBLE_DEVICES`, `ASCEND_DEVICE_ID` | VISIBLE_DEVICES 限定可见集，DEVICE_ID 选当前卡，需配合使用 |
| 性能组合 | `TASK_QUEUE_ENABLE`, `CPU_AFFINITY_CONF` | 任务队列流水 + CPU 绑核，最大化吞吐 |
| 内存组合 | `LD_PRELOAD`, `PYTORCH_NPU_ALLOC_CONF` | 分配器替换 + 显存策略，降低分配与碎片开销 |

## 五、冲突与互斥规则

| 规则 | 触发条件 | 说明 |
|------|----------|------|
| 同步启动与流水线优化冲突 | `ASCEND_LAUNCH_BLOCKING=1`, `TASK_QUEUE_ENABLE=2` | ASCEND_LAUNCH_BLOCKING=1 同步执行会破坏任务队列流水线优化，性能大幅下降，仅调试场景使用 |
| 同步启动与多流内存复用冲突 | `ASCEND_LAUNCH_BLOCKING=1`, `MULTI_STREAM_MEMORY_REUSE=1` | 同步模式下多流复用失去意义，可能产生冲突 |
| 训练场景禁用执行超时 | `HCCL_EXEC_TIMEOUT=0` | HCCL_EXEC_TIMEOUT=0 禁用执行超时，训练场景无法发现真实通信故障 |
| 多分配器预加载冲突 | preload_conflict | LD_PRELOAD 同时包含 tcmalloc/jemalloc 等多个分配器会冲突或失效 |
| 可见设备不含当前设备 ID | device_visibility | ASCEND_DEVICE_ID 不在 ASCEND_RT_VISIBLE_DEVICES 可见集合内，会导致找不到设备错误 |

## 六、场景推荐配置

| 场景 | 关键变量 | 适用 |
|------|----------|------|
| **train** | TASK_QUEUE=2, ACLNN=100000, 全套 RDMA/HCCL 超时 | 长时间端到端训练 |
| **perf** | train 基础 + CPU_AFFINITY=1, LD_PRELOAD, ACLNN=500000 | 计算密集型模型 |
| **bench** | HCCL_EXEC_TIMEOUT=0, WHITELIST_DISABLE=1 | HCCL 通信压力测试 |
| **inference** | VISIBLE_DEVICES=0, LAUNCH_BLOCKING=1 | 模型推理与问题定位 |
| **debug** | LAUNCH_BLOCKING=1, TASK_QUEUE=0 | 算子与通信问题定位 |

使用方式：
```bash
python tools/ascend_env_runner.py dump train -o env_train.sh
source env_train.sh
python tools/ascend_env_runner.py diagnose train
```

## 七、风险与注意事项

1. CANN 版本兼容：部分变量（如 ASCEND_ENHANCE_ENABLE）需 CANN 8.0+，旧版会被忽略。
2. 多节点一致性：HCCL_IF_BASE_PORT、MASTER_ADDR、MASTER_PORT、RDMA 参数必须在所有节点保持一致，否则建链失败。
3. 取值范围校验：超范围值可能导致 NPU 运行时异常，使用 diagnose 命令可自动校验。
4. 跨场景取值差异：ACLNN_CACHE_LIMIT 在 train=100000、perf=500000，是场景差异而非错误。
5. 生产环境关闭调试变量：ASCEND_LAUNCH_BLOCKING、HCCL_LOG_LEVEL=debug 在生产环境会拖慢训练。
