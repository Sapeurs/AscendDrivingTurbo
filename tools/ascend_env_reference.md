# 昇腾 NPU 训练环境变量参考文档

> 适用范围：华为昇腾（Ascend）NPU + PyTorch NPU + CANN 的智能驾驶训练场景。
> 本文档汇总 `AscendDrivingTurbo` 仓库中实际使用的环境变量，并补充常见关联变量，
> 给出含义、取值、使用场景、组合使用与冲突关系。

---

## 一、环境变量分类总览

| 分类 | 变量数 | 作用域 |
|------|--------|--------|
| 性能优化 | 5 | 算子编译/调度/CPU绑核 |
| 内存管理 | 2 | 显存分配/复用 |
| HCCL 通信 | 4 | 集合通信超时/端口/白名单 |
| RDMA 通信 | 4 | RDMA 超时/重试/优先级 |
| 设备控制 | 3 | 可见设备/同步启动 |
| 分布式基础 | 3 | 多进程协调 |
| 调试与日志 | 4 | 日志/事件/算子下发（补充） |

---

## 二、性能优化类

### 1. ACLNN_CACHE_LIMIT
- **含义**：ACLNN（Ascend Computing Language Neural Network）算子缓存上限，缓存已编译算子，减少重复编译开销。
- **取值**：整数，范围 `[1, 10000000]`，默认 `10000`。
- **使用场景**：端到端模型算子种类多、shape 变化频繁时调大；计算密集型（如 QCNet）可用 `500000`。
- **项目取值**：`dist_train.sh`=100000，QCNet=500000。
- **注意**：值越大占用内存越多，过小会频繁触发编译降低吞吐。

### 2. ASCEND_ENHANCE_ENABLE
- **含义**：启用昇腾硬件增强功能，充分利用 NPU 特性（如特定指令加速）。
- **取值**：`0`=关闭（默认），`1`=启用。
- **使用场景**：生产训练开启以获得额外性能增益，需 CANN 8.0+ 支持。
- **注意**：旧版 CANN 可能不支持，不支持的版本会被忽略（向后兼容）。

### 3. TASK_QUEUE_ENABLE
- **含义**：任务队列优化，控制 NPU 任务下发与调度模式。
- **取值**：`0`=关闭，`1`=开启任务队列，`2`=流水优化（推荐）。
- **使用场景**：训练默认 `2`，通过流水线化减少 kernel launch 开销。
- **项目取值**：`dist_train.sh`/QCNet=2，`debug` 场景=0。
- **注意**：与 `ASCEND_LAUNCH_BLOCKING=1` 冲突（详见冲突表）。

### 4. CPU_AFFINITY_CONF
- **含义**：CPU 绑核配置，将进程绑定到特定 CPU 核，降低调度抖动。
- **取值**：`0`=关闭（默认），`1`=粗粒度绑核，`2`=细粒度绑核。
- **使用场景**：性能极致调优（QCNet 用 `1`）；多卡训练降低 CPU-NPU 调度延迟。
- **注意**：容器内若已由框架绑核，重复绑核可能冲突或无效。

### 5. LD_PRELOAD
- **含义**：预加载动态链接库，常用于替换默认内存分配器为 `tcmalloc`。
- **取值**：库文件路径，如 `/usr/local/lib/libtcmalloc.so.4`。
- **使用场景**：多线程高频分配/释放场景，降低内存分配锁竞争。
- **注意**：库文件必须存在，否则进程启动失败；与 `jemalloc`/`valgrind` 等互斥。

---

## 三、内存管理类

### 6. PYTORCH_NPU_ALLOC_CONF
- **含义**：PyTorch NPU 显存分配策略（类似 `PYTORCH_CUDA_ALLOC_CONF`）。
- **取值**：`expandable_segments:True`（推荐）/`False`，可附加逗号分隔选项。
- **使用场景**：训练/推理通用，减少显存碎片，缓解大 batch size 下的 OOM。
- **项目取值**：所有训练脚本统一 `expandable_segments:True`。
- **注意**：极端情况可能增加内存管理复杂度，需监控碎片化。

### 7. MULTI_STREAM_MEMORY_REUSE
- **含义**：多流内存复用，降低多流并发时的显存占用峰值。
- **取值**：`0`=关闭（默认），`1`=启用。
- **使用场景**：多任务并发训练（端到端 BEV/PV/LiDAR 多任务场景）。
- **注意**：与同步启动模式配合意义不大。

---

## 四、HCCL 通信类

### 8. HCCL_EXEC_TIMEOUT
- **含义**：HCCL 集合通信执行超时时间（秒），超时则判定通信失败。
- **取值**：整数，`0`=禁用超时，默认 1800。
- **使用场景**：长时间训练设 `7200`；通信压测设 `0`（禁用）。
- **项目取值**：训练=7200，压测=0。
- **注意**：训练场景不可设 `0`，否则无法发现真实通信故障。

### 9. HCCL_CONNECT_TIMEOUT
- **含义**：HCCL 建链超时时间（秒），应对大规模集群启动延迟。
- **取值**：整数 `>0`，默认 1800，训练建议 7200。
- **使用场景**：多节点集群建链慢时调大。
- **注意**：多节点必须所有节点一致。

### 10. HCCL_IF_BASE_PORT
- **含义**：HCCL 通信起始端口，固定端口便于防火墙配置与网络监控。
- **取值**：整数 `[0, 65535]`，`0`=系统分配。
- **使用场景**：多节点训练固定为 64001；同节点多任务并行需分配不同端口。
- **注意**：多节点不一致会导致建链失败。

### 11. HCCL_WHITELIST_DISABLE
- **含义**：禁用 HCCL 白名单校验。
- **取值**：`0`=启用白名单（默认），`1`=禁用。
- **使用场景**：通信压测/调试，避免白名单阻断测试连接。

---

## 五、RDMA 通信类

### 12. HCCL_RDMA_TIMEOUT
- **含义**：RDMA 单次操作超时时间（秒）。
- **取值**：整数，默认 60，高负载建议 20。
- **使用场景**：RDMA 高负载网络，平衡响应速度与稳定性。

### 13. HCCL_RDMA_RETRY_CNT
- **含义**：RDMA 操作失败重试次数，应对网络抖动。
- **取值**：整数 `[0, 20]`，默认 3，训练建议 7。
- **使用场景**：提升 RDMA 容错能力。

### 14. HCCL_RDMA_TC
- **含义**：RDMA Traffic Class，影响路由优先级（QoS）。
- **取值**：整数 `[0, 255]`，训练用 132（低延迟优先级）。
- **使用场景**：大规模分布式训练优化 RDMA 路由。
- **注意**：依赖集群网络 QoS 配置，部分集群可能无效果。

### 15. HCCL_RDMA_SL
- **含义**：RDMA Service Level，与 TC 配合标识服务等级。
- **取值**：整数 `[0, 15]`，训练用 4。
- **使用场景**：大规模分布式训练，需与 TC 组合使用。

---

## 六、设备控制类

### 16. ASCEND_RT_VISIBLE_DEVICES
- **含义**：可见 NPU 设备 ID 列表（逗号分隔），用于设备隔离。
- **取值**：如 `0`、`0,1,2,3`。
- **使用场景**：单卡推理（`0`）；多卡训练隔离设备。
- **注意**：需与 `ASCEND_DEVICE_ID` 配合，且 ID 必须在可见集合内。

### 17. ASCEND_DEVICE_ID
- **含义**：当前进程使用的 NPU 设备 ID。
- **取值**：整数 `[0, 63]`。
- **使用场景**：单卡脚本指定当前设备。
- **注意**：必须在 `ASCEND_RT_VISIBLE_DEVICES` 可见集合内，否则找不到设备。

### 18. ASCEND_LAUNCH_BLOCKING
- **含义**：同步启动模式，算子立即执行（类似 `CUDA_LAUNCH_BLOCKING`）。
- **取值**：`0`=异步（默认），`1`=同步。
- **使用场景**：调试/推理定位问题；生产推理可关闭提升吞吐。
- **注意**：与异步优化（TASK_QUEUE_ENABLE）冲突，会大幅降低性能。

---

## 七、分布式基础类

### 19. LOCAL_RANK
- **含义**：当前节点内的进程序号。
- **取值**：整数，由 `torch.distributed.launch` 自动注入。
- **使用场景**：设置 NPU 设备 `torch.npu.set_device(local_rank)`。
- **注意**：一般无需手动设置。

### 20. MASTER_ADDR
- **含义**：分布式训练主节点地址。
- **取值**：IP 或主机名，默认 `127.0.0.1`。
- **使用场景**：多节点训练，所有 worker 指向同一主节点。
- **注意**：所有节点必须一致。

### 21. MASTER_PORT
- **含义**：分布式训练主节点通信端口。
- **取值**：整数 `[1024, 65535]`，默认 29500。
- **使用场景**：同节点多任务并行需分配不同端口避免冲突。

---

## 八、调试与日志类（补充）

### 22. ASCEND_SLOG_PRINT_TO_STDOUT
- **含义**：控制 CACL 日志是否输出到 stdout。
- **取值**：`0`=关闭，`1`=开启。
- **使用场景**：调试时查看详细日志。

### 23. ASCEND_GLOBAL_EVENT_DISABLE
- **含义**：控制算子下发事件是否记录。
- **取值**：`0`=记录，`1`=禁用。
- **使用场景**：性能压测时关闭以减少开销。

### 24. HCCL_LOG_LEVEL
- **含义**：HCCL 日志级别。
- **取值**：`error`/`warn`/`info`/`debug`。
- **使用场景**：通信故障排查时调高级别。

### 25. ASCEND_TOOLKIT_HOME
- **含义**：CANN 工具包安装路径。
- **使用场景**：多版本 CANN 切换，常通过 `set_env.sh` 设置。

---

## 九、组合使用指南

以下变量需**组合配置**才能发挥效果：

| 组合 | 成员 | 说明 |
|------|------|------|
| RDMA 容错 | `HCCL_RDMA_TIMEOUT` + `HCCL_RDMA_RETRY_CNT` | 超时与重试配合，构成 RDMA 容错策略 |
| RDMA 优先级 | `HCCL_RDMA_TC` + `HCCL_RDMA_SL` | TC 与 SL 共同标识 QoS 优先级，必须配套 |
| HCCL 双超时 | `HCCL_EXEC_TIMEOUT` + `HCCL_CONNECT_TIMEOUT` | 建链+执行双保险，长时间训练必须同时设 |
| 单卡设备 | `ASCEND_RT_VISIBLE_DEVICES` + `ASCEND_DEVICE_ID` | VISIBLE 限定可见集，DEVICE_ID 选当前卡 |
| 性能组合 | `TASK_QUEUE_ENABLE=2` + `CPU_AFFINITY_CONF=1` | 任务队列流水 + CPU 绑核，最大化吞吐 |
| 内存组合 | `LD_PRELOAD` + `PYTORCH_NPU_ALLOC_CONF` | 分配器替换 + 显存策略，降低分配与碎片开销 |
| 多任务隔离 | `HCCL_IF_BASE_PORT` + `MASTER_PORT` | 端口隔离，避免同节点多任务通信冲突 |

---

## 十、冲突与互斥关系

以下变量组合会冲突或互斥，需避免同时使用：

| 变量 A | 变量 B | 冲突原因 |
|--------|--------|----------|
| `ASCEND_LAUNCH_BLOCKING=1` | `TASK_QUEUE_ENABLE=2` | 同步启动破坏流水线优化，性能大幅下降；仅调试场景用 |
| `ASCEND_LAUNCH_BLOCKING=1` | `MULTI_STREAM_MEMORY_REUSE=1` | 同步模式下多流复用失去意义，甚至冲突 |
| `HCCL_EXEC_TIMEOUT=0` | 生产长超时配置 | 0 禁用超时，无法发现真实通信故障，训练不可用 |
| `LD_PRELOAD=tcmalloc` | `jemalloc`/`valgrind` | 多个分配器同时预加载会冲突或失效 |
| `CPU_AFFINITY_CONF≠0` | 容器框架已绑核 | 重复绑核可能冲突或互相覆盖 |
| `ASCEND_DEVICE_ID` 不在 VISIBLE_DEVICES 中 | `ASCEND_RT_VISIBLE_DEVICES` | 设备不可见会导致找不到设备错误 |

---

## 十一、场景推荐配置

对应 `ascend_env_runner.py` 的 5 个预设：

| 场景 | 关键变量 | 适用 |
|------|----------|------|
| **train** 标准训练 | TASK_QUEUE=2, ACLNN=100000, 全套 RDMA/HCCL 超时 | 长时间端到端训练 |
| **perf** 性能调优 | 在 train 基础上加 CPU_AFFINITY=1, LD_PRELOAD, ACLNN=500000 | 计算密集型模型 |
| **bench** 通信压测 | HCCL_EXEC_TIMEOUT=0, WHITELIST_DISABLE=1 | HCCL 通信压力测试 |
| **inference** 单卡推理 | VISIBLE_DEVICES=0, LAUNCH_BLOCKING=1 | 模型推理与问题定位 |
| **debug** 调试 | LAUNCH_BLOCKING=1, TASK_QUEUE=0 | 算子与通信问题定位 |

使用方式：
```bash
# 生成对应场景的 source 脚本
python tools/ascend_env_runner.py dump train -o env_train.sh
source env_train.sh
# 诊断当前环境是否与预设一致
python tools/ascend_env_runner.py diagnose train
```

---

## 十二、风险与注意事项

1. **CANN 版本兼容**：部分变量（如 `ASCEND_ENHANCE_ENABLE`）需 CANN 8.0+，旧版会被忽略。
2. **多节点一致性**：`HCCL_IF_BASE_PORT`、`MASTER_ADDR`、`MASTER_PORT`、RDMA 参数必须在所有节点保持一致，否则建链失败。
3. **取值范围校验**：超范围值可能导致 NPU 运行时异常，使用 `diagnose` 命令可自动校验。
4. **跨场景取值差异**：`ACLNN_CACHE_LIMIT` 在 train=100000、perf=500000，是场景差异而非错误，避免在错误场景套用。
5. **生产环境关闭调试变量**：`ASCEND_LAUNCH_BLOCKING`、`HCCL_LOG_LEVEL=debug` 在生产环境会拖慢训练。
