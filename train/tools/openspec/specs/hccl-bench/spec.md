# HCCL 通信原语压测工具规格说明

## ADDED Requirements

### Requirement: HCCL 通信原语压测类
框架 MUST 提供 `HCCLStressTest` 类，用于在华为昇腾 NPU 集群上对 HCCL 通信原语进行性能压测。该类 MUST 支持多种集合通信操作、数据类型和消息大小的性能测试。

#### Scenario: 初始化压测工具
- **WHEN** 用户创建 `HCCLStressTest` 实例并指定原语列表、tensor 大小、数据类型
- **THEN** 工具 MUST 初始化分布式进程组，设置设备，并准备压测环境

#### Scenario: 执行全量压测
- **WHEN** 调用 `run()` 方法
- **THEN** 工具 MUST 依次对每种原语、每种 tensor 大小执行指定次数的压测迭代，并收集延迟数据

### Requirement: 支持的通信原语
工具 MUST 支持以下 8 种 HCCL 通信原语：

| 原语 | 说明 |
|------|------|
| `all_reduce` | 全归约（所有进程数据求和） |
| `all_gather` | 全收集（收集所有进程数据） |
| `reduce_scatter` | 归约分散（先归约后分散） |
| `broadcast` | 广播（从源进程广播到所有进程） |
| `reduce` | 归约（归约到目标进程） |
| `all_to_all` | 全交换（所有进程间数据交换） |
| `send_recv` | 点对点发送接收 |
| `barrier` | 同步屏障 |

#### Scenario: 指定原语子集
- **WHEN** 用户通过 `--primitives` 参数指定部分原语
- **THEN** 工具 MUST 仅测试指定的原语

#### Scenario: 原语约束检查
- **WHEN** `reduce_scatter` 或 `all_to_all` 的 tensor 大小不能被 world_size 整除
- **THEN** 工具 MUST 自动跳过不合法的 tensor 大小

### Requirement: 数据类型支持
工具 MUST 支持以下数据类型：`fp32`、`fp16`、`bf16`、`int32`、`int8`。

#### Scenario: 指定数据类型
- **WHEN** 用户通过 `--dtype fp16` 指定数据类型
- **THEN** 工具 MUST 使用对应的 torch dtype 创建测试 tensor，并正确计算消息大小

### Requirement: 性能指标统计
工具 MUST 对每种原语的每次测试收集以下性能指标：
- 平均延迟（avg）、最小延迟（min）、最大延迟（max）
- P50、P95、P99 分位延迟
- 标准差（std）
- 算法带宽（Algorithm Bandwidth, GB/s）
- 总线带宽（Bus Bandwidth, GB/s）
- 吞吐量（Throughput, Gbps）
- 错误次数

#### Scenario: 计算总线带宽
- **WHEN** 原语为 `all_reduce`、`reduce_scatter`、`all_gather` 或 `all_to_all`
- **THEN** 工具 MUST 使用公式 `bus_bw = alg_bw * 2 * (N-1) / N` 计算总线带宽

#### Scenario: 统计分位延迟
- **WHEN** 完成所有迭代后
- **THEN** 工具 MUST 对延迟数据进行排序并计算 P50、P95、P99 分位值

### Requirement: 预热机制
工具 MUST 在正式测试前执行预热迭代，以消除首次通信的冷启动影响。

#### Scenario: 预热迭代
- **WHEN** 开始某种原语和 tensor 大小的测试
- **THEN** 工具 MUST 先执行 `warmup` 次预热迭代（不计入统计），再执行 `iterations` 次正式测试

### Requirement: 报告输出
工具 MUST 支持控制台表格输出和 JSON 文件输出两种报告格式。

#### Scenario: 控制台报告
- **WHEN** 压测完成后
- **THEN** 工具 MUST 在 rank 0 上打印包含所有原语、所有 tensor 大小的性能指标表格

#### Scenario: JSON 报告
- **WHEN** 用户通过 `--output report.json` 指定输出路径
- **THEN** 工具 MUST 将配置信息和所有测试结果（不含原始延迟数据）保存为 JSON 文件

### Requirement: 分布式启动脚本
工具 MUST 提供 `run_hccl_stress.sh` 启动脚本，支持通过环境变量配置节点信息。

#### Scenario: 单节点测试
- **WHEN** 用户执行 `bash run_hccl_stress.sh`
- **THEN** 脚本 MUST 使用 `torch.distributed.launch` 启动 8 卡压测

#### Scenario: 多节点测试
- **WHEN** 用户设置 `NNODES=2 NODE_RANK=1 MASTER_ADDR=192.168.1.100`
- **THEN** 脚本 MUST 在多节点环境下启动分布式压测

### Requirement: HCCL 环境变量配置
启动脚本 MUST 自动设置以下 HCCL 环境变量：
- `HCCL_EXEC_TIMEOUT=0`：禁用执行超时
- `HCCL_CONNECT_TIMEOUT=7200`：连接超时 7200 秒
- `HCCL_WHITELIST_DISABLE=1`：禁用白名单

#### Scenario: 长时间压测
- **WHEN** 压测持续时间较长
- **THEN** HCCL 环境变量 MUST 确保通信不会因超时而中断

## MODIFIED Requirements

N/A - 这是一个新工具，没有需要修改的先前需求。

## REMOVED Requirements

N/A - 这是一个新工具，没有需要移除的先前需求。
