# HCCL 通信原语压测工具

本工具用于在华为昇腾 NPU 集群上对 HCCL 通信原语进行性能压测，支持多种集合通信操作、数据类型和消息大小的性能测试。

## 背景

在 QR 客户现场，分布式训练任务偶发性地卡在首个通信算子 `broadcast` 上，导致训练流程无法正常启动。该问题具有随机性和难以复现的特点，给问题定位带来了较大挑战。

为系统性地排查和验证 HCCL 通信链路的稳定性与性能表现，我们开发了本压测工具。通过对各类通信原语进行高频次、多规格的压力测试，帮助快速识别通信瓶颈、定位异常节点，并为现场问题复现提供可靠的诊断手段。

## 支持的通信原语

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

## 快速开始

### 基本用法

```bash
# 测试所有原语（默认配置）
bash train/tools/hccl_bench/run_hccl_stress.sh
```

### 指定原语

```bash
# 仅测试 all_reduce 和 all_gather
bash train/tools/hccl_bench/run_hccl_stress.sh --primitives all_reduce all_gather
```

### 指定数据类型

```bash
# 使用 fp16 数据类型
bash train/tools/hccl_bench/run_hccl_stress.sh --dtype fp16
```

支持的数据类型：`fp32`, `fp16`, `bf16`, `int32`, `int8`

### 自定义消息大小

```bash
# 指定 tensor 大小（元素个数）
bash train/tools/hccl_bench/run_hccl_stress.sh --sizes 1024 65536 1048576 16777216
```

### 调整迭代次数

```bash
# 200 次迭代，20 次预热
bash train/tools/hccl_bench/run_hccl_stress.sh --iterations 200 --warmup 20
```

### 输出 JSON 报告

```bash
# 保存结果到 JSON 文件
bash train/tools/hccl_bench/run_hccl_stress.sh --output report.json
```

### 多节点测试

```bash
# 2 节点，每节点 8 卡
NPUS=8 NNODES=2 NODE_RANK=0 MASTER_ADDR=192.168.1.100 bash train/tools/hccl_bench/run_hccl_stress.sh
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--primitives` | 全部 | 要测试的通信原语列表 |
| `--sizes` | 1K, 64K, 1M, 16M | tensor 大小（元素个数） |
| `--dtype` | fp32 | 数据类型 |
| `--iterations` | 100 | 测试迭代次数 |
| `--warmup` | 10 | 预热迭代次数 |
| `--backend` | hccl | 分布式后端 |
| `--device` | npu | 设备类型（npu/cuda/cpu） |
| `--output` | None | JSON 报告输出路径 |

## 环境变量

启动脚本会自动设置以下 HCCL 环境变量：

```bash
export HCCL_EXEC_TIMEOUT=0        # 执行超时时间
export HCCL_CONNECT_TIMEOUT=7200  # 连接超时时间
export HCCL_WHITELIST_DISABLE=1   # 禁用白名单
```

可通过环境变量配置节点信息：

```bash
NPUS=8              # 每节点 NPU 数量
NNODES=1            # 节点数量
NODE_RANK=0         # 当前节点 rank
PORT=29500          # 主节点端口
MASTER_ADDR=127.0.0.1  # 主节点地址
```

## 输出格式

### 控制台输出

```
======================================================================
HCCL Stress Test
  World Size : 8
  Backend    : hccl
  Device     : npu:0
  Dtype      : fp32
  Iterations : 100
  Warmup     : 10
======================================================================

[all_reduce] size=1024 (0.00 MB) ... avg=0.123ms  p50=0.120ms  p99=0.150ms  bw=0.03 GB/s
```

### 性能指标说明

| 指标 | 说明 |
|------|------|
| `avg` | 平均延迟（毫秒） |
| `min` | 最小延迟（毫秒） |
| `max` | 最大延迟（毫秒） |
| `p50` | 50% 分位延迟（毫秒） |
| `p95` | 95% 分位延迟（毫秒） |
| `p99` | 99% 分位延迟（毫秒） |
| `std` | 标准差（毫秒） |
| `BW` | 算法带宽（GB/s） |
| `Err` | 错误次数 |

### JSON 报告

```json
{
  "config": {
    "world_size": 8,
    "backend": "hccl",
    "dtype": "fp32",
    "iterations": 100,
    "warmup": 10
  },
  "results": [
    {
      "primitive": "all_reduce",
      "num_elements": 1024,
      "message_bytes": 4096,
      "avg_latency_ms": 0.123,
      "p50_latency_ms": 0.120,
      "p99_latency_ms": 0.150,
      "alg_bandwidth_gbs": 0.03,
      "error_count": 0
    }
  ]
}
```

## 测试示例

### 完整压测

```bash
bash train/tools/hccl_bench/run_hccl_stress.sh \
  --primitives all_reduce all_gather broadcast \
  --sizes 1024 65536 1048576 \
  --dtype fp16 \
  --iterations 200 \
  --warmup 20 \
  --output stress_report.json
```

### 快速验证

```bash
bash train/tools/hccl_bench/run_hccl_stress.sh \
  --primitives all_reduce \
  --sizes 1024 \
  --iterations 10 \
  --warmup 2
```

## 注意事项

1. 确保已正确安装华为昇腾 NPU 驱动和 CANN 工具包
2. 确保 PyTorch 已编译 HCCL 支持
3. `reduce_scatter` 和 `all_to_all` 要求 tensor 大小能被 world_size 整除
4. `send_recv` 至少需要 2 个进程
5. 建议在测试前关闭其他占用 NPU 的程序
