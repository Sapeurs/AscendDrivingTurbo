# AscendDrivingTurbo 工具集

本目录提供昇腾 NPU 智能驾驶训练相关的通用工具，围绕**训练环境变量优化**构建了完整工具链。

## 工具总览

| 文件 | 类型 | 用途 |
|------|------|------|
| `ascend_env_core.py` | Python 核心库 | 环境变量元数据/场景预设/健康检查/诊断/快照/匹配 |
| `ascend_env_runner.py` | Python CLI | 环境变量管理命令行入口（11 个子命令） |
| `ascend_preflight_check.sh` | Shell | 训练前环境预检（10 项检查） |
| `ascend_env_reference.md` | 文档 | 环境变量参考文档（可由 `gen-doc` 自动生成） |
| `test_ascend_env.py` | 测试 | 核心逻辑单元测试（28 项） |
| `device_check.py` | Python | NPU/CUDA 设备可用性检测 |
| `func_diff_core.py` | Python | 函数差异检测核心 |
| `func_diff_runner.py` | Python | 函数差异检测执行器 |
| `train_profiler.py` | Python 训练插桩 | NPU 训练性能采集（torch_npu Profiler，环境变量零侵入开关） |
| `precision_debugger.py` | Python 训练插桩 | msprobe 精度数据采集（精度比对 dump，环境变量零侵入开关） |
| `precision_debugger_config.json` | 配置 | 精度采集基础配置（`precision_debugger.py` 默认加载） |
| `loss_graph_check.py` | Python 训练插桩 | 分布式 Loss 一致性检测（反向断图 / 前向 loss 缺失，定位各 rank 分支不一致问题） |

## 快速开始

### 1. 训练前预检（推荐第一步）
```bash
# 默认全量检查
./tools/ascend_preflight_check.sh

# 对齐训练场景预设
./tools/ascend_preflight_check.sh train
```
退出码：`0`=就绪 / `1`=有警告 / `2`=有错误（不建议启动训练）。

### 2. 应用场景预设
```bash
# 导出标准训练预设为 source 脚本
python tools/ascend_env_runner.py dump train -o env_train.sh
source env_train.sh

# 应用后验证
python tools/ascend_env_runner.py diagnose train
```

### 3. 诊断当前环境
```bash
# 对比指定场景预设
python tools/ascend_env_runner.py diagnose train

# 全量健康检查（所有已登记变量）
python tools/ascend_env_runner.py diagnose --all
```
输出状态：`OK`=正确 / `WARN`=可优化 / `ERROR`=错误 / `UNSET`=未设置。

### 4. 训练过程插桩（性能 / 精度 / 断图检测）

三个插桩工具均由环境变量驱动，未设置对应变量时自动关闭，对训练零侵入，可长期留在训练脚本中。

```bash
# 性能采集：level 0~3 控制调用栈/内存/算子形状，结果用 MindStudio Insight 分析
NPU_PROFILER_DIR=./prof_data NPU_PROFILER_LEVEL=2 bash train.sh

# 精度采集：dump 指定 step 的算子输入输出，配合 msprobe 比对脚本定位精度问题
NPU_PRECISION_DUMP_PATH=./dump_data NPU_PRECISION_DUMP_STEP=0,5,10 bash train.sh

# Loss 一致性检测：检测各 rank 间的反向断图 / 前向 loss 缺失问题，
# 定位数据或计算分支不一致（BROKEN 不必然卡死，共享参数时反向可完成，
# 但通常意味着业务逻辑不严谨，建议排查）
NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100 bash train.sh
```

训练脚本中的插入位置（详见各文件 docstring）：

```python
from train_profiler import init_npu_profiler
from precision_debugger import init_npu_precision_debugger
from loss_graph_check import check_loss_graph_consistency

prof = init_npu_profiler()                    # 未设置环境变量时返回 None
debugger = init_npu_precision_debugger(model)
if prof is not None: prof.start()
if debugger is not None: debugger.start()

for iter_count, batch in enumerate(dataloader):
    loss_dict = forward_and_compute_loss(model, batch)  # 前向 + loss 计算
    # Loss 一致性检测：须在反向传播前调用（此时各 rank 的 gradFn 已生成）
    check_loss_graph_consistency(loss_dict, loss_module_map, rank, world_size, iter_count)
    backward_and_update(loss_dict)                      # 反向 + 参数更新
    if prof is not None: prof.step()
    if debugger is not None: debugger.step()

if prof is not None: prof.stop()
if debugger is not None: debugger.stop()
```

## 命令清单

`ascend_env_runner.py` 子命令：

| 命令 | 功能 |
|------|------|
| `list` | 列出所有环境变量元数据（分类/默认值/约束/说明） |
| `profiles` | 列出场景预设（train/perf/bench/inference/debug） |
| `diagnose [profile] [--all]` | 诊断环境变量 + 冲突/组合检测 + 修复建议 |
| `dump <profile> -o` | 导出预设为可 source 的 shell 脚本 |
| `apply <profile>` | 应用预设到当前进程并生成 source 脚本 |
| `diff` | 检测跨场景取值不一致 |
| `snapshot [-l label]` | 保存当前环境快照为 JSON |
| `compare <s1> <s2>` | 对比两个快照差异（训练复盘） |
| `match [-n N]` | 自动匹配最接近的场景预设 |
| `export <name>` | 当前环境导出为自定义 JSON 预设 |
| `gen-doc [-o file]` | 从元数据自动生成参考文档 |

## 典型工作流

### 工作流 A：标准化训练环境
```bash
1. ./tools/ascend_preflight_check.sh train      # 预检
2. python tools/ascend_env_runner.py dump train -o env_train.sh
3. source env_train.sh                          # 应用预设
4. python tools/ascend_env_runner.py diagnose train  # 验证
5. bash train/e2e/tools/dist_train.sh <config> 8  # 启动训练
```

### 工作流 B：训练问题复盘
```bash
# 训练前保存基线快照
python tools/ascend_env_runner.py snapshot -l baseline

# 训练出问题后，保存当前快照并对比
python tools/ascend_env_runner.py snapshot -l after_crash
python tools/ascend_env_runner.py compare snapshots/snapshot_baseline_*.json snapshots/snapshot_after_crash_*.json
```

### 工作流 C：识别当前环境所属场景
```bash
python tools/ascend_env_runner.py match
# 输出最匹配的预设及差异项
```

### 工作流 D：团队配置共享
```bash
# 调试好的环境导出为预设，分享给团队
python tools/ascend_env_runner.py export team_train -d "团队标准训练配置"
# 团队成员 source 对应脚本复用
```

## 环境变量覆盖范围

工具登记 **21 个**核心昇腾环境变量，覆盖 7 大分类：

- **性能优化**（5）：ACLNN_CACHE_LIMIT、ASCEND_ENHANCE_ENABLE、TASK_QUEUE_ENABLE、CPU_AFFINITY_CONF、LD_PRELOAD
- **内存管理**（2）：PYTORCH_NPU_ALLOC_CONF、MULTI_STREAM_MEMORY_REUSE
- **HCCL 通信**（4）：HCCL_EXEC_TIMEOUT、HCCL_CONNECT_TIMEOUT、HCCL_IF_BASE_PORT、HCCL_WHITELIST_DISABLE
- **RDMA 通信**（4）：HCCL_RDMA_TIMEOUT、HCCL_RDMA_RETRY_CNT、HCCL_RDMA_TC、HCCL_RDMA_SL
- **设备控制**（3）：ASCEND_RT_VISIBLE_DEVICES、ASCEND_DEVICE_ID、ASCEND_LAUNCH_BLOCKING
- **分布式基础**（3）：LOCAL_RANK、MASTER_ADDR、MASTER_PORT

完整说明见 [ascend_env_reference.md](./ascend_env_reference.md)。

## 场景预设

| 预设 | 变量数 | 适用 |
|------|--------|------|
| `train` | 12 | 标准分布式训练（平衡性能与稳定性） |
| `perf` | 14 | 性能极致调优（绑核+tcmalloc+大缓存） |
| `bench` | 3 | HCCL 通信压测（禁用超时/白名单） |
| `inference` | 4 | 单卡推理（固定设备+同步启动） |
| `debug` | 3 | 调试模式（关闭优化+同步执行） |

## 运行测试
```bash
python tools/test_ascend_env.py
```
预期：28 项测试全部通过。

## 设计原则

1. **登记表单一数据源**：环境变量元数据只在 `ENV_REGISTRY` 定义一次，文档由 `gen-doc` 自动生成，避免文档过期。
2. **场景预设可复用**：通过 `dump`/`apply`/`export` 实现配置的生成、应用、导出闭环。
3. **诊断驱动**：所有检查项均有明确的 OK/WARN/ERROR/UNSET 状态和修复建议。
4. **无第三方依赖**：核心模块仅用 Python 标准库，可在无 NPU 环境运行（优雅降级）。
5. **与现有项目集成**：预检脚本可调用 Python 诊断，覆盖 CANN/设备/端口/依赖等训练前检查。
