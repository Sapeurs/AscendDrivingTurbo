# CPU 绑核迭代优化自动化脚本

## 功能说明

此脚本自动化执行 CPU 绑核的多轮迭代优化，通过贪心搜索算法找出最优的 CPU 核心分配方案。

### 优化维度

脚本执行 4 轮迭代，每轮调整一个维度：

1. **第 1 轮**: DataLoader vs Python 核心比例
   - baseline_A: 4:4:6:6 (基线)
   - scheme_B: 4:4:4:8 (DL 减 2, Python 加 2)
   - scheme_C: 4:4:8:4 (DL 加 2, Python 减 2)

2. **第 2 轮**: 预留/enqueue 核心数优化
   - 基于第 1 轮最优方案
   - scheme_D: 预留减 2, DL 加 2
   - scheme_E: 预留减 2, Python 加 2

3. **第 3 轮**: NPU 核心数下调
   - 基于第 2 轮最优方案
   - scheme_F: NPU 减 2, DL 加 2
   - scheme_G: NPU 减 2, Python 加 2

4. **第 4 轮**: NPU 核心数上调
   - 基于第 3 轮最优方案
   - scheme_H: NPU 加 2, DL 减 2
   - scheme_I: NPU 加 2, Python 减 2

### 核心特性

- ✅ **自动化**: 一键执行所有方案，无需手动干预
- ✅ **进程清理**: 每个方案完成后自动清理进程，释放端口
- ✅ **容错处理**: 训练异常退出时自动跳过，继续下一个方案
- ✅ **详细日志**: 记录每个方案的执行过程和性能数据
- ✅ **灵活配置**: 支持环境变量和命令行参数配置

## 使用方法

### 1. 基本使用

```bash
# 复制脚本到项目根目录
cp run_binding_optimization.sh /path/to/your/project/

# 进入项目目录
cd /path/to/your/project

# 编辑脚本，修改项目配置部分
vim run_binding_optimization.sh

# 运行脚本
bash run_binding_optimization.sh
```

### 2. 配置参数

编辑脚本开头的配置部分：

```bash
# ============================================================================
# 项目配置（⚠️ 需要根据实际项目修改）
# ============================================================================

# 代码路径（项目根目录）
CODE_PATH="${CODE_PATH:-/path/to/your/project}"

# 训练启动命令（不含 nohup）
TRAIN_CMD="${TRAIN_CMD:-bash ./tools/dist_train.sh ./configs/model.py 8}"

# 绑核文件目录
BIND_CORE_DIR="${BIND_CORE_DIR:-$CODE_PATH/npu_plugin/bind_core_opt}"

# 报告输出目录
REPORT_DIR="${REPORT_DIR:-$CODE_PATH/binding_optimization_report}"
```

### 3. 环境变量配置

也可以通过环境变量配置：

```bash
export CODE_PATH=/path/to/project
export TRAIN_CMD="bash tools/train.sh"
export BIND_CORE_DIR=/path/to/bind_core_opt
export DIE_CPU_COUNT=20
export DIE_COUNT=16
export TRAIN_STEPS=100

bash run_binding_optimization.sh
```

## 输出文件

脚本执行完成后，在 `binding_optimization_report/` 目录生成以下文件：

```
binding_optimization_report/
├── results.csv              # 所有方案测试结果（CSV 格式）
├── final_report.md          # 最终优化报告（Markdown）
├── optimization_log.txt     # 详细优化日志
└── train_*.log              # 各方案训练日志
```

### results.csv 格式

```csv
scheme,reserved,npu,dl,python,avg_step_time,avg_data_time
baseline_A,4,4,6,6,2.27284,0.0884033
scheme_B,4,4,4,8,2.28538,0.0929611
...
```

### final_report.md 内容

- 全局最优方案配置
- 所有方案的对比表格
- 优化建议和推荐配置

## 注意事项

### 1. 前置条件

- ✅ 已完成 Phase 1-2（环境探测和绑核文件准备）
- ✅ `worker.py` 和 `local_elastic_agent.py` 已准备好
- ✅ 训练配置已设置 `log_interval=1`（单步日志）
- ✅ 训练命令可以正常启动

### 2. 训练步数

- 默认每个方案训练 100 步
- 统计 step 11-100 的性能（跳过前 10 步 warmup）
- 可通过 `TRAIN_STEPS` 参数调整

### 3. 端口冲突

- 默认使用端口 29505
- 脚本会自动清理进程并等待端口释放
- 如端口被占用，可通过 `TRAIN_PORT` 参数修改

### 4. 超时处理

- 默认最大超时时间 7200 秒（2 小时）
- 超时后强制停止训练，继续下一个方案
- 可通过 `MAX_TIMEOUT` 参数调整

### 5. 日志格式兼容

脚本支持多种日志格式：

```bash
# mmengine 格式
Epoch(train) [1][  50/100]

# 其他格式
iter: 50
```

如日志格式不匹配，需要修改脚本中的步数提取逻辑。

## 故障排查

### 问题 1: 训练进程异常退出

**原因**: 绑核配置错误或内存不足

**解决**:
- 检查绑核文件是否正确覆盖
- 检查环境变量配置
- 查看训练日志 `train_*.log` 中的错误信息

### 问题 2: 端口被占用

**原因**: 上一次训练未完全清理

**解决**:
```bash
# 手动清理进程
pkill -9 -f 'train.py'
pkill -9 -f 'torchrun'

# 检查端口
netstat -tlnp | grep 29505
```

### 问题 3: 步数提取失败

**原因**: 日志格式不匹配

**解决**: 修改脚本中的步数提取正则表达式：

```bash
# 原始正则
STEP_COUNT=$(grep -oP 'Epoch\(train\) \[\d+\]\[\s*\K\d+' "$LOG_FILE")

# 根据你的日志格式修改
STEP_COUNT=$(grep -oP '你的格式正则' "$LOG_FILE")
```

## 性能优化建议

1. **基线方案已最优**: 如果基线方案 (4:4:6:6) 表现最好，说明当前配置已接近最优
2. **NPU 核心数重要**: 减少 NPU 核心通常导致性能下降
3. **DataLoader 和 Python 需平衡**: 过度分配给任一方都会降低性能
4. **预留核心不宜过少**: 预留核心过少会影响系统稳定性

## 相关文件

- `worker.py`: DataLoader worker 绑核实现
- `local_elastic_agent.py`: Python 进程绑核实现
- `SKILL.md`: 完整的 CPU 绑核优化 Skill 文档
- `bind_train.sh`: 单次训练启动脚本模板

## 版本信息

- **版本**: 1.0.0
- **更新日期**: 2026-09-20
- **作者**: Performance Engineering Team
- **适用环境**: Ascend NPU (910/910B), ARM Kunpeng CPU
