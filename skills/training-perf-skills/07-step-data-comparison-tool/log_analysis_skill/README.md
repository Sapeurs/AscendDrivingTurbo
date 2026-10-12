# Step 数据对比工具

step 数据对比工具，解析 mmengine 训练日志，提取每步 time/data_time/memory，对比两个日志的指标，生成包含对比曲线和汇总统计的 Excel 报表。

> **定位**: 原子化工具，专注 Excel 报表生成。不负责性能瓶颈诊断（诊断由 Skill 01「训练DEBUG日志框架」完成）。

## 独立使用

本工具可独立下载作为命令行小工具使用，无需安装到 opencode skills 目录。

**下载**: 将整个 `log_analysis_skill/` 目录拷贝到任意位置即可。

**命令行运行**:

```bash
# Windows CMD / PowerShell
python log_analysis_skill\scripts\parse_training_log.py <log1> <log2> -o output.xlsx [-max N] [-skip N] [-chart N]

# Linux
python log_analysis_skill/scripts/parse_training_log.py <log1> <log2> -o output.xlsx [-max N] [-skip N] [-chart N]
```

**依赖**: Python 3.6+，`openpyxl`（首次运行会自动安装）。

**拖拽运行（Windows）**: 将 `.log` 文件拖拽到 `parse_training_log.py` 图标上即可。

## 功能特性

- 自动解析 mmengine 训练日志
- 对比两个日志的 time、data_time、memory 指标
- 生成 5 张趋势图（time 对比、data_time 对比、比值图、2 个综合趋势  图）
- Spike 检测：自动识别周期性突刺
- 支持数据缩放：data_time ×100 便于观察
- 双 Y 轴图表：左侧 time/data_time，右侧 memory

## 安装方法

### 方法 1：直接复制到 opencode skills 目录

```powershell
# Windows
Copy-Item -Recurse .\log_analysis_skill "$env:USERPROFILE\.config\opencode\skills\step-data-compare"

# Linux/Mac
cp -r ./log_analysis_skill ~/.config/opencode/skills/step-data-compare
```

### 方法 2：使用 opencode skill 命令（如果支持）

```bash
opencode skill install ./compare_skill
```

## 使用方法

### 在 opencode 中使用

安装 skill 后，在 opencode 对话中输入：

```
使用 step-data-compare 对比 E:\logs\1node.log 和 E:\logs\2node.log
```

### 直接运行脚本

```bash
python scripts/parse_training_log.py <log1> <log2> -o output.xlsx [-max <N>] [-skip <N>] [-chart <N>]
```

**参数说明：**

- `log1`, `log2`: 两个训练日志文件路径
- `-o, --output`: 输出 Excel 文件路径
- `-max`: 统计步数上限（默认 0 不限制）
- `-skip`: 剔除前 N 步预热数据（默认 10）
- `-chart`: 综合趋势图最大步数（默认 200）

**示例：**

```bash
python scripts/parse_training_log.py 1node.log 2node.log -o result.xlsx -max 100
```

## 输出文件结构

生成的 Excel 文件包含 4 个 Sheet：

1. **对比**：按 step 对齐的 time/data_time×100/memory 并排展示 + 比值列 + 5 张趋势图
2. **文件1明细**：第一个日志的完整数据
3. **文件2明细**：第二个日志的完整数据
4. **汇总统计**：
   - 基础统计（平均/最大/最小 time/data_time/memory）
   - 比值分析
   - Spike 分析（突刺检测）

## Spike 检测算法

- **阈值计算**：取从小到大排序后前 85% 的数据计算平均值，然后平均值 × 1.5
- **周期性检测**：计算相邻 spike 间隔的众数，如果占比 >= 40% 且至少有 3 个间隔，则判定为周期性 spike

## 输出示例

```
=== 汇总统计 ===
指标                    newcode-ori    newcode_improve
日志条数(含预热)        571            195
日志条数(去预热)        561            185
平均 time (s)           6.28           9.1735
平均 data_time (s)      0.8972         0.0214
平均 time 比值          1.1205
平均 data_time 比值     1.0965

=== Spike 分析 ===
[newcode_improve]
  time (s)           59个spike, 周期约4步 (阈值=10.54)
  data_time×100 (s)  7个spike, 非周期性 (阈值=2.59)
  memory (MB)        无spike (阈值=55858.31)
```

## 依赖

- Python 3.6+
- openpyxl（首次运行会自动安装）

## 注意事项

- 日志格式须为 mmengine 标准训练日志（含 `Epoch(train)` 和 `data_time` 字段）
- 自动检测日志编码（utf-8/gbk/latin-1）
- 自动检测日志打印步幅（单步打印或 10 步打印）
- 若输出文件被 Excel/WPS 占用，自动添加时间戳生成新文件名
