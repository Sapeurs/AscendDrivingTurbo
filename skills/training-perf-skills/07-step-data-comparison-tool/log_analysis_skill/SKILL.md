---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: step-data-compare
description: >
  step 数据对比工具。解析 mmengine 训练日志，提取每步 time/data_time/memory，
  对比两个日志的指标，生成包含对比曲线和汇总统计的 Excel 报表，并自动生成 Markdown 对比报告。
  当用户提出"对比训练日志"、"step 数据对比"、"生成对比 Excel"、"线性比分析"、
  "time 对比"或提及"step-data-compare"时，使用当前 skill。
version: 1.2.0
keywords:
  - 训练日志对比
  - step 数据对比
  - 对比 Excel
  - 线性比分析
  - time 对比
  - data_time 对比
  - 汇总统计
  - 趋势图
  - spike 检测
  - step-data-compare
  - parse_training_log
triggers:
  - 对比训练日志
  - 日志对比
  - step 数据对比
  - 生成对比 Excel
  - 线性比分析
  - time 对比
  - step-data-compare
  - compare training logs
  - log comparison
  - step data comparison
  - generate comparison Excel
  - training efficiency analysis
  - step-by-step comparison
  - performance comparison report
metadata:
  author: user
  category: tool
  depends_on:
    - skill-06  # 训练 DEBUG 日志框架（Phase 4 调用本 Skill）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---
# Step 数据对比工具


## 多 Agent 兼容

本 Skill 支持多种 AI 编码 Agent 导入使用。通过 `workdir/skill/convert_skills.py` 自动生成适配格式：

| Agent | 格式 | 路径 | 状态 |
|-------|------|------|------|
| Claude Code / OpenCode | SKILL.md | `.claude/skills/<name>/SKILL.md` | ✅ 原生 |
| Cursor | .mdc | `.cursor/rules/<name>.mdc` | ✅ 已适配 |
| OpenAI Codex | AGENTS.md | `AGENTS.md` | ✅ 已适配 |
| Cline / Roo Code | .clinerules | `.clinerules/<name>.md` | ✅ 已适配 |

> **重新生成**: `python workdir/skill/convert_skills.py`
> **清除生成**: `python workdir/skill/convert_skills.py --clean`

---

## 定位

> 解析 mmengine 训练日志，自动提取每步 time/data_time/memory，对两个日志计算比值并生成 Excel 报表和 Markdown 对比报告（含对比曲线、明细、汇总统计）。
>
> **定位**: 原子化工具，专注 Excel 报表生成。不负责性能瓶颈诊断（诊断由 Skill 06「训练DEBUG日志框架」完成）。
>
> **架构说明**: 本 Skill 是原子 Skill 之一。所有原子 Skill 开发完成后，
> 将汇总为端到端的「训练调优」Skill，一键完成日志注入 → 绑核优化 → 效果对比全流程。

## 独立使用

本 Skill 可独立下载作为小工具使用，无需依赖 Skill 06 或其他组件。

**下载方式**: 将整个 `log_analysis_skill/` 目录拷贝到任意位置即可。

**命令行运行**:

```bash
# Windows CMD / PowerShell
python log_analysis_skill\scripts\parse_training_log.py <log1> <log2> -o output.xlsx [-max N] [-skip N] [-chart N] [--no-md]

# Linux
python log_analysis_skill/scripts/parse_training_log.py <log1> <log2> -o output.xlsx [-max N] [-skip N] [-chart N] [--no-md]
```

**依赖**: Python 3.6+，`openpyxl`（首次运行会自动安装）。

**拖拽运行（Windows）**: 将 `.log` 文件拖拽到 `parse_training_log.py` 图标上即可。

## 触发条件

当用户请求中包含以下关键词时激活本 skill：

- "对比训练日志"、"日志对比"、"step 数据对比"
- "生成对比 Excel"、"线性比分析"、"time 对比"
- "step-data-compare"

## 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」
  └─ Phase 4（日志性能分析）中调用本 Skill 生成 Excel
      └─ 本 Skill 输出: Excel 报表（time/data_time/memory 对比 + 汇总统计）
      └─ Skill 06 读取 Excel 中的平均单步耗时，用于跨次训练性能对比
      └─ Skill 06 将 Excel 路径附在分析报告中

Skill 01「CPU绑核」
  └─ Phase 4（绑核效果评估）中调用本 Skill 生成对比 Excel
      └─ 本 Skill 输出: 绑核前后 step 耗时对比 Excel
      └─ Skill 01 读取 Excel 中的平均单步耗时，用于评估绑核效果
      └─ Skill 01 支持多方案迭代对比，生成汇总报告

本 Skill 职责边界:
  ✅ 解析 mmengine 标准日志行
  ✅ 生成对比 Excel（对比/明细/汇总统计/趋势图）
  ✅ 输出平均 time / data_time / memory 统计
  ❌ 不做 DEBUG 标签解析（由 Skill 06 负责）
  ❌ 不做性能瓶颈诊断（由 Skill 06 负责）
  ❌ 不做绑核配置和训练执行（由 Skill 01 负责）
```

## 所需输入

| 参数          | 必填 | 说明                                                                                                         |
| ------------- | ---- | ------------------------------------------------------------------------------------------------------------ |
| `log1`        | 是   | 第一个日志文件路径（如 1node.log）                                                                           |
| `log2`        | 是   | 第二个日志文件路径（如 2node.log）                                                                           |
| `output_dir`  | 否   | 输出基础目录，默认为当前工作目录下的`output/`。实际输出路径为 `{output_dir}/{YYYYMMDD}/output_{HHMMSS}.xlsx` |
| `skip`        | 否   | 剔除前 N 步预热数据，默认 10                                                                                 |
| `max_step`    | 否   | 统计步数上限，默认 0（不限制）                                                                               |
| `chart_steps` | 否   | 综合趋势图最大步数，默认 200                                                                                 |

## 工作流

### 步骤 1：收集参数

向用户确认以下信息（若用户未在请求中提供）：

1. **日志文件1路径** — 基准日志（如单机日志）
2. **日志文件2路径** — 对比日志（如多机日志）
3. **对比步数**（可选）— 统计的步数上限（`-max` 参数），不指定则统计全部
4. **输出目录**（可选）— 结果 Excel 的输出位置，默认为 `./output/`

### 步骤 2：构造输出路径

输出路径格式为：`{output_dir}/{YYYYMMDD}/output_{HHMMSS}.xlsx`

```powershell
$date_dir = Get-Date -Format "yyyyMMdd"
$timestamp = Get-Date -Format "HHmmss"
$output_path = "{output_dir}/$date_dir/output_$timestamp.xlsx"
New-Item -ItemType Directory -Path (Split-Path $output_path) -Force
```

### 步骤 3：执行对比脚本

使用 `${SKILL_DIR}/scripts/parse_training_log.py` 执行对比分析：

```bash
python ${SKILL_DIR}/scripts/parse_training_log.py <log1> <log2> -o <output_path> [-max <N>] [-skip <N>] [-chart <N>]
```

**参数映射：**

- `<log1>` `<log2>` — 用户提供的两个日志文件路径
- `-o` — 输出 Excel 完整路径（含日期目录和时间戳文件名）
- `-max` — 用户指定的对比步数上限（若提供）
- `-skip` — 预热剔除步数（若提供，默认 10）
- `-chart` — 综合趋势图最大步数（若提供，默认 200）

### 步骤 4：读取汇总统计并输出

执行脚本后，读取生成的 Excel 文件第 4 个 Sheet（汇总统计）的内容并输出到控制台：

```bash
python -c "
import openpyxl
wb = openpyxl.load_workbook('<output_path>')
ws = wb.worksheets[3]
GREEN = '\033[92m'
BOLD = '\033[1m'
RESET = '\033[0m'
highlight = {'平均 time (s)', '平均 data_time (s)'}
print('\n=== 汇总统计 ===')
for row in ws.iter_rows(values_only=True):
    line = '\t'.join([str(c) if c is not None else '' for c in row])
    if row[0] in highlight:
        print(f'{GREEN}{BOLD}{line}{RESET}')
    else:
        print(line)
"
```

### 步骤 5：汇报结果

向用户汇报：

1. 输出文件完整路径
2. 汇总统计 Sheet 的完整内容（已在步骤 4 输出）
3. 关键指标解读：平均 time 比值（<1 表示 log1 更快，>1 表示 log2 更快）

## 输出说明

生成的 Excel 文件包含：

| Sheet      | 内容                                                                                                                                          |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 对比       | 按 step 对齐的 time/data_time×100/memory 并排展示 + 比值列（黄色高亮）+ 5 张趋势图（time对比、data_time对比、比值、2个文件各自的综合趋势图） |
| 各文件明细 | 每个日志一个 Sheet，保留全部步数（含预热）                                                                                                    |
| 汇总统计   | 平均/最大/最小 time/data_time/memory，平均比值，波动趋势分析，相关性分析                                                                      |

**Markdown 报告**（自动生成，与 Excel 同目录、同名 `_report.md`）：

| 章节 | 内容 |
|------|------|
| 日志概要 | 文件名、日志条数、训练步数范围、打印步幅、总训练步数 |
| 核心指标对比 | 平均/最大/最小 time、data_time、memory，差异百分比，评价 |
| 逐步对比明细 | 每步 time 对比，比值，差异标记（⚠️ 标记比值异常的步骤） |
| 波动分析 | Spike 检测结果，趋势与稳定性 |
| 结论与建议 | 自动生成性能对比结论和优化建议 |

> 使用 `--no-md` 参数可禁用 Markdown 报告自动生成。

**综合趋势图说明：**

- 每个日志文件一张图，位于对比 Sheet 下方
- 图中同时展示 time、data_time×100、memory 三条曲线
- 使用双 Y 轴：左侧为 time/data_time×100 (s)，右侧为 memory (MB)
- 步数范围默认 200 步，可通过 `-chart` 参数指定
- 图例位置统一放在右上角

**Spike 检测说明：**

- 阈值计算方法：取从小到大排序后前 85% 的数据计算平均值，然后平均值 × 1.5 作为阈值
- 该方法能有效分离双峰分布中的正常值和异常值，避免 spike 本身污染基准值
- 自动检测 spike 的周期性（通过计算相邻 spike 间隔的众数）
- 如果最常见间隔的占比 >= 40% 且至少有 3 个间隔，则判定为周期性 spike

## 注意事项

- 日志格式须为 mmengine 标准训练日志（含 `Epoch(train)` 和 `data_time` 字段）
- 自动检测日志编码（utf-8/gbk/latin-1）
- 自动检测日志打印步幅（单步打印或 10 步打印）
- 首次运行会自动安装 `openpyxl` 依赖
- 若输出文件被 Excel/WPS 占用，自动添加时间戳生成新文件名

## 示例调用

用户输入：

> 对比这两个日志：E:\logs\1node.log 和 E:\logs\2node.log，对比前 100 步

执行：

```powershell
$date_dir = Get-Date -Format "yyyyMMdd"
$timestamp = Get-Date -Format "HHmmss"
$output_path = "E:\logs\output\$date_dir\output_$timestamp.xlsx"
New-Item -ItemType Directory -Path (Split-Path $output_path) -Force
python ${SKILL_DIR}/scripts/parse_training_log.py "E:\logs\1node.log" "E:\logs\2node.log" -o $output_path -max 100
```

然后读取汇总统计：

```bash
python -c "
import openpyxl
wb = openpyxl.load_workbook('$output_path')
ws = wb.worksheets[3]
GREEN = '\033[92m'
BOLD = '\033[1m'
RESET = '\033[0m'
highlight = {'平均 time (s)', '平均 data_time (s)'}
print('\n=== 汇总统计 ===')
for row in ws.iter_rows(values_only=True):
    line = '\t'.join([str(c) if c is not None else '' for c in row])
    if row[0] in highlight:
        print(f'{GREEN}{BOLD}{line}{RESET}')
    else:
        print(line)
"
```

---

## L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 训练日志解析脚本 | `scripts/parse_training_log.py` | ✅ 已有 | 步骤 3 执行对比分析时 |
| 使用说明 | `README.md` | ✅ 已有 | 独立使用或命令行运行时 |
