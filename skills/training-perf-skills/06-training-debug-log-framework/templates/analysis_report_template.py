"""
模板：分析报告 — 标准格式
==========================
使用方法: 基于 Phase 4 日志分析结果，填充以下模板生成报告。
"""

# ============================================================================
# 训练性能分析报告模板
# ============================================================================

REPORT_TEMPLATE = """
# 训练性能分析报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **分析步数范围**: step {start_step} ~ {end_step}
> **日志来源**: {log_source}
> **Step 数据对比 Excel**: {excel_file_path}

---

## 一、关键结论

### 1.1 整体性能评估

| 指标 | 值 | 评估 |
|------|-----|------|
| 平均 step 耗时 | {avg_total:.2f}s | {total_eval} |
| 平均 data_load | {avg_data_load:.2f}s | {data_load_eval} |
| 平均 train | {avg_train:.2f}s | {train_eval} |
| 慢步占比 (total > {slow_threshold}s) | {slow_ratio:.1f}% | {slow_eval} |
| 队列饥饿步数 | {starve_steps}/{total_steps} | {starve_eval} |

**整体定性**: {overall_verdict}

### 1.2 瓶颈阶段定性

**瓶颈阶段**: {bottleneck_stage}（数据侧 / 计算侧 / 通信侧 / 混合）

**Top-3 瓶颈因素**:
1. {top1_bottleneck}（占比 {top1_pct:.0f}%）
2. {top2_bottleneck}（占比 {top2_pct:.0f}%）
3. {top3_bottleneck}（占比 {top3_pct:.0f}%）

### 1.3 建议的下一步行动

| 优先级 | 行动 | 预期收益 | 涉及文件 |
|--------|------|----------|----------|
| P0 | {action_p0} | {benefit_p0} | {files_p0} |
| P1 | {action_p1} | {benefit_p1} | {files_p1} |
| P2 | {action_p2} | {benefit_p2} | {files_p2} |

### 1.4 平均单步耗时对比（来自 Step 数据对比 Excel）

> 数据来源: Skill 07「step数据对比工具」生成的 Excel 汇总统计 Sheet

| 指标 | {log1_name} | {log2_name} | 比值 ({log1_name}/{log2_name}) |
|------|-------------|-------------|------|
| 平均 time (s) | {avg_time_log1:.2f} | {avg_time_log2:.2f} | {time_ratio:.4f} |
| 平均 data_time (s) | {avg_dt_log1:.2f} | {avg_dt_log2:.2f} | {dt_ratio:.4f} |
| 平均 memory (MB) | {avg_mem_log1:.0f} | {avg_mem_log2:.0f} | {mem_ratio:.4f} |
| 记录步数(去预热) | {steps_log1} | {steps_log2} | - |

> 比值 < 1 表示 log1 更快；> 1 表示 log2 更快
> 详细逐 step 数据见 Excel: {excel_file_path}

---

## 二、基于 DEBUG 日志的分析过程

### 2.1 训练循环层分析

#### [STEP] 统计

| 字段 | min | avg | P50 | P95 | max |
|------|-----|-----|-----|-----|-----|
| total | {total_min:.2f}s | {total_avg:.2f}s | {total_p50:.2f}s | {total_p95:.2f}s | {total_max:.2f}s |
| train | {train_min:.2f}s | {train_avg:.2f}s | {train_p50:.2f}s | {train_p95:.2f}s | {train_max:.2f}s |
| data_load | {dl_min:.2f}s | {dl_avg:.2f}s | {dl_p50:.2f}s | {dl_p95:.2f}s | {dl_max:.2f}s |
| before | {before_min:.3f}s | {before_avg:.3f}s | - | - | {before_max:.3f}s |
| after | {after_min:.3f}s | {after_avg:.3f}s | - | - | {after_max:.3f}s |
| sync_after | {sa_min:.3f}s | {sa_avg:.3f}s | - | - | {sa_max:.3f}s |

**分析**: {step_analysis}

#### [CROSS-RANK SPIKE] 分析（如有）

| step | max | min | ratio | 瓶颈 rank |
|------|-----|-----|-------|-----------|
{cross_rank_table}

**分析**: {cross_rank_analysis}

### 2.2 DataLoader 层分析

#### 队列健康度

| 指标 | 值 |
|------|-----|
| [PREFETCH HEALTH] health=STARVED 次数 | {starve_health_count} |
| [QUEUE_DEPTH] EXHAUSTED=True 次数 | {exhausted_count} |
| [DL GET_DATA BLOCKED] 触发次数 | {blocked_count} |
| [DL GET_DATA BLOCKED] 最大 wait | {max_wait:.2f}s |
| [QUEUE PUT SLOW] 触发次数 | {put_slow_count} |
| [QUEUE GET SLOW] 触发次数 | {get_slow_count} |

#### [EPOCH QUEUE SUMMARY]

{epoch_queue_summary}

**分析**: {dataloader_analysis}

### 2.3 Worker 层分析

#### [WORKER SLOW] 统计

| 指标 | 值 |
|------|-----|
| 触发次数 | {worker_slow_count} |
| 平均 total | {worker_avg_total:.2f}s |
| 平均 pio | {worker_avg_pio:.2f}s |
| 平均 task | {worker_avg_task:.2f}s |
| 平均 getinfo | {worker_avg_getinfo:.2f}s |
| 平均 pack | {worker_avg_pack:.2f}s |

#### [WORKER TASK DETAIL] 子 pipeline 分布

| Pipeline | 平均耗时 | 最大耗时 | 占比 |
|----------|----------|----------|------|
{task_detail_table}

#### [FETCH BATCH] 分析（如有）

| 指标 | 值 |
|------|-----|
| 平均 total_getitem | {fetch_avg:.2f}s |
| 平均 max-min 差 | {fetch_spread:.2f}s |
| 长尾样本 (max-min > 2s) 占比 | {long_tail_ratio:.1f}% |

#### [WORKER DIAG] 分析（如有）

| 指标 | 平均值 |
|------|--------|
| fetch | {diag_avg_fetch:.2f}s |
| idx_wait | {diag_avg_idx_wait:.3f}s |
| idle | {diag_avg_idle:.2f}s |
| put | {diag_avg_put:.3f}s |

**分析**: {worker_analysis}

### 2.4 Pipeline/Transform 层分析

#### [LD_TRANSFORMS] 分解（如有）

| Transform | 平均耗时 | 最大耗时 | 调用次数 |
|-----------|----------|----------|----------|
{transforms_table}

#### [PARSE_LABEL] 分解（如有）

| 子阶段 | 平均耗时 | 最大耗时 |
|--------|----------|----------|
{parse_label_table}

**分析**: {pipeline_analysis}

### 2.5 计算侧分析

#### [TRAIN_STEP_PROFILE] 分解

| 字段 | min | avg | P95 | max |
|------|-----|-----|-----|-----|
| preproc | {preproc_min:.3f}s | {preproc_avg:.3f}s | {preproc_p95:.3f}s | {preproc_max:.3f}s |
| forward | {fwd_min:.3f}s | {fwd_avg:.3f}s | {fwd_p95:.3f}s | {fwd_max:.3f}s |
| parse_loss | {parse_min:.3f}s | {parse_avg:.3f}s | - | {parse_max:.3f}s |
| backward | {bwd_min:.3f}s | {bwd_avg:.3f}s | {bwd_p95:.3f}s | {bwd_max:.3f}s |
| opt_step | {opt_min:.3f}s | {opt_avg:.3f}s | - | {opt_max:.3f}s |
| zero_grad | {zg_min:.3f}s | {zg_avg:.3f}s | - | {zg_max:.3f}s |

**分析**: {compute_analysis}

---

## 三、主要原因分析与优化建议

### 3.1 瓶颈 1: {bottleneck1_title}

**根因分析**:
{bottleneck1_root_cause}

**影响量化**:
{bottleneck1_impact}

**优化建议**:

| 方案 | 操作 | 预期收益 | 风险 |
|------|------|----------|------|
| {方案1} | {操作1} | {收益1} | {风险1} |
| {方案2} | {操作2} | {收益2} | {风险2} |

### 3.2 瓶颈 2: {bottleneck2_title}

（同上结构）

### 3.3 瓶颈 3: {bottleneck3_title}

（同上结构）

### 3.4 下一步定位方向

如果当前分析无法完全定位根因，建议：

1. {next_step1}
2. {next_step2}
3. {next_step3}

---

> **报告生成工具**: 训练DEBUG日志框架 v1.0
> **分析基于**: {log_tags_used}
"""


# ============================================================================
# 优化前后对比报告模板
# ============================================================================

COMPARISON_REPORT_TEMPLATE = """
# 优化前后对比报告

> **分析日期**: {date}
> **优化内容**: {optimization_description}
> **修改文件**: {modified_files}
> **Step 数据对比 Excel**: {excel_file_path}

## 关键指标对比

| 指标 | 优化前 | 优化后 | 变化 | 变化率 |
|------|--------|--------|------|--------|
| 平均 step 耗时 | {before_avg_total:.2f}s | {after_avg_total:.2f}s | {delta_total:+.2f}s | {ratio_total:+.1f}% |
| 平均 data_load | {before_avg_dl:.2f}s | {after_avg_dl:.2f}s | {delta_dl:+.2f}s | {ratio_dl:+.1f}% |
| 平均 train | {before_avg_train:.2f}s | {after_avg_train:.2f}s | {delta_train:+.2f}s | {ratio_train:+.1f}% |
| P95 step 耗时 | {before_p95_total:.2f}s | {after_p95_total:.2f}s | {delta_p95:+.2f}s | {ratio_p95:+.1f}% |
| 慢步占比 | {before_slow:.1f}% | {after_slow:.1f}% | {delta_slow:+.1f}% | - |
| 队列饥饿次数 | {before_starve} | {after_starve} | {delta_starve:+d} | - |

> 平均 step 耗时 / data_load 来自 Skill 07「step数据对比工具」Excel 汇总统计 Sheet
> 详细逐 step 对比见 Excel: {excel_file_path}

## 各阶段对比

### 数据加载侧

| 指标 | 优化前 | 优化后 | 变化 |
|------|--------|--------|------|
| Worker avg total | {before_wt:.2f}s | {after_wt:.2f}s | {delta_wt:+.2f}s |
| Worker avg task | {before_wtask:.2f}s | {after_wtask:.2f}s | {delta_wtask:+.2f}s |
| Worker avg pio | {before_wpio:.2f}s | {after_wpio:.2f}s | {delta_wpio:+.2f}s |

### 计算侧

| 指标 | 优化前 | 优化后 | 变化 |
|------|--------|--------|------|
| avg forward | {before_fwd:.2f}s | {after_fwd:.2f}s | {delta_fwd:+.2f}s |
| avg backward | {before_bwd:.2f}s | {after_bwd:.2f}s | {delta_bwd:+.2f}s |
| avg opt_step | {before_opt:.2f}s | {after_opt:.2f}s | {delta_opt:+.2f}s |

## 结论

- **优化是否有效**: {effective}
- **是否达到预期**: {meets_expectation}
- **是否有副作用**: {side_effects}
- **下一步建议**: {next_steps}
"""
