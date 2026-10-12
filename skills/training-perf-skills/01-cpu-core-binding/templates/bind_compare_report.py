"""
模板：CPU 绑核效果对比报告
==========================
使用方法: 基于 Phase 4 绑核效果评估结果，填充以下模板生成报告。
集成 Skill 07「step数据对比工具」生成的 Excel 数据。
"""

# ============================================================================
# 绑核效果对比报告模板（单次对比）
# ============================================================================

BIND_COMPARE_REPORT_TEMPLATE = """
# CPU 绑核效果对比报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **NPU 数量**: {npu_count}
> **CPU 总核心数**: {total_cpus}
> **分析步数范围**: step {start_step} ~ {end_step}（去预热 step 1~{warmup_skip}）
> **Step 数据对比 Excel**: {excel_file_path}

---

## 一、关键结论

### 1.1 绑核效果评估

| 指标 | 绑核前 | 绑核后 | 变化 | 变化率 |
|------|--------|--------|------|--------|
| 平均 step 耗时 | {before_avg_time:.2f}s | {after_avg_time:.2f}s | {delta_time:+.2f}s | {ratio_time:+.1f}% |
| 平均 data_time | {before_avg_dt:.2f}s | {after_avg_dt:.2f}s | {delta_dt:+.2f}s | {ratio_dt:+.1f}% |
| 平均 memory | {before_avg_mem:.0f}MB | {after_avg_mem:.0f}MB | {delta_mem:+.0f}MB | {ratio_mem:+.1f}% |
| P95 step 耗时 | {before_p95_time:.2f}s | {after_p95_time:.2f}s | {delta_p95:+.2f}s | {ratio_p95:+.1f}% |
| 慢步占比 (>{slow_threshold}s) | {before_slow:.1f}% | {after_slow:.1f}% | {delta_slow:+.1f}% | - |

**整体评估**: {overall_verdict}

### 1.2 绑核配置详情

| 配置项 | 值 |
|--------|-----|
| 绑核方案 | {bind_scheme} |
| 预留核心数 | {reserved_cpu_count} |
| NPU 绑核核心数 | {npu_cpu_count} |
| DataLoader 绑核核心数 | {data_worker_cpu_count} |
| Python 绑核核心数 | {python_cpu_count} |
| 每 Rank 总核心数 | {die_cpu_count} |
| 宿主机 root 权限 | {has_root} |
| enqueue/dequeue 绑核 | {wq_bind_status} |

### 1.3 CPU 核心分配示意

```
每 Rank {die_cpu_count} 核分配（以 Rank 0 为例）:
  核 0~{reserved_end}:   {reserved_desc}
  核 {npu_start}~{npu_end}:   NPU 亲和性绑核
  核 {dl_start}~{dl_end}:   DataLoader worker 绑核
  核 {py_start}~{py_end}: Python 进程绑核
```

### 1.4 绑核生效验证

> 训练启动后，抽查 local_rank=0 的进程，验证 CPU 亲和性是否与配置一致。

| 进程类型 | PID | 期望绑核范围 | 实际绑核范围 | 验证结果 |
|----------|-----|-------------|-------------|----------|
| Python 主进程 | {py_pid} | {py_expected_cpus} | {py_actual_cpus} | {py_verify_result} |
| DataLoader worker 1 | {w1_pid} | {w1_expected_cpus} | {w1_actual_cpus} | {w1_verify_result} |
| DataLoader worker 2 | {w2_pid} | {w2_expected_cpus} | {w2_actual_cpus} | {w2_verify_result} |

**验证总结**: {bind_verify_summary}

> 检测方法: `taskset -pc <pid>` 查看进程 CPU 亲和性
> 验证逻辑: 实际绑核范围 == 期望绑核范围 → PASS，否则 → FAIL

---

## 二、详细分析

### 2.1 单步耗时趋势

> 数据来源: {excel_file_path} — 「对比」Sheet

- 绑核前平均 step 耗时: {before_avg_time:.2f}s
- 绑核后平均 step 耗时: {after_avg_time:.2f}s
- 耗时波动变化: P95 从 {before_p95_time:.2f}s → {after_p95_time:.2f}s

### 2.2 数据加载侧

- 绑核前 data_time: avg={before_avg_dt:.2f}s, P95={before_p95_dt:.2f}s
- 绑核后 data_time: avg={after_avg_dt:.2f}s, P95={after_p95_dt:.2f}s
- 分析: {dt_analysis}

### 2.3 耗时尖峰（Spike）分析

| 指标 | 绑核前 | 绑核后 | 变化 |
|------|--------|--------|------|
| time spike 次数 | {before_time_spikes} | {after_time_spikes} | {delta_time_spikes:+d} |
| time spike 周期 | {before_spike_period} | {after_spike_period} | - |
| time spike 阈值 | {before_spike_threshold:.2f}s | {after_spike_threshold:.2f}s | - |

---

## 三、结论与建议

### 3.1 绑核效果总结

- **绑核是否有效**: {effective}
- **性能提升幅度**: {improvement_pct:.1f}%
- **耗时波动改善**: {spike_improvement}
- **是否有副作用**: {side_effects}

### 3.2 下一步建议

1. {suggestion_1}
2. {suggestion_2}
3. {suggestion_3}

---

> **报告生成工具**: CPU绑核 Skill v1.0
> **数据来源**: Skill 07「step数据对比工具」Excel 汇总统计 Sheet
"""


# ============================================================================
# 多方案对比汇总报告模板
# ============================================================================

BIND_SCHEME_COMPARE_TEMPLATE = """
# CPU 绑核方案对比汇总报告

> **分析日期**: {date}
> **训练机型**: {hardware}
> **NPU 数量**: {npu_count}
> **CPU 总核心数**: {total_cpus}
> **对比方案数**: {scheme_count}
> **分析步数范围**: step {start_step} ~ {end_step}

---

## 一、方案效果对比

| 方案 | 预留 | NPU | DL | Python | 平均 step 耗时 | 变化率 | P95 耗时 | Spike 数 | 推荐度 |
|------|------|-----|-----|--------|----------------|--------|----------|----------|--------|
{scheme_compare_table}

## 二、最优方案推荐

**推荐方案**: {best_scheme}

**推荐理由**:
- 平均 step 耗时最低: {best_avg_time:.2f}s
- 相比基线提升: {best_improvement:.1f}%
- P95 耗时: {best_p95:.2f}s
- 耗时波动: {best_spike_desc}

## 三、各方案详细数据

### 3.1 平均单步耗时对比

| 方案 | 平均 time (s) | 平均 data_time (s) | 平均 memory (MB) | 记录步数 |
|------|---------------|-------------------|-----------------|----------|
{scheme_detail_table}

### 3.2 绑核生效验证

| 方案 | Python 主进程绑核 | DataLoader 绑核 | 验证结果 |
|------|------------------|----------------|----------|
{scheme_bind_verify_table}

> 每个方案训练启动后抽查 local_rank=0 的进程 CPU 亲和性
> PASS = 实际绑核范围与配置一致，FAIL = 绑核未生效

### 3.3 Excel 文件路径

| 方案 | Excel 文件 |
|------|-----------|
{scheme_excel_table}

---

## 四、进一步建议

基于验证结果，建议尝试以下绑核方案（需用户确认）：

| 建议方案 | 预留 | NPU | DL | Python | 预期收益 |
|----------|------|-----|-----|--------|----------|
{suggestion_table}

是否继续执行建议方案？(y/n)

---

> **报告生成工具**: CPU绑核 Skill v1.0
> **数据来源**: Skill 07「step数据对比工具」Excel 汇总统计 Sheet
"""


# ============================================================================
# 执行前确认清单模板
# ============================================================================

EXECUTION_CONFIRM_TEMPLATE = """
┌──────────────────────────────────────────────────────────────────────┐
│ 执行前确认清单                                                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│ 请确认以下操作是否执行：                                                │
│                                                                      │
│ [ ] 1. 修改启动脚本（添加绑核环境变量）                                  │
│ [ ] 2. 覆盖框架文件（worker.py, local_elastic_agent.py）                │
│ [ ] 3. 执行 enqueue/dequeue 绑核（需 root 权限，如无可跳过）              │
│ [ ] 4. 注入 DEBUG 日志（集成 Skill 01）                                 │
│ [ ] 5. 启动训练（至 {train_steps} 步）                                  │
│ [ ] 6. 取回训练日志到本地                                               │
│ [ ] 7. 生成绑核效果对比报告（集成 Skill 03）                              │
│                                                                      │
│ 绑核方案: {bind_scheme}                                               │
│   - 预留核心: {reserved_cpu_count}                                     │
│   - NPU 绑核: {npu_cpu_count} 核                                       │
│   - DataLoader 绑核: {data_worker_cpu_count} 核                         │
│   - Python 绑核: {python_cpu_count} 核                                  │
│   - 每 Rank 总核心数: {die_cpu_count}                                   │
│                                                                      │
│ SSH 连接: {ssh_info}                                                   │
│ 代码路径: {code_path}                                                  │
│ 训练日志路径: {log_path}                                               │
│                                                                      │
│ 是否继续执行？(y/n)                                                     │
└──────────────────────────────────────────────────────────────────────┘
"""
