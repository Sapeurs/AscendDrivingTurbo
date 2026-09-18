"""
模板：通信与显存优化对比报告
==============================
使用方法: 基于 Phase 4 效果评估结果，填充以下模板生成报告。
集成 Skill 07「step数据对比工具」生成的 Excel 数据。
"""

# ============================================================================
# 通信优化对比报告模板
# ============================================================================

COMM_OPTIMIZE_REPORT_TEMPLATE = """
# 通信优化对比报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **NPU 数量**: {npu_count}
> **分析步数范围**: step {start_step} ~ {end_step}（去预热 step 1~{warmup_skip}）
> **Step 数据对比 Excel**: {excel_file_path}

---

## 一、关键结论

### 1.1 实验一：HCCL_ALGO 配置 vs 不配置

| 方案 | HCCL_ALGO | 平均 step 耗时 | 平均 data_time | P95 耗时 | 推荐度 |
|------|-----------|----------------|----------------|----------|--------|
| E1（基线） | 不设置（自适应） | {e1_time:.2f}s | {e1_dt:.2f}s | {e1_p95:.2f}s | {e1_rating} |
| E2 | level0:ring;level1:H-D_R | {e2_time:.2f}s | {e2_dt:.2f}s | {e2_p95:.2f}s | {e2_rating} |
| **收益** | - | {algo_delta_time:+.2f}s ({algo_ratio_time:+.1f}%) | {algo_delta_dt:+.2f}s | {algo_delta_p95:+.2f}s | - |

### 1.2 实验二：HCCL_INTRA_PCIE_ENABLE 0 vs 1

| 方案 | HCCL_INTRA_PCIE_ENABLE | 平均 step 耗时 | 平均 data_time | P95 耗时 | 推荐度 |
|------|------------------------|----------------|----------------|----------|--------|
| F1（基线） | 0（关闭） | {f1_time:.2f}s | {f1_dt:.2f}s | {f1_p95:.2f}s | {f1_rating} |
| F2 | 1（开启） | {f2_time:.2f}s | {f2_dt:.2f}s | {f2_p95:.2f}s | {f2_rating} |
| **收益** | - | {pcie_delta_time:+.2f}s ({pcie_ratio_time:+.1f}%) | {pcie_delta_dt:+.2f}s | {pcie_delta_p95:+.2f}s | - |

### 1.3 实验三：HCCL_BUFFSIZE 三组值对比

| 方案 | HCCL_BUFFSIZE | 平均 step 耗时 | 平均 data_time | P95 耗时 | 通信尖峰数 | 推荐度 |
|------|---------------|----------------|----------------|----------|------------|--------|
| A | 25 | {scheme_a_time:.2f}s | {scheme_a_dt:.2f}s | {scheme_a_p95:.2f}s | {scheme_a_spikes} | {scheme_a_rating} |
| B | 128 | {scheme_b_time:.2f}s | {scheme_b_dt:.2f}s | {scheme_b_p95:.2f}s | {scheme_b_spikes} | {scheme_b_rating} |
| C | 512 | {scheme_c_time:.2f}s | {scheme_c_dt:.2f}s | {scheme_c_p95:.2f}s | {scheme_c_spikes} | {scheme_c_rating} |

### 1.4 通信优化综合效果

| 指标 | 总基线 (E1) | 最优组合 | 变化 | 变化率 |
|------|-------------|----------|------|--------|
| 平均 step 耗时 | {baseline_avg_time:.2f}s | {best_avg_time:.2f}s | {delta_time:+.2f}s | {ratio_time:+.1f}% |
| 平均 data_time | {baseline_avg_dt:.2f}s | {best_avg_dt:.2f}s | {delta_dt:+.2f}s | {ratio_dt:+.1f}% |
| 平均 memory | {baseline_avg_mem:.0f}MB | {best_avg_mem:.0f}MB | {delta_mem:+.0f}MB | {ratio_mem:+.1f}% |
| P95 step 耗时 | {baseline_p95_time:.2f}s | {best_p95_time:.2f}s | {delta_p95:+.2f}s | {ratio_p95:+.1f}% |
| 通信尖峰次数 (>{spike_threshold}s) | {baseline_spikes} | {best_spikes} | {delta_spikes:+d} | - |

**整体评估**: {overall_verdict}

### 1.5 最优通信配置组合

| 配置项 | 最优值 | 实验来源 |
|--------|--------|----------|
| HCCL_ALGO | {best_hccl_algo} | 实验一 |
| HCCL_INTRA_PCIE_ENABLE | {best_hccl_pcie} | 实验二 |
| HCCL_BUFFSIZE (MB) | {best_buffsize} | 实验三 |
| HCCL_ASYNC_LAUNCH | {hccl_async} | 固定值 |
| HOST_CACHE_CAPACITY | {host_cache} | 固定值 |
| ACLNN_PRINT_LEVEL | {aclnn_level} | 固定值 |

---

## 二、详细分析

### 2.1 通信耗时趋势

> 数据来源: {excel_file_path} — 「对比」Sheet

- 基线平均 step 耗时: {baseline_avg_time:.2f}s
- 最优方案平均 step 耗时: {best_avg_time:.2f}s
- 耗时波动变化: P95 从 {baseline_p95_time:.2f}s → {best_p95_time:.2f}s

### 2.2 通信尖峰分析

| 指标 | 基线 | 最优方案 | 变化 |
|------|------|----------|------|
| 通信尖峰次数 | {baseline_spikes} | {best_spikes} | {delta_spikes:+d} |
| 尖峰阈值 | {spike_threshold:.2f}s | {spike_threshold:.2f}s | - |
| 最大尖峰耗时 | {baseline_max_spike:.2f}s | {best_max_spike:.2f}s | {delta_max_spike:+.2f}s |

### 2.3 显存影响

- 基线平均 memory: {baseline_avg_mem:.0f}MB
- 最优方案平均 memory: {best_avg_mem:.0f}MB
- 分析: {mem_analysis}

---

## 三、结论与建议

### 3.1 通信优化总结

- **最优 HCCL_BUFFSIZE**: {best_buffsize} MB
- **性能提升幅度**: {improvement_pct:.1f}%
- **通信尖峰改善**: {spike_improvement}
- **显存影响**: {mem_impact}

### 3.2 下一步建议

1. {suggestion_1}
2. {suggestion_2}
3. {suggestion_3}

---

> **报告生成工具**: 通信与显存优化 Skill v1.0
> **数据来源**: Skill 07「step数据对比工具」Excel 汇总统计 Sheet
"""


# ============================================================================
# 显存优化对比报告模板
# ============================================================================

MEM_OPTIMIZE_REPORT_TEMPLATE = """
# 显存优化对比报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **NPU 数量**: {npu_count}
> **分析步数范围**: step {start_step} ~ {end_step}（去预热 step 1~{warmup_skip}）
> **Step 数据对比 Excel**: {excel_file_path}

---

## 一、关键结论

### 1.1 显存优化效果评估

| 指标 | 基线 (bucket={baseline_bucket}MB) | 最优方案 (bucket={best_bucket}MB) | 变化 | 变化率 |
|------|-----------------------------------|-----------------------------------|------|--------|
| 平均 step 耗时 | {baseline_avg_time:.2f}s | {best_avg_time:.2f}s | {delta_time:+.2f}s | {ratio_time:+.1f}% |
| 平均 data_time | {baseline_avg_dt:.2f}s | {best_avg_dt:.2f}s | {delta_dt:+.2f}s | {ratio_dt:+.1f}% |
| 平均 memory | {baseline_avg_mem:.0f}MB | {best_avg_mem:.0f}MB | {delta_mem:+.0f}MB | {ratio_mem:+.1f}% |
| 显存峰值 | {baseline_peak_mem:.0f}MB | {best_peak_mem:.0f}MB | {delta_peak:+.0f}MB | {ratio_peak:+.1f}% |
| P95 step 耗时 | {baseline_p95_time:.2f}s | {best_p95_time:.2f}s | {delta_p95:+.2f}s | {ratio_p95:+.1f}% |

**整体评估**: {overall_verdict}

### 1.2 DDP 配置详情

| 配置项 | 基线值 | 最优值 |
|--------|--------|--------|
| bucket_cap_mb (MB) | {baseline_bucket} | {best_bucket} |
| static_graph | {baseline_static} | {best_static} |
| gradient_as_bucket_view | {baseline_view} | {best_view} |
| find_unused_parameters | True | True |
| broadcast_buffers | False | False |

### 1.3 显存管理配置

| 配置项 | 值 |
|--------|-----|
| PYTORCH_NPU_ALLOC_CONF | {alloc_conf} |
| MULTI_STREAM_MEMORY_REUSE | {multi_stream} |
| TASK_QUEUE_ENABLE | {task_queue} |
| PYTORCH_NPU_MEM_FRACTION | {mem_fraction} |
| empty_cache 频率 | {empty_cache_freq} |

### 1.4 多组 bucket_cap_mb 对比

| 方案 | bucket_cap_mb | static_graph | 平均 step 耗时 | 平均 memory | P95 耗时 | 推荐度 |
|------|---------------|--------------|----------------|-------------|----------|--------|
| D1 | 25 | {d1_static} | {d1_time:.2f}s | {d1_mem:.0f}MB | {d1_p95:.2f}s | {d1_rating} |
| D2 | 50 | {d2_static} | {d2_time:.2f}s | {d2_mem:.0f}MB | {d2_p95:.2f}s | {d2_rating} |
| D3 | 128 | {d3_static} | {d3_time:.2f}s | {d3_mem:.0f}MB | {d3_p95:.2f}s | {d3_rating} |
| D4 | 256 | {d4_static} | {d4_time:.2f}s | {d4_mem:.0f}MB | {d4_p95:.2f}s | {d4_rating} |

---

## 二、详细分析

### 2.1 单步耗时趋势

> 数据来源: {excel_file_path} — 「对比」Sheet

- 基线平均 step 耗时: {baseline_avg_time:.2f}s
- 最优方案平均 step 耗时: {best_avg_time:.2f}s
- 耗时波动变化: P95 从 {baseline_p95_time:.2f}s → {best_p95_time:.2f}s

### 2.2 显存占用分析

| 指标 | 基线 | 最优方案 | 变化 |
|------|------|----------|------|
| 平均 memory | {baseline_avg_mem:.0f}MB | {best_avg_mem:.0f}MB | {delta_avg_mem:+.0f}MB |
| 峰值 memory | {baseline_peak_mem:.0f}MB | {best_peak_mem:.0f}MB | {delta_peak_mem:+.0f}MB |
| 显存碎片率 | {baseline_frag:.1f}% | {best_frag:.1f}% | {delta_frag:+.1f}% |

### 2.3 empty_cache 效果

- empty_cache 频率: {empty_cache_freq}
- empty_cache 对 data_time 的影响: {empty_cache_impact}
- 显存碎片清理效果: {frag_cleaning_effect}

---

## 三、结论与建议

### 3.1 显存优化总结

- **最优 bucket_cap_mb**: {best_bucket} MB
- **static_graph 设置**: {best_static}
- **性能提升幅度**: {improvement_pct:.1f}%
- **显存占用变化**: {mem_change_desc}
- **显存碎片改善**: {frag_improvement}

### 3.2 下一步建议

1. {suggestion_1}
2. {suggestion_2}
3. {suggestion_3}

---

> **报告生成工具**: 通信与显存优化 Skill v1.0
> **数据来源**: Skill 07「step数据对比工具」Excel 汇总统计 Sheet
"""


# ============================================================================
# 通信+显存优化汇总报告模板
# ============================================================================

COMM_MEM_SUMMARY_REPORT_TEMPLATE = """
# 通信与显存优化汇总报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **NPU 数量**: {npu_count}
> **分析步数范围**: step {start_step} ~ {end_step}

---

## 一、总体结论

### 1.1 优化效果总览

| 阶段 | 优化项 | 基线耗时 | 优化后耗时 | 提升幅度 |
|------|--------|----------|------------|----------|
| 通信优化 | HCCL_BUFFSIZE | {comm_baseline_time:.2f}s | {comm_optimized_time:.2f}s | {comm_improvement:+.1f}% |
| 显存优化 | bucket_cap_mb + 显存管理 | {mem_baseline_time:.2f}s | {mem_optimized_time:.2f}s | {mem_improvement:+.1f}% |
| **综合** | 通信 + 显存 | {total_baseline_time:.2f}s | {total_optimized_time:.2f}s | {total_improvement:+.1f}% |

### 1.2 最优配置组合

**通信配置**:

```bash
export HCCL_BUFFSIZE={best_hccl_buffsize}
export HCCL_ALGO="{best_hccl_algo}"
export HCCL_ASYNC_LAUNCH={best_hccl_async}
export HCCL_INTRA_PCIE_ENABLE={best_hccl_pcie}
export HOST_CACHE_CAPACITY={best_host_cache}
export ACLNN_PRINT_LEVEL={best_aclnn_level}
```

**显存配置**:

```bash
export PYTORCH_NPU_ALLOC_CONF="{best_alloc_conf}"
export MULTI_STREAM_MEMORY_REUSE={best_multi_stream}
export TASK_QUEUE_ENABLE={best_task_queue}
export PYTORCH_NPU_MEM_FRACTION={best_mem_fraction}
```

**DDP 配置**:

```python
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb={best_bucket_cap_mb},
    gradient_as_bucket_view={best_gradient_view},
    static_graph={best_static_graph},
    find_unused_parameters=True,
    broadcast_buffers=False,
)
```

---

## 二、通信优化部分

### 2.1 实验一：HCCL_ALGO 配置 vs 不配置

| 方案 | HCCL_ALGO | 平均 step 耗时 | 平均 data_time | P95 耗时 | 推荐度 |
|------|-----------|----------------|----------------|----------|--------|
| E1（基线） | 不设置（自适应） | {comm_e1_time:.2f}s | {comm_e1_dt:.2f}s | {comm_e1_p95:.2f}s | {comm_e1_rating} |
| E2 | level0:ring;level1:H-D_R | {comm_e2_time:.2f}s | {comm_e2_dt:.2f}s | {comm_e2_p95:.2f}s | {comm_e2_rating} |

**HCCL_ALGO 收益**: {comm_algo_improvement:+.1f}%

### 2.2 实验二：HCCL_INTRA_PCIE_ENABLE 0 vs 1

| 方案 | HCCL_INTRA_PCIE_ENABLE | 平均 step 耗时 | 平均 data_time | P95 耗时 | 推荐度 |
|------|------------------------|----------------|----------------|----------|--------|
| F1（基线） | 0（关闭） | {comm_f1_time:.2f}s | {comm_f1_dt:.2f}s | {comm_f1_p95:.2f}s | {comm_f1_rating} |
| F2 | 1（开启） | {comm_f2_time:.2f}s | {comm_f2_dt:.2f}s | {comm_f2_p95:.2f}s | {comm_f2_rating} |

**HCCL_INTRA_PCIE_ENABLE 收益**: {comm_pcie_improvement:+.1f}%

### 2.3 实验三：HCCL_BUFFSIZE 对比

| 方案 | HCCL_BUFFSIZE | 平均 step 耗时 | 平均 data_time | P95 耗时 | 推荐度 |
|------|---------------|----------------|----------------|----------|--------|
| A | 25 | {comm_a_time:.2f}s | {comm_a_dt:.2f}s | {comm_a_p95:.2f}s | {comm_a_rating} |
| B | 128 | {comm_b_time:.2f}s | {comm_b_dt:.2f}s | {comm_b_p95:.2f}s | {comm_b_rating} |
| C | 512 | {comm_c_time:.2f}s | {comm_c_dt:.2f}s | {comm_c_p95:.2f}s | {comm_c_rating} |

### 2.4 通信优化结论

- **最优 HCCL_ALGO**: {comm_best_algo}（实验一）
- **最优 HCCL_INTRA_PCIE_ENABLE**: {comm_best_pcie}（实验二）
- **最优 HCCL_BUFFSIZE**: {best_hccl_buffsize} MB（实验三）
- **综合性能提升**: {comm_improvement:.1f}%
- **详细报告**: 见 通信优化对比报告

---

## 三、显存优化部分

### 3.1 bucket_cap_mb 对比

| 方案 | bucket_cap_mb | 平均 step 耗时 | 平均 memory | P95 耗时 | 推荐度 |
|------|---------------|----------------|-------------|----------|--------|
| D1 | 25 | {mem_d1_time:.2f}s | {mem_d1_mem:.0f}MB | {mem_d1_p95:.2f}s | {mem_d1_rating} |
| D2 | 50 | {mem_d2_time:.2f}s | {mem_d2_mem:.0f}MB | {mem_d2_p95:.2f}s | {mem_d2_rating} |
| D3 | 128 | {mem_d3_time:.2f}s | {mem_d3_mem:.0f}MB | {mem_d3_p95:.2f}s | {mem_d3_rating} |
| D4 | 256 | {mem_d4_time:.2f}s | {mem_d4_mem:.0f}MB | {mem_d4_p95:.2f}s | {mem_d4_rating} |

### 3.2 显存管理效果

| 配置项 | 优化前 | 优化后 |
|--------|--------|--------|
| 显存碎片率 | {frag_before:.1f}% | {frag_after:.1f}% |
| 显存峰值 | {peak_before:.0f}MB | {peak_after:.0f}MB |
| empty_cache 频率 | 不调用 | {empty_cache_freq} |

### 3.3 显存优化结论

- **最优 bucket_cap_mb**: {best_bucket_cap_mb} MB
- **static_graph**: {best_static_graph}
- **性能提升**: {mem_improvement:.1f}%
- **详细报告**: 见 显存优化对比报告

---

## 四、Excel 文件路径

| 对比项 | Excel 文件 |
|--------|-----------|
| 通信优化对比 | {comm_excel_path} |
| 显存优化对比 | {mem_excel_path} |
| 综合最优 vs 基线 | {final_excel_path} |

---

## 五、进一步优化建议

基于验证结果，建议尝试以下优化方向（需用户确认）：

| 建议方向 | 具体操作 | 预期收益 |
|----------|----------|----------|
{suggestion_table}

是否继续执行建议方案？(y/n)

---

> **报告生成工具**: 通信与显存优化 Skill v1.0
> **数据来源**: Skill 07「step数据对比工具」Excel 汇总统计 Sheet
"""


# ============================================================================
# 执行前确认清单模板
# ============================================================================

COMM_MEM_EXECUTION_CONFIRM_TEMPLATE = """
┌──────────────────────────────────────────────────────────────────────┐
│ 通信与显存优化 — 执行前确认清单                                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│ 请确认以下操作是否执行：                                                │
│                                                                      │
│ === 通信优化 · 实验一：HCCL_ALGO 对比 ===                              │
│ [ ] 1. HCCL_ALGO 不设置，训练 {train_steps} 步，取回日志（log_E1）      │
│ [ ] 2. HCCL_ALGO=level0:ring;level1:H-D_R，训练 {train_steps} 步，     │
│      取回日志（log_E2）                                                 │
│ [ ] 3. 使用 Skill 03 对比 log_E1 vs log_E2                            │
│                                                                      │
│ === 通信优化 · 实验二：HCCL_INTRA_PCIE_ENABLE 对比 ===                  │
│ [ ] 4. HCCL_INTRA_PCIE_ENABLE=0，训练 {train_steps} 步，取回日志       │
│      （log_F1）                                                        │
│ [ ] 5. HCCL_INTRA_PCIE_ENABLE=1，训练 {train_steps} 步，取回日志       │
│      （log_F2）                                                        │
│ [ ] 6. 使用 Skill 03 对比 log_F1 vs log_F2                            │
│                                                                      │
│ === 通信优化 · 实验三：HCCL_BUFFSIZE 对比 ===                           │
│ [ ] 7. HCCL_BUFFSIZE=25，训练 {train_steps} 步，取回日志（log_A）       │
│ [ ] 8. HCCL_BUFFSIZE=128，训练 {train_steps} 步，取回日志（log_B）      │
│ [ ] 9. HCCL_BUFFSIZE=512，训练 {train_steps} 步，取回日志（log_C）      │
│ [ ] 10. 使用 Skill 03 对比 log_A / log_B / log_C                      │
│                                                                      │
│ === 显存优化部分 ===                                                   │
│ [ ] 11. 设置 DDP 配置（bucket_cap_mb=25）                              │
│ [ ] 12. 启动训练（{train_steps} 步），取回日志（log_D1）                │
│ [ ] 13. 重复步骤 12（bucket_cap_mb=50），取回日志（log_D2）             │
│ [ ] 14. 重复步骤 12（bucket_cap_mb=128），取回日志（log_D3）            │
│ [ ] 15. 重复步骤 12（bucket_cap_mb=256），取回日志（log_D4）            │
│ [ ] 16. 叠加显存管理参数（PYTORCH_NPU_ALLOC_CONF 等）                   │
│ [ ] 17. 启动训练（{train_steps} 步），取回日志（log_mem_opt）           │
│ [ ] 18. 使用 Skill 03 生成多组对比 Excel                                │
│                                                                      │
│ === 报告生成 ===                                                       │
│ [ ] 19. 生成通信优化对比报告（含实验一/二/三）                           │
│ [ ] 20. 生成显存优化对比报告                                            │
│ [ ] 21. 生成汇总报告                                                   │
│                                                                      │
│ 配置信息:                                                              │
│   配置文件: {config_file}                                              │
│   NPU 数量: {npu_count}                                                │
│   训练步数: {train_steps}                                              │
│   static_graph: {static_graph}                                         │
│                                                                      │
│ SSH 连接: {ssh_info}                                                   │
│ 代码路径: {code_path}                                                  │
│ 训练日志路径: {log_path}                                               │
│                                                                      │
│ 是否继续执行？(y/n)                                                     │
└──────────────────────────────────────────────────────────────────────┘
"""
