# 数据预处理优化 — 汇总报告

> 生成时间: {{report_time}}
> 模型: {{model_name}}
> 平台: {{npu_platform}}

---

## 1. 概要

| 项目 | 值 |
|------|------|
| 扫描修改点 | {{scan_count}} 个 |
| 验证方案数 | {{plan_count}} 个 |
| 总训练次数 | {{train_count}} 次 |
| 总训练时间 | {{total_train_time}} |
| 统计区间 | step 11~300 |

---

## 2. 方案对比

| 方案 | 修改内容 | 1机 step 11~300 均值 | 收益 | 8机 step 均值 | 8机收益 | 结论 |
|------|---------|---------------------|------|-------------|--------|------|
{{#each plans}}
| {{name}} | {{content}} | {{step_time_1m}} | {{benefit_1m}} | {{step_time_8m}} | {{benefit_8m}} | {{conclusion}} |
{{/each}}

---

## 3. 单机 vs 多机对比

| 指标 | 优化前 | 优化后 | 收益 |
|------|--------|--------|------|
| 1 机 step 耗时 | {{baseline_1m}} | {{optimized_1m}} | {{benefit_1m}} |
| 8 机 step 耗时 | {{baseline_8m}} | {{optimized_8m}} | {{benefit_8m}} |
| 8 机线性度 | {{linearity_before}} | {{linearity_after}} | {{linearity_delta}} |
| NPU 使用率 | {{npu_util_before}} | {{npu_util_after}} | {{npu_util_delta}} |

---

## 4. 训练日志详细对比

### 4.1 基线训练

| 指标 | 值 |
|------|------|
| 平均 step time | {{baseline_avg_step}} |
| 平均 data_time | {{baseline_avg_data}} |
| P95 step time | {{baseline_p95_step}} |
| 最大 step time | {{baseline_max_step}} |

### 4.2 最优方案训练

| 指标 | 值 |
|------|------|
| 平均 step time | {{optimized_avg_step}} |
| 平均 data_time | {{optimized_avg_data}} |
| P95 step time | {{optimized_p95_step}} |
| 最大 step time | {{optimized_max_step}} |

---

## 5. ★ 最优方案

### 5.1 修改内容

{{#each modifications}}
{{index}}. **{{title}}**
   - 文件: `{{file_path}}:{{line_number}}`
   - 修改: {{description}}
{{/each}}

### 5.2 综合收益

- 单机: {{overall_benefit_1m}}
- 多机: {{overall_benefit_8m}}
- 关键改善:
{{#each improvements}}
  - {{this}}
{{/each}}

### 5.3 建议

{{recommendation}}

---

## 6. 是否有必要修改？

| 收益范围 | 建议 |
|---------|------|
| 收益 > 10% | ✅ 强烈建议修改 |
| 收益 5-10% | ⚠️ 建议修改 |
| 收益 2-5% | ⚠️ 根据项目时间安排决定 |
| 收益 < 2% | ❌ 暂不建议修改 |

**当前评估**: {{necessity_assessment}}

---

## 7. 进一步建议

{{#each suggestions}}
- {{this}}
{{/each}}

---

## 8. 参考数据

> 以下为 OneModel 感知模型在昇腾 910B 上的实测参考：
>
> | 指标 | 优化前 | 优化后 | 收益 |
> |------|--------|--------|------|
> | 1 机 step 耗时 | 6.92s | 5.21s | ↓22.7% |
> | 8 机 step 耗时 | 8.69s | 6.53s | ↓24.8% |
> | 8 机线性度 | 79.6% | 79.8% | +0.2pp |
> | NPU 使用率 | <20% | >90% | 显著提升 |
