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
| 统计区间 | step 11~200 |

---

## 2. 方案对比

| 方案 | 修改内容 | 1机 step 11~200 均值 | 收益 | 8机 step 均值 | 8机收益 | 结论 |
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

## 8. 判读参考

> 收益判读口径（SKILL.md §11.4 铁律 6 / Phase 6）：
>
> | 收益范围 | 判读 |
> |---------|------|
> | > 10% | ✅ 强烈建议保留 |
> | 5~10% | ⚠️ 建议保留 |
> | 2~5% | ⚠️ 视项目时间安排 |
> | < 2% | ❌ 瓶颈大概率不在数据搬运，回退并转其他 Skill |
>
> 辅助信号：data_time 应显著下降（预处理离场直接计量）；P95 改善常大于均值改善；
> 显存 +1 驻留 batch 属预期；多机线性度不得下降。
