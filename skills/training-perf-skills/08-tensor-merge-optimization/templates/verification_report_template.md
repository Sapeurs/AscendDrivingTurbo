# Tensor 合并优化 — 汇总报告

> 生成时间: {{report_time}}
> 代码路径: `{{code_path}}`
> NPU 平台: {{npu_platform}}

---

## 1. 概要

| 项目 | 值 |
|------|------|
| 扫描案例数 | {{scan_count}} 个 |
| 验证方案数 | {{plan_count}} 个 |
| 总训练次数 | {{train_count}} 次 |
| 总训练时间 | {{total_time}} |
| 统计区间 | step {{stat_start}} ~ {{stat_end}} |

---

## 2. 方案对比

| 方案 | 修复内容 | step {{stat_start}}~{{stat_end}} 均值 | 收益 | vs 预估 | 结论 |
|------|---------|--------------------------------------|------|---------|------|
| 基线 | — | {{baseline_time}}s | — | — | — |
{{#each results}}
| {{plan_name}} | {{fix_description}} | {{step_time}}s | ↓{{benefit}}% | {{vs_estimate}} | {{conclusion}} |
{{/each}}
| 组合 | {{combined_plans}} | {{combined_time}}s | ↓{{combined_benefit}}% | — | ★ 最优 |

---

## 3. 详细方案说明

{{#each results}}
### {{plan_name}}: {{fix_description}}

**修改前**:
```python
{{before_code}}
```

**修改后**:
```python
{{after_code}}
```

**修改文件**: `{{file_path}}:{{line_number}}`

**训练结果**:
- step 耗时: {{step_time}}s（基线 {{baseline_time}}s）
- 收益: ↓{{benefit}}%
- data_time: {{data_time}}s
- memory: {{memory}}MB

**结论**: {{conclusion}}

---
{{/each}}

## 4. ★ 最优方案

- **修复内容**:
{{#each optimal_fixes}}
  {{index}}. {{fix_description}}
{{/each}}
- **综合收益**: ↓{{total_benefit}}%（{{baseline_time}}s → {{optimal_time}}s）
- **关键改善**:
  - 算子调度次数从 N 次降为 1 次
  - Cube 利用率提升，AI Core Free Time 降低
  - NPU AI Core 空闲时间减少

---

## 5. 是否有必要修改？

| 收益区间 | 建议 |
|---------|------|
| > 5% | ✅ 建议修改 |
| 2-5% | ⚠️ 根据项目时间安排决定 |
| < 2% | ❌ 暂不建议修改 |

**本方案综合收益**: ↓{{total_benefit}}% → {{modify_recommendation}}

---

## 6. 进一步建议

{{#each suggestions}}
- {{suggestion}}
{{/each}}

### NPU 适配注意事项
- NPU 缺乏海量线程掩盖 → 小算子调度开销更敏感，合并收益更显著
- stack 合并后需确认内存增量可接受（显存余量）
- 不同形状的 Tensor 无法直接 stack，需 padding 或分开处理
- 合并后如遇 OOM，考虑分批 stack（如每 32 个一组）

---

## 7. 方案状态追踪表

| 阶段 | 方案 | 状态 | 完成度 | 关键指标 | 收益 | 备注 |
|------|------|------|--------|---------|------|------|
| 基线训练 | 原始代码 | ✅ | 100% | {{baseline_time}}s | — | — |
{{#each status_table}}
| {{stage}} | {{plan}} | {{status}} | {{progress}} | {{metric}} | {{benefit}} | {{note}} |
{{/each}}
| 汇总报告 | — | ✅ | 100% | — | ↓{{total_benefit}}% | 完成 |
