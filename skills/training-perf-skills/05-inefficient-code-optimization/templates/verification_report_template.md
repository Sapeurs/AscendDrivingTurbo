# 低效代码优化 — 汇总报告

> 生成时间: {{report_time}}
> 模型: {{model_name}}
> 平台: {{npu_platform}}

---

## 1. 概要

| 项目 | 值 |
|------|------|
| 扫描案例 | {{scan_count}} 个 |
| 验证方案 | {{plan_count}} 个 |
| 总训练次数 | {{train_count}} 次 |
| 总训练时间 | {{total_train_time}} |
| 统计区间 | step 11~200 |

---

## 2. 方案对比

| 方案 | 修复内容 | step 11~200 均值 | 收益 | vs 预估 | 结论 |
|------|---------|-----------------|------|---------|------|
{{#each plans}}
| {{name}} | {{content}} | {{step_time}} | {{benefit}} | {{vs_estimated}} | {{conclusion}} |
{{/each}}

---

## 3. 单机 vs 多机对比

| 指标 | 优化前 | 优化后 | 收益 |
|------|--------|--------|------|
| 1 机 step 耗时 | {{baseline_1m}} | {{optimized_1m}} | {{benefit_1m}} |
| 8 机 step 耗时 | {{baseline_8m}} | {{optimized_8m}} | {{benefit_8m}} |
| 8 机线性度 | {{linearity_before}} | {{linearity_after}} | {{linearity_delta}} |

---

## 4. ★ 最优方案

- **修复内容**:
{{#each modifications}}
  {{index}}. {{description}}
{{/each}}
- **综合收益**: {{overall_benefit}}
- **关键改善**:
{{#each improvements}}
  - {{this}}
{{/each}}
- **建议**: {{recommendation}}

---

## 5. 是否有必要修改？

| 收益范围 | 建议 |
|---------|------|
| > 5% | ✅ 建议修改 |
| 2-5% | ⚠️ 根据项目时间安排决定 |
| < 2% | ❌ 暂不建议修改 |

**当前评估**: {{necessity_assessment}}

---

## 6. NPU 代码适配注意事项

- NPU 缺乏海量线程掩盖 → 小算子调度开销更敏感
- ARM CPU 搬运能力弱于 X86 → 碎片化传输代价更大
- 部分算子（如 torch.inverse）在 NPU 上走通用路径 → 设备往返代价被放大

---

## 7. 参考数据

> OneModel 感知模型实测参考：
>
> | 指标 | 优化前 | 优化后 | 收益 |
> |------|--------|--------|------|
> | 1 机 step 耗时 | 4.89s | 4.49s | ↓8.1% |
> | 8 机 step 耗时 | 5.81s | 5.32s | ↓8.4% |
> | 8 机线性度 | 84.2% | 84.5% | +0.3pp |
