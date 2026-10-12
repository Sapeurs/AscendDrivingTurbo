# 低效代码排查报告

> 生成时间: {{scan_time}}
> 代码路径: `{{code_path}}`

---

## 1. 扫描概要

| 项目 | 值 |
|------|------|
| 扫描时间 | {{scan_time}} |
| 代码路径 | `{{code_path}}` |
| 匹配案例数 | {{match_count}} 个（P0: {{p0_count}}, P1: {{p1_count}}, P2: {{p2_count}}） |
| NPU 平台 | {{npu_platform}} |

---

## 2. 🔴 P0 — 必须立即修复（按预估收益排序）

{{#each p0_items}}
### Top {{index}}: [{{case_id}}] {{title}}
- **文件**: `{{file_path}}:{{line_number}}`
- **问题代码**: `{{problem_code}}`
- **问题**: {{problem_description}}
- **根因分析**: {{root_cause}}
- **修复方案**:
  ```python
  {{fix_code}}
  ```
- **预估收益**: {{estimated_benefit}}（参考实测：{{reference_benefit}}）
- **修复成本**: {{fix_cost}}

{{/each}}

---

## 3. 🟡 P1 — 应尽快修复

{{#each p1_items}}
### {{index}}: [{{case_id}}] {{title}}
- **文件**: `{{file_path}}:{{line_number}}`
- **问题代码**: `{{problem_code}}`
- **修复方案**: {{solution}}
- **预估收益**: {{estimated_benefit}}

{{/each}}

---

## 4. 🟢 P2 — 有时间再修

{{#each p2_items}}
### {{index}}: [{{case_id}}] {{title}}
- **文件**: `{{file_path}}:{{line_number}}`
- **问题**: {{problem_description}}

{{/each}}

---

## 5. 建议优化顺序

1. {{recommendation_1}} — 预估收益 {{benefit_1}}，修复成本 {{cost_1}}
2. {{recommendation_2}} — 预估收益 {{benefit_2}}，修复成本 {{cost_2}}
3. {{recommendation_3}} — 预估收益 {{benefit_3}}，修复成本 {{cost_3}}

> **参考**: OneModel 感知模型实测 — 三大高频问题合计修复后：
> - 1 机 step 耗时: 4.89s → 4.49s（↓8.1%）
> - 8 机 step 耗时: 5.81s → 5.32s（↓8.4%）
