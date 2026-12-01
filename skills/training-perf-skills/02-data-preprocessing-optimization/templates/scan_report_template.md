# 数据预处理优化 — 扫描分析报告

> 生成时间: {{scan_time}}
> 代码路径: {{code_path}}

---

## 1. 扫描概要

| 项目 | 值 |
|------|------|
| 扫描时间 | {{scan_time}} |
| 代码路径 | `{{code_path}}` |
| 框架类型 | {{framework}} |
| NPU 平台 | {{npu_platform}} |
| 训练循环类型 | {{loop_type}} |
| 匹配修改点 | {{match_count}} 个（P0: {{p0_count}}, P1: {{p1_count}}） |

---

## 2. 框架匹配结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 训练框架 | {{framework_status}} | {{framework_detail}} |
| data_preprocessor 配置 | {{dp_config_status}} | {{dp_config_detail}} |
| PassthroughDataPreprocessor | {{passthrough_dp_status}} | {{passthrough_dp_detail}} |
| async_prefetch | {{async_status}} | {{async_detail}} |
| cast_metadata | {{cast_status}} | {{cast_detail}} |
| 元数据容器/字段可诊断性 | {{meta_diagnosability_status}} | {{meta_diagnosability_detail}} |

---

## 3. 优化点列表

### 🔴 P0 — 必须修复

{{#each p0_items}}
#### 优化点 {{index}}：{{title}}
- **文件**: `{{file_path}}:{{line_number}}`
- **当前状态**: {{current_state}}
- **问题**: {{problem_description}}
- **方案**: {{solution}}
- **参考代码**:
  ```python
  {{reference_code}}
  ```
- **预估收益**: {{estimated_benefit}}
- **修复成本**: {{fix_cost}}

{{/each}}

### 🟡 P1 — 建议修复

{{#each p1_items}}
#### 优化点 {{index}}：{{title}}
- **文件**: `{{file_path}}:{{line_number}}`
- **当前状态**: {{current_state}}
- **问题**: {{problem_description}}
- **方案**: {{solution}}
- **预估收益**: {{estimated_benefit}}

{{/each}}

---

## 4. 验证点清单

| # | 验证点 | 验证方法 | 预期结果 | 优先级 |
|---|--------|---------|---------|--------|
| V1 | 功能正确性 | 对比修改前后 loss 曲线 | loss 完全一致 | P0 |
| V2 | 性能收益 | 对比 step 11~200 均值 | 耗时下降 >15% | P0 |
| V3 | 多机线性度 | 对比 1机 vs 8机 线性度 | 线性度不下降 | P1 |
| V4 | NPU 利用率 | npu-smi 监控 | 利用率 >90% | P1 |
| V5 | 显存占用 | 对比修改前后显存 | 显存增加 <10% | P2 |

---

## 5. DEBUG 日志建议（可选）

{{#if debug_log_recommended}}
建议注入 DEBUG 日志以精确定位预处理各环节耗时：

```python
import time
import logging
logger = logging.getLogger('mmengine')

def _prefetch():
    try:
        t0 = time.time()
        with torch.npu.stream(self.stream):
            idx, data_batch = next(dataloader_iter)
            t1 = time.time()
            data_batch = self.data_preprocessor(data_batch, True)
            t2 = time.time()
            cast_metadata(data_batch)
            t3 = time.time()
            logger.debug(f"[async_prefetch] step={{idx}}: load={t1-t0:.3f}s, h2d={t2-t1:.3f}s, meta={t3-t2:.3f}s")
            return idx, data_batch
    except StopIteration:
        return None, None
```

**前置条件**: 需要先安装 Skill 06「训练DEBUG日志框架」
{{else}}
当前扫描未发现需要额外 DEBUG 日志的复杂场景，可选跳过。
{{/if}}

---

## 6. 建议优化顺序

1. {{recommendation_1}}
2. {{recommendation_2}}
3. {{recommendation_3}}

> **收益预估口径**（SKILL.md §11.4 铁律 6）：step 耗时下降 ≈ 主线程可隐藏
> 预处理耗时占比 ×0.8；历史实测带宽 4%~25%（轻量模型 <5%，重负载多传感器可达 20%+）。
> 本仓库数值必须来自实施前的量化测量，禁止引用其他项目数字。
