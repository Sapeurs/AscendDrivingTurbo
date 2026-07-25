## Context

当前项目使用 MMEngine 的 OptimWrapper 来封装 PyTorch 的 AdamW 优化器。在训练过程中，每次调用 `optimizer.step()` 都会触发多个独立的 CUDA kernel：梯度裁剪、权重衰减、动量更新、参数更新等。这些独立的 kernel launch 会带来显著的性能开销，特别是在大 batch size 和大模型场景下。

PyTorch 2.0 引入了 fused AdamW 优化器，通过 `fused=True` 参数可以将这些操作融合到单个 CUDA kernel 中执行，减少 kernel launch 开销和全局内存访问次数。

**技术背景:**
- MMEngine OptimWrapper 通过配置字典构建优化器
- PyTorch 2.0+ 的 AdamW 支持 `fused` 参数（仅 CUDA）
- 当前训练配置在 `project/configs/e2e/mo_occ_train/entry.py` 等文件中定义

## Goals / Non-Goals

**Goals:**
- 在所有使用 AdamW 优化器的训练配置中添加 `fused=True` 参数
- 确保兼容性：在不支持 fused 的环境下自动降级
- 提供文档说明使用方式和性能收益
- 保持配置的简洁性，不增加用户认知负担

**Non-Goals:**
- 不修改 MMEngine 或 PyTorch 源码
- 不改变优化器的数学行为或超参数
- 不引入新的优化器类型或替代方案
- 不处理其他优化器类型（如 SGD、Adam 等）

## Decisions

### Decision 1: 配置方式 - 直接在 optimizer dict 中添加 fused 参数

**选择:** 在配置文件的 `optimizer=dict(type='AdamW', lr=..., fused=True)` 中直接添加参数

**备选方案:**
1. ❌ 在代码中硬编码 fused=True - 缺乏灵活性，难以调试
2. ❌ 通过环境变量控制 - 配置不透明，难以追溯
3. ✅ 在配置文件中显式声明 - 配置清晰、可追溯、易于覆盖

**理由:**
- 配置文件方式最符合 MMEngine 的设计理念
- 用户可以在不同训练配置中灵活选择是否启用 fused
- 配置文件是训练实验的 source of truth

### Decision 2: 兼容性处理 - 利用 PyTorch 自动降级机制

**选择:** 依赖 PyTorch 的默认行为（不支持 fused 时忽略该参数）

**备选方案:**
1. ❌ 添加版本检查代码 - 增加维护负担，且 PyTorch 已经处理了这种情况
2. ✅ 直接传递 fused=True，让 PyTorch 处理兼容性 - 最简单、最可靠

**理由:**
- PyTorch 2.0+ 会自动处理：如果不支持 fused 或设备是 CPU，会忽略该参数并使用标准实现
- 避免在配置系统或代码中添加额外的版本检查逻辑
- 用户代码无需修改，只需升级 PyTorch 版本即可获得性能提升

### Decision 3: 影响范围 - 所有 AdamW 配置文件

**选择:** 更新所有包含 AdamW 优化器的 `entry.py` 配置文件

**当前需要更新的文件:**
- `project/configs/e2e/mo_occ_train/entry.py`

**实施策略:**
- 使用 grep 搜索所有包含 `optimizer=dict(type='AdamW'` 的配置文件
- 批量更新或逐个确认更新
- 在代码审查时检查是否有遗漏的新配置文件

## Risks / Trade-offs

### Risk 1: PyTorch 版本兼容性问题
**风险:** 用户使用 PyTorch < 2.0 版本时可能出现参数错误

**缓解措施:**
- PyTorch 的 AdamW 实现对于未知参数采用忽略策略，不会报错
- 在文档中明确说明建议使用 PyTorch 2.0+
- 如果确实出现兼容性问题，可以添加版本检查逻辑

### Risk 2: 数值精度差异
**风险:** fused 实现可能与标准实现在数值上存在微小差异

**缓解措施:**
- PyTorch 官方保证 fused 实现的数学等价性
- 在训练前进行简单的数值验证测试
- 监控训练曲线，确保损失收敛行为一致

### Risk 3: 性能收益不确定
**风险:** 实际性能提升可能因模型、batch size、硬件等因素而异

**缓解措施:**
- 在关键训练配置上进行基准测试，记录性能数据
- 在文档中说明性能收益的预期范围（通常 5-15%）
- 对于性能敏感场景，建议用户自行测试验证

### Trade-off: 配置文件数量增加
**权衡:** 需要更新多个配置文件，增加维护成本

**理由:**
- 这是一个一次性的修改，后续新增配置可以遵循模板
- 配置文件分散在不同训练场景，无法集中管理
- 性能收益远大于维护成本

## Migration Plan

### Phase 1: 准备阶段
1. 搜索并确认所有需要更新的配置文件
2. 确认测试环境的 PyTorch 版本 >= 2.0
3. 准备性能基准测试脚本

### Phase 2: 实施阶段
1. 更新 `project/configs/e2e/mo_occ_train/entry.py`
2. 搜索并更新其他包含 AdamW 的配置文件
3. 运行单元测试，确保配置正确加载
4. 进行小规模训练测试，验证优化器行为

### Phase 3: 验证阶段
1. 运行完整的训练流程，对比性能数据
2. 检查训练曲线，确保数值稳定性
3. 更新相关文档

### Rollback 策略
- 如果发现问题，可以立即移除 `fused=True` 参数
- 配置文件修改不涉及代码变更，回滚成本极低
- 建议在修改前备份原始配置文件

## Open Questions

1. **Q:** 是否需要为 CPU-only 训练环境添加特殊处理？
   **A:** PyTorch 会自动处理，CPU 环境下 fused 参数被忽略。无需特殊处理。

2. **Q:** 是否需要在配置中显式添加注释说明 fused 的作用？
   **A:** 建议添加注释，提升配置可读性。示例：
   ```python
   optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01, fused=True),  # fused=True 提升 CUDA 训练性能
   ```

3. **Q:** 是否需要对其他优化器类型也进行类似优化？
   **A:** 当前仅关注 AdamW，这是项目中最常用的优化器。如果未来有需求，可以单独提 PR。