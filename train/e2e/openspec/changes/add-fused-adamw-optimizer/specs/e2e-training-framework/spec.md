## ADDED Requirements

### Requirement: 融合 AdamW 优化器支持
框架 MUST 支持在优化器配置中启用 PyTorch 的 fused AdamW 优化器。当配置中指定 `fused=True` 时，框架 MUST 使用融合后的 CUDA kernel 执行优化器更新步骤，以减少 kernel launch 开销并提升训练性能。

#### Scenario: 配置融合 AdamW 优化器
- **WHEN** 训练配置的 `optim_wrapper.optimizer` 指定 `type='AdamW'` 且 `fused=True`
- **THEN** 框架 MUST 构建 AdamW 优化器实例并启用 fused 实现，在 CUDA 环境下使用融合 kernel 执行参数更新

#### Scenario: 自动降级到标准 AdamW
- **WHEN** 配置指定 `fused=True` 但运行环境不支持（PyTorch < 2.0 或 CPU 设备）
- **THEN** 框架 MUST 自动降级使用标准 AdamW 实现，不抛出错误或警告

#### Scenario: 配置文件示例
- **WHEN** 用户在 `entry.py` 中配置 `optim_wrapper=dict(optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01, fused=True))`
- **THEN** 框架 MUST 正确解析配置并创建启用 fused 的 AdamW 优化器

#### Scenario: 性能验证
- **WHEN** 使用 fused AdamW 进行训练
- **THEN** 训练吞吐量（samples/sec 或 iterations/sec）MUST 不低于使用标准 AdamW 的基准值，且在典型配置下预期提升 5-15%

#### Scenario: 数值一致性
- **WHEN** 使用 fused AdamW 进行训练
- **THEN** 模型的损失曲线和收敛行为 MUST 与使用标准 AdamW 保持数值等价（允许浮点精度范围内的微小差异）