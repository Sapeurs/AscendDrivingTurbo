## Why

训练性能优化是端到端模型开发中的关键需求。当前项目使用标准的 AdamW 优化器，每次 optimizer.step() 都会触发多个独立的 CUDA kernel launch（梯度计算、权重衰减、一阶矩更新、二阶矩更新、参数更新等），导致显著的 kernel launch 开销和内存读写次数。PyTorch 2.0+ 提供的 `fused=True` 参数可以将这些操作融合到单个 CUDA kernel 中执行，能够显著降低 kernel launch 开销，减少全局内存访问次数，从而提升训练吞吐量。**特别是在大模型训练场景下，融合优化器可以带来可观的性能提升。**

## What Changes

- 在所有使用 AdamW 优化器的训练配置中添加 `fused=True` 参数
- 更新相关文档说明融合优化器的使用方式和性能收益
- 添加兼容性检查，确保在 PyTorch 版本不支持 fused 参数时能够优雅降级到标准实现

## Capabilities

### New Capabilities

<!-- 无新capability，这是对现有训练框架的性能优化 -->

### Modified Capabilities

- `e2e-training-framework`: 新增对融合 AdamW 优化器的支持，提升训练性能。优化器配置规格现在要求支持 `fused` 参数以启用 kernel fusion。

## Impact

**Affected Code:**
- 所有包含 AdamW 优化器配置的 `entry.py` 文件（当前已知：`project/configs/e2e/mo_occ_train/entry.py`）
- 可能需要更新优化器构建逻辑以确保正确传递 `fused` 参数

**Dependencies:**
- 需要 PyTorch 2.0 或更高版本（fused AdamW 从 PyTorch 2.0 开始支持）
- CUDA 环境（fused 优化器仅支持 CUDA 设备）

**Performance:**
- 预期训练吞吐量提升：在典型端到端模型上可提升 5-15%（具体取决于模型大小、batch size 和硬件配置）
- 内存占用可能略有降低（减少中间结果的内存读写）

**Compatibility:**
- 向后兼容：如果 PyTorch 版本不支持 fused 参数，应自动降级到标准实现
- 仅对 CUDA 训练有效，CPU 训练将忽略 fused 参数