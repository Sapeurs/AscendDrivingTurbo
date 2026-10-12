# mg_hf_convert

HuggingFace ↔ Megatron 权重转换与验证工具

## 概述

`mg_hf_convert` 是一个双向转换工具，用于在 HuggingFace transformers 检查点和自洽的 Megatron 风格分片/legacy 格式之间进行转换。

### 核心特性

- **双向转换**: HF → MG 和 MG → HF 无损转换
- **往返验证**: 确保转换后权重位精确匹配
- **TP/PP 分区**: 支持张量并行和流水线并行切分
- **可扩展架构**: 3 步即可添加新模型架构
- **资源门控**: 自动检查内存和 CPU 需求
- **多格式支持**: legacy 和 sharded 两种输出格式

### 支持的模型架构

| 架构名称 | 适用模型 | 特性 |
|---------|---------|------|
| `llama_like` | Llama-2/3, Mistral, Yi, Baichuan, InternLM, Qwen2/2.5 | 标准 LLaMA-like 架构 |
| `qwen3_vl` | Qwen3-VL 系列 | 视觉语言模型，`model.language_model.*` 前缀 |
| `qwen3_5` | Qwen3.5 系列 | 混合注意力（linear_attn + self_attn）+ MTP |

## 快速开始

### 安装

```bash
pip install -e .
```

### 合成测试模型

```bash
python -m mg_hf_convert.examples.make_tiny_model tiny_models
```

### 运行完整验证

```bash
./examples/run_all.ps1 tiny_models output
```

## 真实模型验证

### Qwen3-VL-2B-Instruct

**模型特征**:
- 28 层 Transformer，全注意力机制
- 视觉编码器：315 个权重（`model.visual.*`）
- 语言模型前缀：`model.language_model.*`
- 总权重数：625 个

**验证命令**:
```bash
# HF → MC
python -m mg_hf_convert convert \
  --direction hf2mg --format sharded --tp 1 --pp 1 \
  --input /path/to/Qwen3-VL-2B-Instruct \
  --output /path/to/mc_output \
  --arch qwen3_vl

# MC → HF
python -m mg_hf_convert convert \
  --direction mg2hf --format sharded --tp 1 --pp 1 \
  --input /path/to/mc_output \
  --output /path/to/hf_reconstructed \
  --arch qwen3_vl

# 验证
python -m mg_hf_convert verify \
  --hf-path /path/to/Qwen3-VL-2B-Instruct \
  --mg-path /path/to/mc_output \
  --arch qwen3_vl
```

**验证结果 (TP=1)**:
- ✅ Round-trip 验证：**passed, max_abs_err = 0.0**
- ✅ 完整性检查：keys_match, shapes_match, dtypes_match, no_nan_inf
- ✅ 手动逐 key 比对：625/625 keys **bit-exact match**

**验证命令 (TP=2)**:
```bash
# HF → MC (TP=2)
python -m mg_hf_convert convert \
  --direction hf2mg --format sharded --tp 2 --pp 1 \
  --input /path/to/Qwen3-VL-2B-Instruct \
  --output /path/to/mc_output_tp2 \
  --arch qwen3_vl

# MC → HF (TP=2)
python -m mg_hf_convert convert \
  --direction mg2hf --format sharded --tp 2 --pp 1 \
  --input /path/to/mc_output_tp2 \
  --output /path/to/hf_reconstructed_tp2 \
  --arch qwen3_vl

# 验证
python -m mg_hf_convert verify \
  --hf-path /path/to/Qwen3-VL-2B-Instruct \
  --mg-path /path/to/mc_output_tp2 \
  --arch qwen3_vl
```

**验证结果 (TP=2)**:
- ✅ Round-trip 验证：**passed, max_abs_err = 0.0**
- ✅ 完整性检查：keys_match, shapes_match, dtypes_match, no_nan_inf
- ✅ 手动逐 key 比对：625/625 keys **bit-exact match**

### Qwen3.5-2B

**模型特征**:
- 24 层混合架构：18 层线性注意力 + 6 层全注意力
- 视觉编码器：297 个权重（`model.visual.*`）
- MTP 层：15 个权重（`mtp.*`）
- 特殊处理：QKV 拆分基于 tensor shape 而非 config 声明
- 总权重数：632 个

**验证命令**:
```bash
# HF → MC
python -m mg_hf_convert convert \
  --direction hf2mg --format sharded --tp 1 --pp 1 \
  --input /path/to/Qwen3.5-2B \
  --output /path/to/mc_output \
  --arch qwen3_5

# MC → HF
python -m mg_hf_convert convert \
  --direction mg2hf --format sharded --tp 1 --pp 1 \
  --input /path/to/mc_output \
  --output /path/to/hf_reconstructed \
  --arch qwen3_5

# 验证
python -m mg_hf_convert verify \
  --hf-path /path/to/Qwen3.5-2B \
  --mg-path /path/to/mc_output \
  --arch qwen3_5
```

**验证结果 (TP=1)**:
- ✅ Round-trip 验证：**passed, max_abs_err = 0.0**
- ✅ 完整性检查：keys_match, shapes_match, dtypes_match, no_nan_inf
- ✅ 手动逐 key 比对：632/632 keys **bit-exact match**

**验证命令 (TP=2)**:
```bash
# HF → MC (TP=2)
python -m mg_hf_convert convert \
  --direction hf2mg --format sharded --tp 2 --pp 1 \
  --input /path/to/Qwen3.5-2B \
  --output /path/to/mc_output_tp2 \
  --arch qwen3_5

# MC → HF (TP=2)
python -m mg_hf_convert convert \
  --direction mg2hf --format sharded --tp 2 --pp 1 \
  --input /path/to/mc_output_tp2 \
  --output /path/to/hf_reconstructed_tp2 \
  --arch qwen3_5

# 验证
python -m mg_hf_convert verify \
  --hf-path /path/to/Qwen3.5-2B \
  --mg-path /path/to/mc_output_tp2 \
  --arch qwen3_5
```

**验证结果 (TP=2)**:
- ✅ Round-trip 验证：**passed, max_abs_err = 0.0**
- ✅ 完整性检查：keys_match, shapes_match, dtypes_match, no_nan_inf
- ✅ 手动逐 key 比对：632/632 keys **bit-exact match**

**技术挑战与解决**:
1. **Transformers 版本兼容性**：`qwen3_5` model_type 未被识别 → 添加 config.json fallback
2. **QKV 拆分尺寸错误**：config 声明 `num_heads=8` 但实际 Q 投影为 16 头 → 改为 shape-driven 拆分
3. **混合注意力架构**：linear_attn 和 mtp key 需要 passthrough → 独立处理非标准 key
4. **TP>1 gather 逻辑错误**：QKV gather 使用 config.num_heads 导致 shape 不匹配 → 改为 shape-driven 推断实际 Q 头数

## 3 步扩展指南

### 步骤 1: 添加映射模块

在 `mg_hf_convert/mapping/` 下创建新的映射文件：

```python
# mg_hf_convert/mapping/my_arch.py
from .base import BaseMapping
from ..registry import register_mapping

@register_mapping("my_arch")
class MyArchMapping(BaseMapping):
    def hf_to_mg(self, state_dict, config):
        # 实现 HF → MG 转换逻辑
        pass
    
    def mg_to_hf(self, state_dict, config):
        # 实现 MG → HF 转换逻辑
        pass
```

### 步骤 2: 注册到 registry

使用 `@register_mapping` 装饰器自动注册（已在步骤 1 中完成）。

### 步骤 3: 更新 mapping.yaml

在 `examples/mapping.yaml` 中添加模型配置：

```yaml
families:
  my_family:
    arch: my_arch
    formats: [legacy, sharded]
    tp_choices: [1, 2, 4, 8]
    pp_choices: [1, 2, 4]
    spec:
      make_vocab_size_divisible_by: 128
    models:
      - name: my-model-1b
        num_layers: 24
        hidden_size: 2048
        num_heads: 16
        kv_heads: 4
        ffn_hidden_size: 5440
        vocab_size: 32000
        tied_embeddings: false
```

## 范围声明

**重要**: 本工具生成的 MG 格式是自洽的内部格式，**不是**官方 Megatron-LM 的二进制兼容格式。

- ✅ 支持本工具生成的 MG 格式之间的转换和验证
- ❌ 不支持直接加载官方 Megatron-LM 检查点
- ❌ 不保证与未来版本的 Megatron-LM 兼容

如需与官方 Megatron-LM 交互，请使用 NVIDIA 官方工具。

## 子命令参考

### inspect

检查模型检查点格式和参数：

```bash
mg-hf-convert inspect <model_path> [--mapping <mapping.yaml>]
```

### gate

检查资源是否满足转换需求：

```bash
mg-hf-convert gate --mapping <mapping.yaml> --tp <tp_size> --pp <pp_size>
```

### convert

执行权重转换：

```bash
mg-hf-convert convert <input> <output> \
  --format <legacy|sharded> \
  --tp <tp_size> \
  --pp <pp_size> \
  --mapping <mapping.yaml> \
  --direction <hf2mg|mg2hf>
```

### verify

验证转换结果：

```bash
mg-hf-convert verify <converted> <original> --mapping <mapping.yaml>
```

### smoke

冒烟测试：加载转换后的模型并运行前向传播：

```bash
mg-hf-convert smoke <model_path>
```

## 测试矩阵

测试覆盖以下组合：

| 模型 | 格式 | TP | PP | 方向 | 总计 |
|------|------|----|----|------|------|
| tiny-gqa-untied | legacy, sharded | 1, 2 | 1, 2 | hf2mg, mg2hf | 16 |
| tiny-mha-tied | legacy, sharded | 1, 2 | 1, 2 | hf2mg, mg2hf | 16 |
| **总计** | | | | | **32** |

所有组合必须通过：
- 往返验证（位精确）
- 完整性验证（键集、形状、dtype、无 NaN/Inf）

### 强制冒烟测试用例

1. tiny-gqa-untied + legacy + TP1PP1
2. tiny-gqa-untied + sharded + TP2PP2
3. tiny-mha-tied + legacy + TP1PP2
4. tiny-mha-tied + sharded + TP2PP1

## 错误代码参考

| 代码 | 含义 | 场景 |
|------|------|------|
| 0 | 成功 | 所有操作正常完成 |
| 1 | 通用错误 | 未分类的错误 |
| 2 | 资源不足 | gate 检查失败（内存/CPU 不足） |
| 3 | 配置无效 | inspect 找不到模型或配置错误 |
| 4 | 转换失败 | convert 过程中发生错误 |
| 5 | 验证失败 | verify 检测到不匹配 |
| 6 | 冒烟失败 | smoke 测试失败（NaN 或加载错误） |

## 依赖项

- Python >= 3.10
- torch >= 2.5.0
- transformers >= 4.40.0
- numpy >= 1.26.0
- safetensors >= 0.7.0
- PyYAML >= 5.4.0
- psutil >= 5.9.0

开发依赖：
- pytest >= 9.0.0

## 运行测试

```bash
pytest tests/ -v
```

运行特定测试：

```bash
pytest tests/test_mapping.py -v
pytest tests/test_layout.py::TestTensorParallelSplit -v
```

## 许可证

Apache License 2.0

## 贡献

欢迎贡献！请确保：
1. 所有测试通过
2. 新架构遵循 3 步扩展指南
3. 添加相应的测试用例
4. 更新文档

## 致谢

本项目受 Megatron-LM 和 HuggingFace transformers 启发，旨在简化两者之间的模型迁移工作流。
