# Helios 模型 NPU 训练与推理适配

本目录提供 Helios 框架在昇腾 NPU 上的训练与推理适配补丁，在基线代码上应用补丁后即可使用 NPU 进行分布式训练和推理：

- `adapt-npu-training.patch`：NPU 分布式训练适配
- `adapt-npu-infer.patch`：NPU 推理适配（基于训练补丁生成，需先应用训练补丁）

## 1 训练适配补丁（adapt-npu-training.patch）

补丁共修改 5 个文件，覆盖以下适配点：

| 文件 | 适配点 |
|------|--------|
| `helios/modules/helios_kernels/attention_dispatch.py` | NPU 上无 CUDA 版 flash-attn3/2 kernel，回退到 `torch_npu.npu_fusion_attention` 融合注意力，并提供 `flash_attn_func` / `flash_attn_varlen_func` 的等价实现 |
| `helios/modules/helios_kernels/fp32_rmsnorm.py` | 移除 FP32RMSNorm 在 NPU 上不可用的限制 |
| `helios/modules/transformer_helios.py` | `pad_for_3d_conv` 对 bfloat16 输入先升 fp32 再做 replicate pad（`aclnnReplicationPad3d` 不支持 bf16），语义等价 |
| `scripts/training/train_ddp_npu.sh` | 新增 NPU DDP 训练启动脚本（HCCL 通信、NPU 内存分配器、HuggingFace 离线等环境变量配置） |
| `train_helios.py` | 引入 `torch_npu.contrib.transfer_to_npu` 自动设备迁移；NPU 上跳过 flash norm / flash rope 替换；分布式通信 backend 在 NPU 上切换为 hccl |

### 1.1 启动训练

```bash
# 默认 16 卡，默认配置 stage_1_init.yaml
bash scripts/training/train_ddp_npu.sh

# 指定卡数和配置
NUM_NPU=8 bash scripts/training/train_ddp_npu.sh stage_1_post.yaml
```

配置文件位于 `scripts/training/configs/`，通过 `NUM_NPU` 环境变量指定卡数。

## 2 推理适配补丁（adapt-npu-infer.patch）

补丁共修改 4 个文件，覆盖以下适配点：

| 文件 | 适配点 |
|------|--------|
| `helios/diffusers_version/scheduling_helios_diffusers.py` | 调度器中间量（sigmas、sigma_t/sigma_s0）统一转 fp32；高精度计算由 double 降为 float |
| `helios/diffusers_version/transformer_helios_diffusers.py` | `pad_for_3d_conv` 对 bfloat16 输入先升 fp32 再做 replicate pad（`aclnnReplicationPad3d` 不支持 bf16）；RoPE 使用 `torch_npu.npu_rotary_mul`（interleave 模式），batch > 1 时逐样本调用（`aclnnRotaryPositionEmbedding` 不支持带 batch 的 cos/sin） |
| `infer_helios.py` | 引入 `torch_npu.contrib.transfer_to_npu` 自动设备迁移；NPU 上跳过 flash norm / flash rope 替换与 CUDA flash-attn 分支 |
| `train_helios.py` | LoRA 权重加载指定 `pytorch_lora_weights.safetensors` 文件名 |

### 2.1 运行推理

```bash
python infer_helios.py
```

参数详见 `python infer_helios.py --help`。

## 3 应用补丁

在 Helios 基线代码仓库根目录按顺序执行（推理补丁基于训练补丁生成，必须后应用）：

```bash
git apply adapt-npu-training.patch
git apply adapt-npu-infer.patch
```

或使用 `git am`：

```bash
git am adapt-npu-training.patch
git am adapt-npu-infer.patch
```

只需训练或只需推理时，可单独应用训练补丁；推理补丁依赖训练补丁对 `train_helios.py` 的修改，不可单独应用。

## 4 环境要求

- NPU 环境：torch、torch_npu、CANN
- diffusers（补丁依赖 `diffusers.utils.import_utils.is_torch_npu_available`）
- accelerate（启动脚本使用 `accelerate launch` 拉起分布式训练）
