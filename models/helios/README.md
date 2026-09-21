# Helios 模型 NPU 训练适配

本目录提供 Helios 训练框架在昇腾 NPU 上进行训练的适配补丁（`adapt-npu-training.patch`），在基线代码上应用补丁后即可使用 NPU 进行分布式训练。

## 1 补丁内容

补丁共修改 5 个文件，覆盖以下适配点：

| 文件 | 适配点 |
|------|--------|
| `helios/modules/helios_kernels/attention_dispatch.py` | NPU 上无 CUDA 版 flash-attn3/2 kernel，回退到 `torch_npu.npu_fusion_attention` 融合注意力，并提供 `flash_attn_func` / `flash_attn_varlen_func` 的等价实现 |
| `helios/modules/helios_kernels/fp32_rmsnorm.py` | 移除 FP32RMSNorm 在 NPU 上不可用的限制 |
| `helios/modules/transformer_helios.py` | `pad_for_3d_conv` 对 bfloat16 输入先升 fp32 再做 replicate pad（`aclnnReplicationPad3d` 不支持 bf16），语义等价 |
| `scripts/training/train_ddp_npu.sh` | 新增 NPU DDP 训练启动脚本（HCCL 通信、NPU 内存分配器、HuggingFace 离线等环境变量配置） |
| `train_helios.py` | 引入 `torch_npu.contrib.transfer_to_npu` 自动设备迁移；NPU 上跳过 flash norm / flash rope 替换；分布式通信 backend 在 NPU 上切换为 hccl |

## 2 使用方法

### 2.1 应用补丁

在 Helios 基线代码仓库根目录执行：

```bash
git apply adapt-npu-training.patch
```

或使用 `git am`：

```bash
git am adapt-npu-training.patch
```

### 2.2 启动训练

```bash
# 默认 16 卡，默认配置 stage_1_init.yaml
bash scripts/training/train_ddp_npu.sh

# 指定卡数和配置
NUM_NPU=8 bash scripts/training/train_ddp_npu.sh stage_1_post.yaml
```

配置文件位于 `scripts/training/configs/`，通过 `NUM_NPU` 环境变量指定卡数。

## 3 环境要求

- NPU 环境：torch、torch_npu、CANN
- diffusers（补丁依赖 `diffusers.utils.import_utils.is_torch_npu_available`）
- accelerate（启动脚本使用 `accelerate launch` 拉起分布式训练）
