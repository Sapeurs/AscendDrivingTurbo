# Helios 适配 DiffSynth-Studio Patch

在 DiffSynth-Studio 中新增 **Helios（14B 实时长视频生成模型）** 的完整训练/推理能力，
并包含面向 **Ascend NPU（910B）** 的 stage-1 训练性能优化。
按第 3 节流程操作后，代码处于唯一确定的状态，训练/推理行为可复现。

## 1. 版本与环境前置

**仓库版本锁定**（与 `repo_config.txt` 一致，环境构建必须用这些 commit）：

| 仓库 | 克隆地址 | 锁定 commit | 用途 |
|------|---------|------------|------|
| DiffSynth-Studio | https://github.com/modelscope/DiffSynth-Studio.git | `660b60364d1a8e91e4ef29aa632723149e0ed121` | 代码基线（patch 应用目标） |
| MindSpeed | https://gitcode.com/Ascend/MindSpeed.git | `c357f9d2fd6f35365c9dc86f4792b8779420b667` | USP 依赖（NPU 侧并行支持） |
| long-context-attention | https://github.com/feifeibear/long-context-attention.git | `7a52abd669efb35e550680a239e1745b620b2bae` | yunchang（USP ring attention），需叠加 `yunchang.patch` |
| x_base（x_gen） | 产品部 `AscendCloud-AIGC-6.5.307-20260630144211.zip`（非 git，解压后取其中 `x_gen/x_base` 目录） | `3.0.6` | USP 序列并行基础库（SP/FSDP/PHAA 等），需 `pip install -e .` |

| 其他要求 | 说明 |
|------|------|
| 硬件 | Ascend 910B（USP 功能需 8 卡/16 芯片环境） |
| 软件 | Python 3.11，torch 2.9.0 + torch_npu 2.9.0 |
| 依赖 | `transformers==5.15.0`、`accelerate==1.14.0`、`peft==0.18.0`、`diffusers==0.39.0`（**需打过 Helios patch 的版本**，提供 `HeliosTransformer3DModel`/`HeliosScheduler`） |
| 可选 | `deepspeed`（ZeRO-3 训练） |
| 权重 | Helios-Base（~30G，6 shards） |

> 脚本内的路径（模型、数据集、输出、`ASCEND_RT_VISIBLE_DEVICES`）均为开发机示例，使用前需改为本机实际值。

## 2. Patch 列表

| 文件 | md5 | 内容 |
|------|-----|------|
| `training_framework_resume_and_logs.patch` | `229430ebef8a6f2b18a3018d9424cf34` | 训练框架通用增强（断点续训 + per-rank 日志，模型无关） |
| `helios_inference.patch` | `1d759adcbae39fadbfc82f4b5724d1ec` | Helios 单卡推理（T2V/I2V/V2V，含 LoRA + partial 权重加载） |
| `helios_usp_sequence_parallel.patch` | `6fca30f4005c76884266a3c626d123bf` | USP 统一序列并行（x_base + yunchang，推理/训练共用） |
| `helios_training.patch` | `bdd7c29f176447211282e09553630402` | Helios 训练（数据预处理 + LoRA/选择性全参，DDP/FSDP/ZeRO-3/USP） |
| `helios_stage1_perf.patch` | `2407a106865a334f9bcc64fc9f0bea39` | stage-1 NPU 训练性能（融合 RoPE、bf16 norm、融合 npu_rms_norm、SP 组随机数同步） |

## 3. 环境构建（可复现流程）

```bash
# 3.1 安装依赖：克隆并锁定 3 个 git 仓库 + 安装 x_base 本地包
git clone https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed && git checkout c357f9d && pip install -e . && cd ..

git clone https://github.com/feifeibear/long-context-attention.git
cd long-context-attention && git checkout 7a52abd && git apply yunchang.patch && pip install -e . && cd ..

git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio && git checkout 660b603 && cd ..

# x_base（USP 序列并行依赖，版本 3.0.6）
# 来源：产品部 AscendCloud-AIGC-6.5.307-20260630144211.zip，解压后使用其中的 x_gen/x_base 目录
cd /home/ma-user/AscendCloud/aigc_inference/torch_npu/x_gen/x_base
pip install -e .
cd ..
```

```bash
# 3.2 按顺序应用 patch（有依赖，勿乱序），在 DiffSynth-Studio 目录内执行
cd DiffSynth-Studio
git am training_framework_resume_and_logs.patch
git am helios_inference.patch
git am helios_usp_sequence_parallel.patch
git am helios_training.patch
git am helios_stage1_perf.patch

# 3.3 校验 + 安装
git diff 4c8e6d5          # 输出为空即构建成功
pip install -e .
```

**版本一致性说明**：第 1 节的 commit 锁定 + 第 3.3 步的终态校验（`git diff 4c8e6d5` 为空）
共同保证构建出的代码状态唯一、与验证环境逐字节一致。只要校验通过，即可复现相同的
训练/推理行为，无需了解 patch 包的内部构成或版本历史。

补充：
- `git am` 时出现的 trailing whitespace 警告来自原提交本身，可忽略；不想保留提交可用
  `git apply` 替代（顺序同上）。
- 若曾用 `prepare_usp.sh` 准备过环境：它对 DiffSynth-Studio 应用过早期子集补丁
  `helios_usp.patch`（内容为本 patch 包的子集）。在 3.2 之前先在 DiffSynth-Studio 目录执行
  `git checkout -- . && git clean -fd`（注意先备份自己的改动）恢复到干净基线，再应用本 patch 包。

## 4. 启动推理

推理脚本位于 `examples/helios/model_inference/`，先修改脚本内的
`--base_model_path`（Helios-Base 权重目录）、`--lora_path`/`--partial_path`
（训练产出的 ckpt 目录及其 `transformer_partial.pth`，不用 LoRA 则删掉这两项）、
`ASCEND_RT_VISIBLE_DEVICES`，然后：

```bash
# 文生视频（T2V）
bash examples/helios/model_inference/helios-base_t2v.sh
# 图生视频（I2V，需 --image_path）
bash examples/helios/model_inference/helios-base_i2v.sh
# 视频生视频（V2V）
bash examples/helios/model_inference/helios-base_v2v.sh
```

后台运行：`nohup bash examples/helios/model_inference/helios-base_t2v.sh > infer_t2v.log 2>&1 &`

关键参数（`infer_helios.py`）：

| 参数 | 说明 |
|------|------|
| `--sample_type` | `t2v` / `i2v` / `v2v` |
| `--lora_path` / `--partial_path` | 训练 ckpt 目录 / 目录内 `transformer_partial.pth`（不加载 LoRA 时省略） |
| `--num_frames` / `--fps` | 帧数（99）/ 帧率 |
| `--prompt` | 文本提示词 |
| `--guidance_scale` | CFG 强度（示例 5.0） |
| `--num_inference_steps` | 采样步数（base 模型示例用 50；训练后 ckpt 按配方调整） |
| `--output_folder` | 视频输出目录 |
| `--disable_flash_attention` | NPU 上未启用高性能 attention 时加上 |

多卡 USP 推理（8 卡，脚本尾部有注释示例）：

```bash
torchrun --standalone --nproc_per_node=8 examples/helios/model_inference/infer_helios.py \
    --base_model_path <Helios-Base> --transformer_path <Helios-Base> \
    --lora_path <ckpt目录> --partial_path <ckpt目录>/transformer_partial.pth \
    --sample_type t2v --num_frames 99 --prompt "..." \
    --use_usp --sp_size 8 --ulysses_size 8 --output_folder <输出目录>
```

## 5. 启动训练

分两步：先数据预处理（视频+文本 → latent 缓存），再训练。
脚本位于 `examples/helios/model_training/`，同样先改路径。

**Step 1：数据预处理**

```bash
bash examples/helios/model_training/data_process/Helios-DataProcess.sh
```

- 修改 `DATASET_PATH`（视频目录，需含 `metadata.csv`）、`--output_path`（缓存输出目录）、`ASCEND_RT_VISIBLE_DEVICES`
- 只需 VAE + text_encoder，把每个样本编码为 `.pth` 缓存供训练读取

**Step 2：训练**

```bash
bash examples/helios/model_training/full/Helios-Train.sh
```

- 修改 `--dataset_base_path`（指向 Step 1 缓存目录）、`--model_path`、`--output_path`、`ASCEND_RT_VISIBLE_DEVICES`
- 训练策略：LoRA（rank=128，覆盖全部 Linear + patch_embedding）+ multi_term_memory_patch
  （patch_short/mid/long）全参微调；DDP bf16 混合精度
- 产出：`pytorch_lora_weights.safetensors` + `transformer_partial.pth` + `config.json`，
  可直接用于第 4 节推理（`--lora_path` 指 ckpt 目录、`--partial_path` 指其中 pth 文件）

多卡/USP 训练：

| 方式 | 配置 | 说明 |
|------|------|------|
| 多卡 DDP | `accelerate_config_ddp.yaml`（改 `num_processes`/`machine_rank`） | 与 Helios 源码一致的标准多卡 |
| FSDP / ZeRO-3 | `accelerate_config_fsdp.yaml` / `accelerate_config_zero3.yaml` | ZeRO-3 只能跑 bf16 |
| 8 卡 USP | `full/Helios-Train-USP.sh`（FSDP + `--use_usp --sp_size 2`） | DP 切参数 × SP 切序列 |

断点续训：训练中断后在原 `--output_path` 基础上加
`--resume_from_checkpoint <output_path>/resume-step-{步数}-epoch-{epoch}`。

常用参数（`train.py`）：`--lora_rank` / `--lora_alpha` / `--lora_dropout`、
`--learning_rate`、`--num_epochs`、`--seed`、`--use_gradient_checkpointing`、
`--task "sft:train"`（数据预处理为 `"sft:data_process"`）。

## 6. 功能验证（冒烟）

| 项 | 命令/步骤 | 通过标准 |
|----|----------|---------|
| 单卡推理 | 第 4 节三个 `.sh` | T2V/I2V/V2V 出视频，与原始 Helios 输出对齐 |
| 8 卡 USP 推理 | 第 4 节 torchrun 命令 | 结果与单卡一致 |
| 训练闭环 | 第 5 节两步（短训） | 产出 ckpt 能被推理链路加载出视频 |
| 续训 | 中断后 `--resume_from_checkpoint` | 从 `resume-step-*` 目录恢复，loss 连续 |
| stage1_perf | 同配置 step 时间对比；`--seed` 首步 loss 对照 | step 时间下降；loss 与 fp32-norm 基线差 ~1 ULP |

## 7. 注意事项

1. **USP patch 含 breaking change（最高优先级）**：`xfuser/__init__.py` 重写后不再导出旧 API
   （`usp_attn_forward`、`initialize_usp`、`get_sp_group` 等），仍被
   `diffsynth/pipelines/wan_video.py:96`（Wan2.2）、`diffsynth/pipelines/mova_audio_video.py:58`
   （MoVA）、`diffsynth/models/wan_animate_2_dit.py:290`（WanAnimate）引用，
   直接合入会打碎这些模型的 USP。处理：旧实现移入兼容模块（如 `xfuser/wan_usp_compat.py`）
   并保留 deprecated 导出，或先单独出修复 PR。
2. **stage1_perf 数值变化**：norm 归约由 fp32 改 bf16，与 fp32-norm 基线 ~1 ULP 差异
   （loss 曲线基本一致、非 bit 级相同，`--seed` 可对照）；`npu_rms_norm` 融合是 runtime
   monkey-patch 仅训练生效，RoPE 融合与 bf16 norm 在推理路径（NPU）同样自动生效。
3. **外部依赖**：diffusers 0.39.0 需带 Helios patch；x_base（3.0.6）、MindSpeed、
    long-context-attention（yunchang）均为 USP 运行必需，版本必须按第 1 节锁定。
4. **已知小问题**（可另出 fix PR）：`runner.py` 日志 format 串中 `rank{rank}` 非 f-string；
   use_usp 分支 `args.use_usp` 直接属性访问（`args=None` 时崩）。

## 8. 回滚

| 场景 | 操作 |
|------|------|
| `git am` 中途失败 | `git am --abort` |
| 应用后撤销（未 push） | `git reset --hard <应用前 HEAD>` |
| 已 push | 每个 patch 是独立 commit，按需 `git revert <sha>`（可只回滚某一项，如 stage1_perf） |
