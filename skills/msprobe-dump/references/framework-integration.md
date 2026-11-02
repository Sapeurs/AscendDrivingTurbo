# 大模型训练框架接入 dump

> 来源：`docs/zh/best_practices/dump_enable_guide.md`、`docs/zh/best_practices/train_debug_guide.md`。
>
> ⚠️ **重要事实**：官方使能指南**没有环境变量开关**，全部为"config.json + 最小代码插入"。且 dump_enable_guide.md 中 MindSpeed-LLM / MindSpeed-MM / LLaMA-Factory / accelerate+DeepSpeed / torchtitan / verl(fsdp) 各节的插入点**以截图呈现**（正文无步骤文字）——不要向用户杜撰"一条 env 使能"，应按下表给出**插入位置**并由用户在对应文件中找 train_step/forward 边界。

## 1. 通用方法：定位任意框架的插入点

在启动脚本最前面 monkey-patch 一个必然被调用的 API，打印调用栈找 `train_step`/`forward_backward` 边界：

```python
import torch, torch.nn.functional as F, traceback
original_linear = F.linear
def custom_linear(*args, **kwargs):
    print("="*50, "\n调用F.linear,调用栈如下:")
    traceback.print_stack()
    return original_linear(*args, **kwargs)
F.linear = custom_linear
```

栈里"每个迭代恰好执行一次"的函数（如 `train_step`、`forward_backward_func`、`execute_train_step`）就是 start/stop+step 的包裹点。实例化 `PrecisionDebugger` 放在训练入口导包后位置。

## 2. 各框架插入点速查

| 框架 | 插入位置 | 依据 |
|---|---|---|
| LLaMA-Factory | 训练循环（trainer.train 内每迭代）处包 start/stop/step | 官方截图（dump_enable_guide.md "LLaMA-Factory" 节，需打开原文档看图） |
| MindSpeed-LLM / Megatron | `train_step`（forward_backward_func 前后） | 官方截图；训练侧 API 前缀 MindSpeed=mindspeed.ops |
| accelerate + DeepSpeed | engine.train_batch / 迭代边界 | 官方截图 |
| torchtitan (FSDP2) | 每步 train step 边界 | 官方截图 |
| verl (fsdp 后端) | `verl/workers/fsdp_workers.py`（确定性使能、generate_sequences、update_actor、compute_log_prob、compute_ref_log_prob 五处） | 截图+train_debug_guide §2.3.3.3 指明文件 |
| verl (megatron 后端) | `verl/workers/megatron_workers.py`，同 fsdp 方式 | train_debug_guide |
| verl (sglang rollout) | **有完整文字配方**，见 §3 | dump_enable_guide |
| MMEngine 系（mmdet/mmcls/自研 Runner，`train_cfg.type` 自定义 Loop） | 实际 Loop 类的 `run_iter()`（包住 `runner.model.train_step`）；**有完整实测配方**，见 §6 | 实测：BEV 感知模型，CANN 8.3 + torch 2.7.1 + mmengine |
| MSAdapter | 复用 `msprobe.mindspore` 接口（注意 import 顺序），见 mindspore-dump.md §MSAdapter | msadapter_data_dump_instruct |

层级映射：跨训推框架比对（如 Megatron 训练 vs vLLM 推理命名不一致）用 `-lm mapping.yaml` 做 Module 映射，示例见 `docs/zh/examples/layer_mapping_example.md`、`docs/zh/examples/mindspeed_llamafactory_mapping_example.md`。

## 3. 已验证完整配方：verl + sglang（eager）

实测版本：CANN 8.5.0 / py3.11 / torch 2.7.1 / torch_npu 2.7.1.post2 / verl 0.7.1 / sglang 0.5.8 / MindSpeed 2.3.0_core_r0.12.1 / Megatron-LM core_v0.12.1。

1）写 config.json（同通用规范，见 config-json.md）。

2）改 `sglang/srt/model_executor/model_runner.py` 的 `ModelRunner`：

```python
# __init__ 末尾：
from msprobe.pytorch import PrecisionDebugger, seed_all
seed_all(mode=True)
self.debugger = PrecisionDebugger(config_path="/home/config.json")

# forward 开头：
if hasattr(self, 'debugger'):
    self.debugger.start(model=self.model, rank_id=self.gpu_id)   # DP 场景必须 rank_id

# forward 结尾：
if hasattr(self, 'debugger'):
    self.debugger.stop()
    self.debugger.step()
```

3）verl 启动脚本追加（仅 eager）：

```
actor_rollout_ref.rollout.enforce_eager=True
actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend="ascend"
actor_rollout_ref.rollout.engine_kwargs.sglang.disable_cuda_graph=True
```

4）ray 托管 NPU 导致卡不可见时：`export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1`。

（SGLang ≥0.5.11 也可不改源码，用 `--msprobe-dump-config` 启动参数，见 inference-eval-dump.md。）

## 4. RL 训练场景排查顺序（train_debug_guide §2.3.3）

基础推理检查 → reward 检查 → 基础训练检查 → resharding 权重同步检查 → **训推一致性**（`actor_rollout_ref.rollout.calculate_log_probs=True`，logp_diff 阈值 0.01）→ 长稳。
先关随机源：`data.shuffle=False`、`trainer.balance_batch=False`、`actor_rollout_ref.actor.use_dynamic_bsz=False`；一致性比对要求 `mini_batch_num==1` 且 `gac==1`、`data.max_response_length=1`、`use_remove_padding=True`。
verl 一致性专用预处理采集文档：≥v0.7.0 用 `dump/verl_async_consistency_preprocess_dump.md`；0.9.0.dev 用 `dump/verl_v1_trainer_consistency_preprocess_dump.md`；<v0.7.0 用 `dump/verl_fsdp_consistency_preprocess_dump.md` / `dump/verl_megatron_consistency_preprocess_dump.md`。

## 5. 训练侧公共配套（任意框架）

- **比对前对齐 CheckList**：超参/环境变量脚本 diff（`msprobe config_check` 或 ConfigChecker 两行接入：`ConfigChecker.apply_patches(fmk)` + `ConfigChecker(model, shell_path, output_zip_path, fmk)`）；三方库版本（git 分支 + `pip list`）；输入数据、模型结构打印、权重初始化（同 ckpt/同 seed）；CANN/驱动/TorchNPU 升到配套最新。
- **缩小复现规模**：TP/PP/CP/SP/EP 结构不动，减 batch/减层到最小可复现。
- **场景→采集策略**（先 dump 什么）：
  - 溢出/NaN：选首个异常 step，dump 该 step 前向+反向（statistics+mix）；配 `INF_NAN_MODE_ENABLE=1` 或 nan_check task。
  - 第一步 Loss 差异：最早分歧 step，双端 dump 后 `msprobe graph_visualize` 找首个发散节点。
  - 长稳 Loss/gnorm 跳变：Loss 跳变=前一 step 反向+当前 step 前向；gnorm 跳变=当前 step 反向；不确定 step 用 TrainerMon 监测（`from msprobe.pytorch import TrainerMon`，详见 train_debug_guide §4.6）。
  - 加完工具现象消失（疑似踩踏）：`ASCEND_LAUNCH_BLOCKING=1` 确认 + config 改 `async_dump: true` 再采。
  - 结果不确定：双次 `summary_mode: "md5"` dump，找同入不同出的首个算子；`torch.randn` 改 CPU 生成后搬卡。
- **定位后三板斧**：提精度 / API 搬 CPU / 融合算子拆小算子。

## 6. 已验证完整配方：MMEngine 系（自研 Runner + 自定义 Loop）

实测环境：CANN 8.3.RC1 / Ascend910 / py3.11 / torch 2.7.1 / torch_npu / mmengine；模型为 BEV 多任务感知（含 mmdet/qcraft 栈）。

### 6.1 定位实际训练循环

入口链常见形态（不要止步于 `tools/train.py`，mmengine 的循环在 Runner/Loop 对象里）：

```text
sh dist_train_xxx.sh
  └─ torchrun --nproc_per_node=N tools/train.py --config xxx.py ...
       └─ train.py: Runner.from_cfg(cfg) 或 RUNNERS.build(cfg)（cfg 有 runner_type 时为自研 Runner 子类）
            └─ 迭代循环 = cfg.train_cfg.type 指向的 Loop 类（@LOOPS.register_module 注册，如 FvpTrainLoop）
                 └─ run() → run_epoch()/npu_run_epoch() → run_iter()   ← 每迭代恰好一次，插入点
```

要点：
- 循环类可能同时有 CPU 路径和 NPU 路径两套 epoch 函数（如 `npu_run_epoch`），但最终都收敛到同一个 `run_iter`——**只插 `run_iter` 一处即可两边生效**。
- 仓库内自研包与 pip 安装的同名包可能并存：启动脚本把仓库根塞进 `PYTHONPATH` 时优先加载仓库版，用 `python3 -c "import 包名; print(包名.__file__)"`（带同样的 PYTHONPATH）确认真正被 import 的循环文件，防止插到无人加载的副本。

### 6.2 插桩（可开关，三处）

```python
# ① 循环文件顶部、既有 import 之后（文件若无 import os 则补）：
# [MSPROBE] 开关：关闭时以下插桩全部跳过
import os
_MSPROBE_DUMP = os.getenv("MSPROBE_DUMP", "0") == "1"
if _MSPROBE_DUMP:
    from msprobe.pytorch import PrecisionDebugger

# ② Loop.__init__ 末尾：实例化一次（同进程、训练迭代开始前），勿放循环内
self._msprobe_debugger = None
if _MSPROBE_DUMP:
    self._msprobe_debugger = PrecisionDebugger(
        config_path=os.getenv("MSPROBE_DUMP_CONFIG", "/abs/path/msprobe_config_dump.json"))

# ③ run_iter 中包住 train_step（mmengine 的 train_step 含 forward+backward，天然一步边界）：
if self._msprobe_debugger:
    self._msprobe_debugger.start(self.runner.model)
outputs = self.runner.model.train_step(data_batch, optim_wrapper=self.runner.optim_wrapper)
if self._msprobe_debugger:
    self._msprobe_debugger.stop()
    self._msprobe_debugger.step()
```

实例化放 `Loop.__init__`（而非入口 train.py 顶层）实测 L1 统计采集完整——API 封装发生在实例化时刻，训练迭代在其后。若后续要采 mix/L0，稳妥做法仍是提前到入口文件导包后。

### 6.3 mix/L0 在量化模拟 shim 上必崩 → 用 L1（实测结论）

症状：step0 首个 forward 抛 `TypeError: mul(): argument 'input' (position 1) must be Tensor, not tuple`，栈中交替出现 `msprobe/pytorch/dump/module_dump/module_processer.py … wrapped_forward` 与 `horizon_plugin_pytorch/nn/quantized/__init__.py … _call_impl`（`@call_with_hooks` 帧；`qr_npu_plugin/horizon_plugin_pytorch` 等移植版同理）。

机理：mix/L0 会给业务模块注册 forward/backward hook；而这类 shim 用装饰器**手动复制** `module._call_impl` 流程（pre-hook → `BackwardHook.setup_input_hook` → 调方法），hook 存在时 `setup_input_hook` 会把参数变形为 tuple 再传给**已被 msprobe 包装**的 `torch.mul/add/...`，API wrapper 拿到 tuple 即崩。纯 L1 不给业务模块挂 hook，路径不触发。

**判别（是否触发，动手前先查，避免白跑一次训练）**：不要只看启动命令有无 `--qat_*`——量化模块可能被**无条件写进 backbone `__init__`**（非 QAT 训练也实例化）。实测 BEV 感知模型 `qcraft/models/backbones/henet.py` 在 `__init__` 里直接 `self.quant=QuantStub(); self.mul=QuantizedMul(); self.add=QuantizedAdd()`，forward 里 `self.add.add(input, self.mul.mul(self.quant(...), x))`，命令无任何 qat flag 仍 step0 崩。排查命令：
```bash
grep -rn 'QuantizedMul\|QuantizedAdd\|QuantizedCat\|QuantStub\|call_with_hooks' qcraft/models/   # 或对应业务模型目录
# 再看命中行是否在 __init__ 直接实例化（无条件）vs 在 if horizon_qat_flag: 分支内（仅 QAT 触发）
```
命中在 `__init__` 无条件实例化 → 直接走 L1，别试 L0/mix。

处置二选一：
- **`statistics + level:"L1"`**（实测通过）：API 统计量完整（约 2.5–3.3 万条/step），代价是 `construct.json` 为空、无法构图比对。
- 保 mix：注释 site-packages `msprobe/pytorch/dump/api_dump/support_wrap_ops.yaml` 中 shim 用到的 API（`mul` 之后 `add`/`sub`/`cat`/`matmul` 可能连锁，逐个剔）——这些 API 将从采集中消失，且只改单侧会造成两侧比对集合不对称。

### 6.4 其他实测注意点

- `start(model)` 在 L1 下传参安全：源码 `debugger_config.check_model` 对非 L0/mix 且 `token_range=None` 直接 return，不校验 model。
- 单卡 `rank: []` 时 msprobe 落盘的进程目录名为 `rank`（**无数字后缀**），旧版 `check_dump.py` 用 `int(p[4:])` 解析会崩 `ValueError`；现脚本已用 `_proc_id`（正则取尾数字，无则视作 0）兼容，单卡无需 `--expect-ranks`。
- NPU 路径常见**异步预取下一批数据**（独立 stream/线程）：采集窗口内 API 级统计会混入数据搬运类记录，模块级统计不受影响；两侧同代码则影响对称，比对可用。
- 启动脚本常无执行位（NAS 上 640），用 `bash ./xxx.sh` 显式启动；`export MSPROBE_DUMP=1 TORCHDYNAMO_DISABLE=1` 后其余环境变量与用户原命令保持一致。
- 收尾杀进程顺序与 dump 覆盖风险见 verify-and-troubleshoot.md §5（先 agent 后 worker）。

### 6.5 双端采集：另一侧的 env 门控 Hook + 钉集 config（NPU vs GPU 比对必备）

当 NPU 侧的 dump 集成是 `if IS_NPU_AVAILABLE` 门控（典型如 `init_npu_precision_debugger` 只在 NPU 路径实例化、GPU/else 分支不采），GPU 侧不会自动采到数据。不要改 NPU 集成，在**入口 train.py**（runner 构建后、`# print model size` 之类位置）追加一段 env 门控 mmengine Hook，`not IS_NPU_AVAILABLE` 时生效、其余时候零侵入：

```python
# ===== [MSPROBE-GPU] env-gated precision dump for non-NPU side (MSPROBE_DUMP=1; off = zero intrusion) =====
if os.getenv("MSPROBE_DUMP", "0") == "1" and not IS_NPU_AVAILABLE:
    from msprobe.pytorch import PrecisionDebugger
    from mmengine.hooks import Hook as _Base
    class _MsprobeDumpHook(_Base):
        def __init__(self):
            super().__init__(); self.dbg=None; self._on=False
        def before_train(self, runner):
            self.dbg = PrecisionDebugger(config_path=os.environ["MSPROBE_DUMP_CONFIG"])
        def before_train_iter(self, runner, batch_idx, data_batch=None):
            if self.dbg is not None: self.dbg.start(runner.model); self._on=True
        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if self._on and self.dbg is not None:
                self.dbg.stop(); self.dbg.step(); self._on=False
    runner.register_hook(_MsprobeDumpHook(), priority="HIGHEST")
```

启动：`export MSPROBE_DUMP=1 MSPROBE_DUMP_CONFIG=./gpu_dump_config.json CUDA_VISIBLE_DEVICES=0` + 原命令；NPU 侧照旧用其 `NPU_PRECISION_DUMP_PATH/STEP` 通道。两侧 config 的 `task/level/step` **必须一致**（L1 见 §6.3）。

**钉同一数据集做比对（消除数据不对称混杂）**：优先用继承式 pin config，**不要用 `--cfg-options` 钉 `list[dict]`**——部分自研 omn/config 合并链路会把单引号/逗号拆碎成字符串列表（dataset 构造时 `TypeError: Expected dict in datalist, got str`）。pin config 写法：

```python
# configs_v2/.../configs_pin.py
_base_ = ["./configs.py"]
train_dataloader = dict(dataset=dict(
    datalist=[dict(dataset="<group_name>", repeat=1)],
    datalist_info_path="dataset/v2_data/<mini_list>.json"))
```
启动换 `--config .../configs_pin.py` 即可。采集前用 md5 核验双侧清单 json/代码一致，并用 §7.3 的家族计数 diff 确认结构对齐（conv2d/linear 等"计算族"计数双侧相等即对齐证据）。比对报告交付规范见 verify-and-troubleshoot.md §7。
