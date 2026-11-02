---
name: msprobe-dump
description: 从 0 开始使用 msProbe (MindStudio Probe) 采集训练或评测/推理任务的精度数据（dump）。NPU 环境**非必须**——采集链路是纯 Python 钩子，CPU/GPU 单机（含 Windows）同样可采，产物结构一致、可直接参与 msprobe compare（golden/target 任意侧）。Use when the user wants to enable msprobe data dump, write dump config.json, insert PrecisionDebugger into PyTorch/MindSpore/MSAdapter scripts, wire dump into vLLM/SGLang/LLaMA-Factory/verl evaluation & training jobs, collect golden-side data without NPU (CPU/GPU/Windows), or verify/locate msprobe dump output. Covers install → config → integration → run → result verification.
keywords:
    - msprobe
    - mindstudio probe
    - dump
    - 数据采集
    - 精度数据
    - PrecisionDebugger
    - config.json
    - 训练调试
    - 评测
    - 推理精度
    - dump.json
    - 910B
    - golden
    - CPU采集
    - GPU采集
    - Windows
---

# msProbe 精度数据采集（Dump）从 0 指南

msProbe（`pip` 包名 **mindstudio-probe**，import 名 `msprobe`，CLI 命令 `msprobe`）通过 **config.json + 脚本内插入 `PrecisionDebugger` 接口** 采集模型训练/评测（推理）过程中的 Module/API 级精度数据。

> 🧭 **平台预期管理**：dump 的**运行平台不限于昇腾 NPU**。`statistics/tensor + L0/L1/mix` 采集是纯 Python 实现，torch_npu 缺失时自动降级 CPU/GPU 路径（源码 `is_gpu` 回退，实测通过）；NPU/CANN 只是**被测对象**或 L2/nan_check 等专属功能的前提。无 NPU 环境（包括 Windows）采集走 **路径 E**。

> 📌 下文 `<skill_dir>` 均指本 SKILL.md 所在目录（执行命令前替换为实际绝对路径）。

> ⚠️ **事实纠偏**：msProbe dump **没有纯环境变量零代码开关**（不存在 `MSIT_DUMP_DATA_SWITCH` 之类）。框架场景 = "最小代码插入"；在线推理场景 = "启动参数传 config.json"（vLLM/SGLang 原生支持）。

## 0. 场景路由（先确定走哪条路径）

> ⚠️ **输入要求（所有路径共同，硬性门槛）**：动手 dump 前**必须要求用户明确提供训练/推理启动命令**（该任务实际运行的命令行，如 `sh train_xxx.sh`、`torchrun ... train.py --cfg ...`）。**只提供代码目录/仓库路径不算满足要求**——用户只给了路径没给启动命令时，**第一条回复就是向用户索要启动命令，在拿到之前对该仓库执行零操作**：不 ls/find 列目录、不枚举启动脚本、不按 mtime/文件名"缩小候选范围"——这些都算猜入口，是被禁止的，不存在"仅用于环境理解"的豁免。启动命令到手前：
> 1. **先索要，再动手**；索要前禁止任何指向"确定入口/脚本"的探查（插错脚本 = 白跑一次训练还污染代码库）。
> 2. 拿到启动命令后，沿"启动命令 → 其调用的脚本 → 实际 train/eval 循环文件"的链条定位插入点；此时读文件仅限沿该链条展开；链条断了（命令里找不到入口）时回到用户处确认，而不是自行猜测换脚本。
> 3. 用户只要概念讲解/配方时，明确说明未落地到其脚本。
>
> 💬 **索要时直接给出下面模板**（友好、专业，一次收齐所需信息，避免多轮往返；未拿到前保持零操作）：
>
> > 为了把采集代码精确插入实际执行的训练循环（插错入口会白跑一次训练，也可能影响代码库中的其他任务），想先和您确认三点信息：
> > 1. **启动命令**——这份代码实际是如何启动的？提供完整命令即可，例如 `sh train_xxx.sh` 或 `torchrun ... train.py --config ...`；
> > 2. **采集范围**——希望采集哪些迭代的精度数据？训练日志的迭代号从 1 开始，采集工具内部从 0 开始，我会帮您换算并做适当冗余覆盖，免去返工；
> > 3. **运行卡数**——单卡还是多卡？这决定采集配置里 rank 的写法（单卡须留空）。
> >
> > 收到后我会依次完成：检查环境 → 沿启动命令定位训练循环 → 插入可开关的采集代码（不打开开关时与您的正常训练行为完全一致）→ 执行采集 → 校验产物完整性。

| 用户场景 | 路径 | 用户需提供的脚本/入口 | 详细文档 |
|---|---|---|---|
| 自己写的 PyTorch 训练/评测脚本 | **路径 A**（本文主线） | 训练/评测入口脚本（含 train/eval 循环，如 `train.py`、`torchrun` 入口） | [references/pytorch-train-dump.md](references/pytorch-train-dump.md) |
| LLaMA-Factory / Megatron / torchtitan / DeepSpeed / verl / **MMEngine 系（mmdet/qcraft 等 Runner+自定义 Loop）** 等大模型框架 | **路径 B** | 框架的启动脚本或命令（`train_bash.py`、launch shell、verl yaml、`dist_train_xxx.sh` 等） | [references/framework-integration.md](references/framework-integration.md) |
| vLLM / SGLang 在线推理或评测（跑数据集打分） | **路径 C** | 服务启动命令（server args）或离线评测脚本；**无需改源码**，只需传 config.json 的入口 | [references/inference-eval-dump.md](references/inference-eval-dump.md) |
| MindSpore / MSAdapter | **路径 D** | MindSpore 训练/评估入口脚本（`Model.fit` / 自定义循环） | [references/mindspore-dump.md](references/mindspore-dump.md) |
| **本机没有 NPU**（CPU/GPU 单机、Windows）采 golden 数据/演示 | **路径 E** | 任意可运行的 PyTorch 训练/评测脚本（与 golden 侧同模型/同数据）；无则用最小示例 | [references/no-npu-golden-dump.md](references/no-npu-golden-dump.md) |

所有路径共用同一份 config.json 规范：[references/config-json.md](references/config-json.md)。

## Quick Reference（路径 A 最短链路，约 5 分钟）

```bash
# 0. 先向用户索要训练启动命令（硬性门槛，见 §0），拿到后再沿命令链条定位插桩点

# 1. 安装（CANN/驱动已就绪的容器内；无 NPU 的机器也可采 golden，见路径 E）
pip install mindstudio-probe
python3 -c 'import msprobe; print(msprobe.__file__)'   # 验证；若 import 成功但没有 msprobe.pytorch = 假包遮蔽
python3 -c 'import torch, torch_npu, msprobe'          # NPU 场景再验 torch_npu

# 2. 取配置模板（首次采集推荐 statistics+mix，只采 step0/1）
cp <skill_dir>/assets/config_mix_quick.json ./config.json   # 按需改 dump_path

# 3. 训练脚本插桩（位置见下方 §3），必须包在开关里：
#    MSPROBE_DUMP=1 时 → import + seed_all() + PrecisionDebugger(config_path="./config.json")
#                        循环内 if debugger: start(model) ... stop(); step()
#    开关关闭 → 插桩段整体跳过，零侵入（不 seed、不封装 API、无性能损耗）

# 4. 开开关运行；看到以下两行即采集成功，可 Ctrl+C 终止后续训练
#    MSPROBE_DUMP=1 python3 train.py
#    dump.json is at <dump_path>/step1.
#    msprobe ends successfully.
#    ⚠️ 采集成功后必须询问用户收尾方式：关闭开关保留代码，还是删除插桩（见 §4 收尾规则）

# 5. 校验产物（step 目录、dump.json 非空、错误日志）
python3 <skill_dir>/scripts/check_dump.py <dump_path>
```

## 1. 环境准备

> **被测任务跑在 NPU 上**才需要下面的 NPU/CANN 检查；**纯采集（CPU/GPU/Windows，采 golden 或演示）跳过 npu-smi/CANN 两行**，装包即可用 → [references/no-npu-golden-dump.md](references/no-npu-golden-dump.md)。

```bash
npu-smi info                                # 仅 NPU 场景：卡状态 OK
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg   # 仅 NPU 场景：CANN 版本
pip install mindstudio-probe                # PyPI 安装
pip show mindstudio-probe                   # 确认安装路径（config.json 默认模板位于 <site-packages>/msprobe/config.json）
msprobe --help                              # CLI 可用
python3 -c 'import msprobe; print(msprobe.__file__)'  # 排除假包遮蔽（见下）
```

- **推荐在标准 CANN 容器内运行**（快速入门官方姿势），裸机不保证。
- **没有 NPU 也能采**：采集链路是纯 Python 钩子，`torch_npu` 缺失时自动降级为 CPU/GPU 路径（`is_gpu=True`），产物结构一致，可直接当 `msprobe compare` 的 golden 侧；Windows 需两处兼容垫片 → [references/no-npu-golden-dump.md](references/no-npu-golden-dump.md)。
- 装不上 PyPI（代理/网络）时用国内镜像或本地源码直装（源码构建默认纯 Python，`MSPROBE_CPP_BUILD≠1` 不触发编译）：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-build-isolation <msprobe源码路径>`。
- **装前先查同名遮蔽**：`import msprobe` 成功但 `from msprobe.pytorch import PrecisionDebugger` 报 `No module named 'msprobe.pytorch'` = site-packages 里有无关的假 `msprobe` 包，重命名挪开再装。
- pip/whl 包**不含** `nan_check`、`aclgraph_dump`、`xor_checksum` 等编译组件，需要时源码编译：`python3 build.py -e include-mod=<mod>`，见 [references/install-and-env.md](references/install-and-env.md)。
- 硬性约束：所有路径（config_path/dump_path）**只允许字母、数字、`_`、`/`、`.`、`-`、`:`**（冒号实测在源码白名单里，Windows 盘符可用；但**一律写正斜杠**，`E:/proj/...`，反斜杠必挂）；不要用 root 跑训练；`torch>=2.7` 的 dynamo 场景不支持，设 `export TORCHDYNAMO_DISABLE=1`。

## 2. 选择采集配置（task 决定采什么）

| 调试目的 | 关键配置 | 模板文件 |
|---|---|---|
| 初步精度分析 / NPU-GPU 比对 / 可视化 | `task=statistics` + `level=mix` + `step=[0,1]` | [assets/config_mix_quick.json](assets/config_mix_quick.json) |
| 只看 API 级（开销更小） | `task=statistics` + `level=L1` | [assets/config_statistics_L1.json](assets/config_statistics_L1.json) |
| 复刻真实数据（回放/逐元素分析） | `task=tensor` + `level=L0`（先控范围！） | [assets/config_tensor_L0.json](assets/config_tensor_L0.json) |
| 确定性问题（多次执行结果不一致） | `task=statistics` + `summary_mode=md5` | [assets/config_md5_determinism.json](assets/config_md5_determinism.json) |
| NaN/Inf 定位（需源码编译包） | `task=nan_check` + `level=L1` | [assets/config_nan_check.json](assets/config_nan_check.json) |
| vLLM/SGLang 评测只采指定请求 | `statistics` + `mix` + `request_id` | [assets/config_vllm_request.json](assets/config_vllm_request.json) |

**关键规则**（详解见 [references/config-json.md](references/config-json.md)）：
- **单卡训练 `rank` 必须为 `[]`**；配置超出实际运行卡的 rank → 该卡数据为空。
- `step` 指定采集哪些迭代（如 `[0,1]`、`["4-6"]`）；不配置=全采（tensor 模式会撑爆磁盘）。**step 从 0 计数**（首个迭代=step0）："前 N 步" = `step: ["0-{N-1}"]`，如前 10 步 = `["0-9"]`；配 `["1-10"]` 会漏掉第一个迭代。
- 用户口中的"第 N~M 步"存在两种口径（训练日志迭代号从 1 起 vs 采集 step 从 0 起）。模型初始化昂贵时，与其来回确认，**直接扩大边界多采 1 步同时覆盖两种解读**（如要"第 11~20 个迭代" → 采 `["10-20"]`），交付时把对应关系写清楚让用户按需取目录。
- 要做精度比对或分级可视化，`level` 两侧须一致（均 `mix` 或均 `L0`）；纯 `L1` 时 `construct.json` 为空，无法构图比对。
- `statistics` 模式只存统计量（Max/Min/Mean/Norm），不存 tensor；比对够用且省磁盘。

**磁盘/耗时预估（Llama2 类模型基线，详见 [references/verify-and-troubleshoot.md](references/verify-and-troubleshoot.md)）**：statistics 模式时间膨胀约 1.6~5.6 倍；tensor 模式单 step 单卡 L0 约 8~13GB、**L1 可达 300GB+/卡**——大模型先用 statistics+mix 定位，再对可疑范围开 tensor。

## 3. 代码接入（PyTorch 训练/评测循环，插桩必须可开关）

在训练脚本中插入（完整带评测循环、分布式友好的模板：[assets/train_dump_template.py](assets/train_dump_template.py)）：

```diff
+# import os
+# _DUMP = os.getenv("MSPROBE_DUMP", "0") == "1"   # dump 开关：关闭时以下插桩全部跳过
+# if _DUMP:
+#     from msprobe.pytorch import PrecisionDebugger, seed_all   # 放在所有导包之后、尽量靠前
+#     seed_all()                                                 # 固定随机性（比对场景必须）
+#     debugger = PrecisionDebugger(config_path="./config.json") # 实例化一次，勿放循环内
+# else:
+#     debugger = None

  for data, label in train_loader:
+     if debugger: debugger.start(model)   # L0/mix 必须传 model；L1 可 start()
      output = model(data)
      loss = criterion(output, label)
      optimizer.zero_grad(); loss.backward(); optimizer.step()
+     if debugger:
+         debugger.stop()                  # 必须调用，否则 json 落盘不全
+         debugger.step()                  # 结束本 step 采集并落盘（放在反向之后）
```

开关约定：
- **采集用 `MSPROBE_DUMP=1 python3 train.py`；日常训练不设该变量即完全恢复原行为**——插桩可长期留在代码库，不污染正常任务（seed_all/import 封装/性能损耗全免除）。
- msprobe 原生 `dump_enable:false`（config.json 动态启停，仅 PyTorch）**不能替代代码级开关**：它只暂停采集动作，import、`seed_all()`、API 封装仍然生效并影响原脚本的随机性与性能。`dump_enable` 仅用于采集进程运行中免重启地临时启停。
- 框架场景（路径 B/C/D）同理：插入点用同一开关条件包裹，见各 reference。

放置规则（违反是最常见的"没数据"原因）：
1. `PrecisionDebugger` 实例化放在**入口文件导包后的位置**（确保 API 已被封装），且与采集目标**同进程**。
2. `start()` 包住 forward+backward；`stop()` 放在 `loss.backward()` 之后；`step()` 严格在 `stop()` 之后、迭代末尾。
3. `model` 参数传**要展开的模块**；注意传入层本身不 dump，只 dump 其子层。
4. 评测（eval）阶段想采就在 eval 循环里同样包 start/stop/step；推理场景可用 `start(model=..., token_range=[1,3])` 控制 decode 轮次。

## 4. 运行与成功判据

```bash
MSPROBE_DUMP=1 python3 train.py   # 或 torchrun/bash 正常启动，多卡无需特殊参数
```

- 日志出现 `dump.json is at <dump_path>/step{N}`（N 为配置的最后一个 step）与 `msprobe ends successfully.` → 采集完成，后续 step 不再采集，可提前终止训练。
- 出现 `Exception("msprobe: exit after iteration {}")` 属正常结束信号，不是报错。
- **终止顺序**：torchrun 启动的任务要**先杀 torchrun（elastic agent）再杀训练 worker**（或直接杀 agent 让它带走 worker）。只杀 worker 时 agent 默认会重启进程、从头再跑，新进程会**覆盖同一 dump_path**（覆盖是设计行为）。若 worker 已被误杀，立即检查 dump 目录 mtime 是否被刷新。
- 产物结构：`dump_path/step{N}/{rank{R}|proc{pid}}/{dump.json, stack.json, construct.json, dump_tensor_data/*.pt}`。

```bash
python3 <skill_dir>/scripts/check_dump.py ./dump_path   # 自动校验：完整性/空数据/错误日志
```

**收尾规则（采集成功 + 校验通过后必做）**：询问用户对脚本中 dump 插桩的处置方式，给出两个选项：
- **关闭 dump、保留代码**：不再设 `MSPROBE_DUMP=1` 即恢复原行为，插桩留在代码库便于复采。适合调试周期未结束的场景。
- **删除 dump 代码**：精确移除当时插入的全部 `[MSPROBE]`/开关段，恢复脚本原状。适合一次性采集或代码合入主干。

用户未答复前不改动其脚本；执行删除时只删自己插入的内容（插入时建议用 `[MSPROBE]` 注释标记留痕，删除后跑 `check_dump` 之外的正常冒烟确认脚本未损）。

## 5. dump 之后的下游动作（衔接）

```bash
# NPU vs GPU（或两次运行）精度比对 → compare_result_*.xlsx + advisor_*.txt
# ⚠️ compare 入参形态随版本而异（8.3.3 实测）：
msprobe -f pytorch compare -i compare.json -o ./compare_out   # CLI：入参为比对配置文件（非 -tp/-gp）
# 免配置文件的函数式（step 级目录直给，自动识别 rank/proc 与 stack.json）：
python3 -c "from msprobe.pytorch import compare_distributed; \
  compare_distributed('<target>/step0', '<golden>/step0', './compare_out')"

# 分级可视化构图比对 → *.vis.db，再用 tensorboard 打开
msprobe graph_visualize -tp <target_dump> -gp <golden_dump> -o ./vis_out
tensorboard --logdir ./vis_out --bind_all

# ATB/离线 .bin 数据转 .pt/.npy
msprobe parse -d <dump_path> -t pt -o ./output
```

结果解读（先看 `Result`/`Err_Message` 列 → 统计量误差 → `stack.json` 回溯代码）见 [references/verify-and-troubleshoot.md](references/verify-and-troubleshoot.md)。

**📋 NPU vs GPU 比对分析报告交付规范（跨端比对任务必做）**：最终报告**必须包含且只需以下两大板块齐备**，缺一不交付：
1. **dump 数据目录（NPU 与 GPU 双侧都要）**：两个 dump_root 绝对路径、step 目录清单、每 step 进程目录名（`rank` 还是 `proc{pid}`，双侧可不同、要写明）、dump.json 大小与 API 条目数、check_dump 校验结论、可比性证据（数据/代码/采样顺序如何钉住）。
2. **比对结果与结论**：比对命令与输出目录（各 step 的 xlsx+advisor 路径）、总体统计（行数/匹配/Warning/未匹配与 NRE 分位数）、极端差异**按"配对假象 vs 真实发散"分类**（先做 API 家族计数对齐甄别，见 verify-and-troubleshoot.md §7）、advisor Suspect Nodes 的判读、与既有根因的对照、局限与下一步建议。
模板与甄别流程全文：[references/verify-and-troubleshoot.md](references/verify-and-troubleshoot.md) §7。

## 6. 新手避坑清单（Top 19）

| # | 坑 | 对策 |
|---|---|---|
| 1 | dump_path/config 路径含特殊字符（如 `+`、空格、中文） | 只用 `[A-Za-z0-9_/.-]` |
| 2 | 单卡配了 `rank: [0]` | 单卡必须 `rank: []` |
| 3 | 加了工具后 API 没采到数据 | API 在 start/stop 区间外被调用，或 `from torch import relu` 提前绑定 → 改 `torch.relu(x)` |
| 4 | 加工具后 loss/gnorm 变化、NaN 消失 | 工具 item() 同步所致 → 先 `ASCEND_LAUNCH_BLOCKING=1` 确认，再改 `"async_dump": true` |
| 5 | vLLM 报 `cpu and npu:0` 设备不一致 | `PrecisionDebugger` 必须实例化在 `LLM(...)` 之后 |
| 6 | tensor 模式撑爆磁盘 | 先 statistics；tensor 用 `list`/`scope`/`step` 限定范围 |
| 7 | 程序异常中断后 json 数据丢失 | json 在正常 `stop()` 后才完整；pt/npy 逐算子实时落盘 |
| 8 | 同一 dump_path 重复跑 | 数据会被覆盖，属设计行为 → 换目录 |
| 9 | PyTorch2.7+ dynamo 报错 | `export TORCHDYNAMO_DISABLE=1`，推理加 `--enforce-eager` |
| 10 | Megatron/MindSpeed 报 `activation_func must be F.gelu` 类校验错 | 实例化提前到导包后；或注释 `support_wrap_ops.yaml` 中对应 API |
| 11 | `step: [1,10]` 采不到"前 10 步"、少第一个迭代 | step **从 0 计数**，前 N 步写 `["0-{N-1}"]`（实测源码 `current_iter = loop + init_step`，首迭代=step0） |
| 12 | 加了 `seed_all()` 后 loss/权重与原训练对不上，golden 两侧数据不一致 | `seed_all()` 内部重设随机种子 → 原脚本自己的 `torch.manual_seed(x)` 放在 `seed_all()` **之后**，或直接 `seed_all(seed=x)` |
| 13 | Windows 上 `ModuleNotFoundError: No module named 'fcntl'` | `file_utils.py` 顶层 import fcntl（仅 json 建议锁）→ 用 [assets/msprobe_win_compat.py](assets/msprobe_win_compat.py) 置 no-op 桩 |
| 14 | Windows 上所有路径都报 `contains special characters` | 工具内部 `os.path.realpath` 产出 `E:\...`，反斜杠不在白名单 → 同上垫片放开 `\\`；配置里一律写正斜杠 |
| 15 | 用户只给了代码路径，就去探查目录/枚举脚本/排序挑"最像的"当训练入口 | **只给路径不算提供启动命令**：第一条回复即索要启动命令，索要前对该仓库零操作（ls/find/排序都算猜入口）；拿到后只沿"命令→脚本→循环"链条读文件 |
| 16 | mix/L0 下首步 forward 即崩 `TypeError: mul(): argument 'input' (position 1) must be Tensor, not tuple`（量化模拟 shim，典型如 horizon_plugin_pytorch 的 `call_with_hooks` 手动复制 `module._call_impl`） | msprobe 给模块注册的 hook 与这类 shim 冲突 → **降级 `statistics+L1`**（API 数据完整，代价是无构图比对）；或注释 site-packages 中 `support_wrap_ops.yaml` 的冲突 API（`mul`/`add` 等，可能连锁多个）保 mix，但这些 API 不再被采集 → 详见 framework-integration.md §6。**勿只看命令有无 `--qat_*`**：量化模块常被无条件写进 backbone `__init__`（非 QAT 也崩），动手前 `grep -rn 'QuantizedMul\|QuantStub\|call_with_hooks' models/` 判别 |
| 17 | ssh 远程收尾：`pkill -f "train.py --config"` 把当前远程 shell 一并误杀（模式匹配到了自己所在命令行），训练没停成；或只杀 worker 触发 torchrun elastic 重启覆盖 dump | 匹配串用 `[t]rain\.py` 括号法断开自匹配；先杀 agent 再杀 worker，杀完 `ls -l` 核对 dump 目录 mtime 未被刷新 |
| 18 | 跨端 compare 直接崩：`dump_dir contains 'proc12345'. Expected 'rank'` 或 `The file path ... is not writable`（GPU/非分布式侧落盘目录是 `proc{pid}`，且在共享盘上属主是另一台机器的 root） | compare 要求两侧进程目录名为 `rank` 且 **bench 目录可写**：把 golden 侧 cp 成自己属主的 step 级副本并把 `proc{pid}` 重命名为 `rank` 再比（原始数据不动）→ verify-and-troubleshoot.md §7.2 |
| 19 | NPU vs GPU 比对出现 NRE 1e7~1e14% 的吓人行、且 advisor 每步都报同一个 Suspect Node（如 `Tensor.__eq__.0.forward.input.1`，shape `[]`） | 多为**调用次数错位的配对假象**：Python 标量/操作符类 API（`__lt__/__eq__/__truediv__/sum` 等）两侧调用次数天然不同，按 `api.{index}` 严格配对会把不同代码行配成一对 → 先做家族计数 diff 甄别（§7.3 一条命令），计数一致的家族（conv2d/matmul/linear/grid_sample 等）才可信；计数不同的家族需 `data_mapping.yaml` 人工配对，8.3.3 的 `fuzzy_match` 自身有 bug 不可用（§7.4） |

> Windows/CPU 无 NPU 环境的完整接入配方（可行性原理、镜像与源码直装、假包排查、无害日志清单、最小示例）：[references/no-npu-golden-dump.md](references/no-npu-golden-dump.md)。

## References

- [references/install-and-env.md](references/install-and-env.md) — 三种安装方式、源码编译模块、CLI 子命令全表、版本约束
- [references/config-json.md](references/config-json.md) — config.json 全参数（task/level/scope/list/slice/request_id/dump_enable…）
- [references/pytorch-train-dump.md](references/pytorch-train-dump.md) — PyTorch 接入进阶：多卡、module_dump、自定义 API 注册、API 过滤、随机性
- [references/framework-integration.md](references/framework-integration.md) — LLaMA-Factory/Megatron/torchtitan/DeepSpeed/verl/MMEngine 插入点与已验证配方
- [references/inference-eval-dump.md](references/inference-eval-dump.md) — vLLM/SGLang 评测采集、request_id/token_range、PD 分离、精度定位流程
- [references/mindspore-dump.md](references/mindspore-dump.md) — MindSpore 静态图/动态图、MSAdapter、MsprobeStep 回调
- [references/no-npu-golden-dump.md](references/no-npu-golden-dump.md) — **路径 E**：无 NPU（CPU/GPU/Windows）采 golden 数据、兼容垫片、step 从 0 等实测纠偏
- [references/verify-and-troubleshoot.md](references/verify-and-troubleshoot.md) — 产物结构逐文件解读、性能/磁盘基线、完整 FAQ、NPU vs GPU 比对分析报告交付规范与配对假象甄别（§7）

官方文档根：`references/msprobe-readme.md`（docs/zh 下有对应全文，联网时见 https://msprobe.readthedocs.io/zh-cn/latest/）。
