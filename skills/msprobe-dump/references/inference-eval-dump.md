# 推理 / 评测任务采集 dump（vLLM、SGLang、离线推理）

> 来源：`docs/zh/user_guide/dump/vllm_dump_instruct.md`、`docs/zh/user_guide/dump/sglang_eager_dump_instruct_new.md`、`docs/zh/best_practices/infer_debug_guide.md`。
> config.json 规范与训练完全一致（见 config-json.md）；推理的一个 step = 一次模型 forward。

## 1. vLLM

### 1.1 vllm-ascend（NPU）— 原生集成，无需改代码 ✅ 首选

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 --enforce-eager \
  --host 0.0.0.0 --port 8000 \
  --additional-config '{"dump_config_path": "/data/msprobe_config.json"}'
```

之后发任意请求即自动 dump。Eager 与图模式（Aclgraph）均支持；图模式**不支持 fp8/fp4**，用 fp16/bf16/fp32。

### 1.2 指定采集某个请求（request_id）

两处两行小改（`vllm_ascend/worker/model_runner_v1.py` 的 `NPUModelRunner`）：

1. `execute_model` 内所有 `self._start_dump_data()` 调用 → 传参 `self._start_dump_data(scheduled_tokens=scheduler_output.num_scheduled_tokens)`
2. `def _start_dump_data(self)` → `def _start_dump_data(self, **kwargs)`，内部 `self.debugger.start(self.model)` → `self.debugger.start(self.model, **kwargs)`

config.json 的 `statistics` 块加 `"request_id": "chatcmpl-req-0"`。⚠️ **vLLM 给请求 ID 自动加 `chatcmpl-` 前缀**：curl 传 `X-Request-ID: req-0` → config 里要写 `chatcmpl-req-0`。

启动加：

```bash
export TORCHDYNAMO_DISABLE=1
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1   # 否则 request_id 每次随机
vllm serve ... --additional-config '{"dump_config_path": "./config.json"}'
curl http://127.0.0.1:8000/v1/chat/completions -H "X-Request-ID: req-0" -d '...'
```

### 1.3 社区版 vLLM（GPU 侧采标杆）— 侵入式小改

`vllm/v1/worker/gpu_model_runner.py` 的 `GPUModelRunner`：

```python
# __init__ 尽量靠前：
from msprobe.pytorch import PrecisionDebugger, seed_all
seed_all(mode=True)
self.debugger = PrecisionDebugger(config_path="./config.json")

# execute_model 开头：
self.debugger.start(model=self.model)   # L0/mix 传 model；纯 L1 用 start()
# execute_model 全体包 try...finally，finally 里：
self.debugger.stop(); self.debugger.step()
```

启动：`export TORCHDYNAMO_DISABLE=1` + `--enforce-eager`（GPU 仅支持 Eager）。
⚠️ 经典坑：`PrecisionDebugger` 实例化**必须在 `LLM(...)` 构造之后**（离线脚本场景），否则报 `Expected all tensors to be on the same device (cpu and npu:0)`。

### 1.4 离线 API（llm.generate）与 token 范围

```python
llm = LLM(model='...')
debugger = PrecisionDebugger(config_path="./config.json")   # 在 LLM() 之后！
model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.get_model()
debugger.start(model=model, token_range=[1, 3])             # 只采第 1~3 次 decode
output = llm.generate(prompts, sampling_params=sampling_params)
debugger.stop(); debugger.step()
```

### 1.5 Aclgraph（NPU 图模式）补单点数据

整网 dump 后，在 forward 内单点保存：`from msprobe.pytorch import acl_save; acl_save(y, "./dump/linear_out.pt")`（自动加 `_0/_1` 后缀；多卡 `f'./dump/rank{torch.distributed.get_rank()}/tensor.pt'`）。详见 `docs/zh/user_guide/dump/aclgraph_dump_instruct.md`。

## 2. SGLang

### 2.1 SGLang ≥ 0.5.11：启动参数直传（无源码改动）✅

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 1027 \
  --msprobe-dump-config /home/msprobe-config.json
```

发任意请求自动 dump。仅支持 PyTorch 模型；torch≥2.7 dynamo 报错时 `export TORCHDYNAMO_DISABLE=1`。<0.5.11 需侵入式改 ModelRunner（`docs/zh/user_guide/dump/sglang_eager_dump_instruct.md` 旧文档）。

### 2.2 PD 分离（prefill/decode 拆分）要点

- 两份 config（`config_prefill.json`/`config_decode.json`），**dump_path 必须不同**（防写冲突）。
- 必设 `export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`——否则 Router 的 `/health` 探活会触发模型前向，把 dump 污染成健康检查数据。
- NPU 侧公共 env：`SGLANG_SET_CPU_AFFINITY=1`；`ASCEND_MF_STORE_URL="tcp://<第一个Prefill IP>:<PORT>"`（各 server 相同）；RDMA KV 传输时 `ASCEND_MF_TRANSFER_PROTOCOL="device_rdma"`。
- 两端 `--disaggregation-mode prefill|decode`、不同 `--base-gpu-id`/`--port`，prefill 端带 `--disaggregation-bootstrap-port 8995`；Router：`python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:8000 8995 --decode http://127.0.0.1:8001 --port 6688`。
- DP 场景 rank 重复 → `start(rank_id=self.gpu_id)`（见 pytorch-train-dump.md §1）。

## 3. 评测/推理精度问题端到端流程（infer_debug_guide 决策树）

问题分两类：**模型精度**（权重/配置/代码/算子实现/环境版本）vs **数值精度**（精度损失、贴容忍边界）。现象：乱码、重复、语义断裂、多次请求结果抖动、数据集评测不达标。

```
① 对齐检查单：启动脚本/env diff（Beyond Compare 或 msprobe config_check）
   → 三方库版本（git 分支 + pip list：PyTorch/torch_npu/vLLM/Transformers）
   → 输入数据一致（对比 output.prompt 等）→ 模型 config 打印比对（vLLM: print(llm.llm_engine.model_config)）
   → 修 pad_token_id/eos_token_id/最大长度等
② 复现加固：seed_all(mode=True, rm_dropout=True)；export HCCL_DETERMINISTIC=TRUE；vLLM 再加 temperature=0
③ 造 badcase：选"标杆对、问题端错"的同一条 prompt，收敛到单样本
④ 找首个差异 token：双端打印输出 token_id 序列，定位 first-diff 位置
⑤ 采集：level=mix + task=statistics 起步（模块+API 双层统计，便宜）
⑥ 比对：msprobe compare -tp <问题端step目录> -gp <标杆step目录> -o out
   → 差异最大处 = 可疑算子（如 matmul）
⑦ 单算子回放确认：用 dump 的真实输入复现该算子；同输入多次运行仍不一致 ⇒ 算子实现/踩踏问题（检查内存踩踏），稳定错 ⇒ 算子实现差异
```

- 无 GPU 标杆时：以历史正确 NPU 数据/小模型（transformers eager）为标杆。
- MindIE/ATB 场景：源码编译带 `atb_probe` 的包，`source $MSPROBE_HOME_PATH/msprobe/scripts/atb/load_atb_probe.sh --output=... --config=...` 注入后跑推理；ATB config 用 `task/exec_range/ids/op_name/save_child/device/filter_level`；**先 Layer 后 OP**（Layer 轮 `"ids": "", "save_child": false`，OP 轮 `"ids": "5", "save_child": true`）；比对 `msprobe compare -m atb -gp <golden轮目录> -tp <target轮目录>`；`.bin` 转 `.pt` 用 `msprobe parse`。
- 训推一致性比对（评测分数异常常见根因）：`msprobe compare -tp /train_dump/step0 -gp /infer_dump/step0 --consistent_check --backend fsdp -o out`（自动做 Qwen 训推命名映射 + QKV 合并；单卡可用 `-tp a/dump.json -gp b/dump.json`）。
