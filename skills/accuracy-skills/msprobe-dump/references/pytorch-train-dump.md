# PyTorch 场景训练/评测脚本接入 dump

> 来源：`docs/zh/user_guide/dump/pytorch_data_dump_instruct.md`（全文核对）、`docs/zh/quick_start/pytorch_quick_start.md`、`docs/zh/best_practices/train_debug_guide.md`。
> 无 NPU 环境（CPU/GPU/Windows）同样适用本文接口——采集链路不依赖 torch_npu，详见 [no-npu-golden-dump.md](no-npu-golden-dump.md)。

## 1. 接口全表

```python
from msprobe.pytorch import PrecisionDebugger, seed_all

debugger = PrecisionDebugger(config_path=None, task=None, dump_path=None, level=None, step=None)
debugger.start(model=None, token_range=None, rank_id=None, scheduled_tokens=None)
debugger.stop()
debugger.step()
```

| 接口 | 要点 |
|---|---|
| `PrecisionDebugger` | **必须与采集目标同进程**；实例化放入口文件导包后（保证 API 已被封装），全程一次，勿放循环内 |
| `start(model=...)` | level=L0/mix 或指定 token_range 时 **model 必传**；支持 nn.Module / List / Tuple（List/Tuple 时数据命名带索引 `Module.0.*`）。注意：**传入层本身不 dump，只 dump 子层**（传 model.A 则 dump A.x、A.x.xx） |
| `start(rank_id=)` | 仅当 `torch.distributed.get_rank()` 无法给出进程内唯一 rank 时用（如 sglang DP 各 worker 独立集群）：`debugger.start(rank_id=self.gpu_id)`，否则 rank 目录同名覆盖丢数据 |
| `start(scheduled_tokens=)` | dict{请求id: token数}，配合 config `request_id` 实现按请求切片采集（推理） |
| `start(token_range=[1,3])` | 推理逐 token 循环只采第 1~3 次 decode（含边界） |
| `stop()` | **必调用**；stop 与下次 start 之间数据记入同一 step |
| `step()` | 落盘 + 进入下一 step；严格在 stop 之后、尽量在 `loss.backward()`/optimizer.step() 之后，否则反向数据丢失 |
| `set_init_step(n)` | step 计数从 n 开始（断点续训对齐）；写在循环外。注意 step **从 0 计数**：首迭代落盘 `step0`，"前 N 步"配 `["0-{N-1}"]` |
| `module_dump(module, name)` / `module_dump_end()` | 把一段计算按**整体模块**粒度 dump（内部 child/API 不再单独 dump），用于把第三方黑盒当标杆比对 |
| `save(variable, name, save_backward=True)` | 单点保存任意变量（level=debug，见 debugger_save_instruct.md） |
| `register_custom_api(module, api, api_prefix)` / `restore_custom_api` | 注册/取消用户自定义 API 的 L1 dump |
| `random_save(output_path="./output")` | 扫描脚本内全部随机性 API 调用点，输出 `random_rank{id}_{ts}.csv`（api_name+stack），用于可复现性治理 |
| `seed_all(seed=1234, mode=False, rm_dropout=False, is_enhanced=False)` | 见 §4 |

## 2. 标准插入模式

### 2.1 训练循环

```diff
+from msprobe.pytorch import PrecisionDebugger, seed_all
+seed_all()
+debugger = PrecisionDebugger(config_path="./config.json")

 for data, label in data_loader:
+    debugger.start(model)
     output = model(data)
     loss = criterion(output, label)
     optimizer.zero_grad()
     loss.backward()
     optimizer.step()
+    debugger.stop()
+    debugger.step()
```

### 2.2 只采评测（eval/validation）数据

评测循环与训练循环同样包三层接口即可；评测无反向时 `stop()` 直接放模型调用后：

```python
model.eval()
with torch.no_grad():
    for images, target in val_loader:
        debugger.start(model)              # L0/mix 传 model
        out = model(images.to(device))
        debugger.stop(); debugger.step()   # eval 中每批一个 step
```

提示：想比对"训练框架内 eval"与"独立推理引擎"的评测一致性，两侧用相同 config（level 一致）、相同输入数据（关闭 shuffle、固定 seed），再 `msprobe compare --consistent_check`（见 inference-eval-dump.md）。

### 2.3 分段采集（反向在循环外/异步 backward）

`start → stop`（只盖前向）、backward 前再次 `start`、backward 后 `stop` 再 `step()`——只要 `step()` 在反向之后调用即可采到反向。

### 2.4 跨文件采集

`train.py`（入口）实例化 PrecisionDebugger；模型定义文件 `module.py` 内直接 `PrecisionDebugger.start()/stop()`（类级静态调用）。

### 2.5 分布式 / 多卡

- 正常 torchrun/多进程启动即可，rank 目录自动按 `get_rank()` 命名；config `rank: []` 采全部卡。
- CPU-only 的数据预处理进程落在 `proc{pid}` 目录（无精度意义，compare/可视化会跳过）。
- 单进程单卡 → 数据在 `proc{pid}`，比对/可视化/溢出检测支持解析。

## 3. 采集范围控制（省磁盘/省时间三件套）

1. `risk_level`：`FOCUS`(默认)/`CORE`/`ALL`——大模型摸底用 `CORE`。
2. `list` / `scope`：子串关键字命中一类 API；mix 级可写模块名展开整个模块；scope 锁两 API 之间区间。
3. `step` + `rank`：只采差异 step 与首卡（如 `rank: [0]`，多卡时）。

不采/少采某 API 输入输出：编辑安装目录 `msprobe/pytorch/dump/api_dump/builtin_ignore_ops.yaml`（保留调用记录、置 Null），例如通信接收缓冲：

```yaml
Distributed:
  recv:
    input: [0]
NPU:
  npu_fusion_attention:
    output: [4, 5]
```

要**完全不采**某 API：注释 `support_wrap_ops.yaml` 对应条目（改后重启进程生效）。批量注册自定义 API：同目录 `custom_wrap_ops.yaml`，格式 `<模块路径>: [api1, api2]`（勿改名）。

## 4. 随机性与可复现（比对前置，务必做）

```python
seed_all(seed=1234, mode=True, rm_dropout=True)   # 比对/GPU-NPU 对齐场景
```

| 参数 | 效果 |
|---|---|
| `mode=True` | `torch.use_deterministic_algorithms(True)` + `HCCL_DETERMINISTIC` 等，算力+通信确定性（**性能下降**，找确定性问题才开） |
| `rm_dropout=True` | 所有 Dropout p 置 0；须在实例化 Dropout **之前**调用 |
| `is_enhanced=True` | 再固定 PyTorch/NumPy/Python RNG 状态：同进程内重复随机 API 每次同值 |

工具**不**能自动保证两侧输入一致：数据集 `shuffle=False`、同 checkpoint 或同 seed 初始化、同批数据。找随机源用 `random_save()`。

> ⚠️ **seed_all() 自身会重设随机种子**（默认 seed=1234）。若脚本里已有 `torch.manual_seed(x)`，插桩顺序必须是
> `seed_all()` → `torch.manual_seed(x)`（或写 `seed_all(seed=x)`），否则加了工具之后数据/初始化与原训练不一致，golden/target 两侧失去可比性。

## 5. dump 命名规则（读结果/配 load/list 都要懂）

- API 级：`{前缀}.{api_name}.{调用次数}.{forward|backward}`，前缀对照：Tensor=torch.Tensor、Torch=torch、Functional=torch.nn.functional、NPU=torch_npu 亲和算子、VF=torch._VF、Aten=torch.ops.aten、Distributed=torch.distributed、MindSpeed=mindspeed.ops、Triton=triton。
- Module 级：`Module.{module_name}.{ClassName}.forward.{N}` / `.backward.{N}` / `.parameters_grad.{N}`（grad 的 N 是 grad_fn 触发次数）。
- `.pt` 文件：`{条目名}.input.{i}.pt`、`...output.{i}.pt`、`...parameters.weight.pt`；嵌套 list 参数出现 `input.1.0.pt` 形式属正常。
- dump.json 每条含 `input_args`/`input_kwargs`/`output`（L0 加 `parameters`；反向条目为 `input`/`output`），每个 tensor：`type/dtype/shape/Max/Min/Mean/Norm/requires_grad/data_name`（+md5 字段 when summary_mode 启用）。NZ 格式 tensor 统计量为 null；仅 fp32/fp16/bf16 计算 Mean/Norm。

## 6. 已知采集缺口（预期管理）

- 原地操作（inplace）模块/API 及其**上一个**节点的反向数据可能缺失（autograd 限制）。
- 白名单外的 API 不采（support_wrap_ops.yaml）。
- 精度比对层面：parameters 与参数梯度不参与 L1 API 比对。
- matmul/linear 权重反向梯度在输入非 2D 时可能采不到（UnsafeViewBackward 已知限制）。
- 性能基线：statistics 模式时间膨胀 1.6x(L0)~5.6x(mix)；md5 模式可达 19x~24x，详见 verify-and-troubleshoot.md。
