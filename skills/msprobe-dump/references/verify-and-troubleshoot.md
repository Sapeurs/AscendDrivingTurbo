# 校验 dump 产物与排障

> 来源：`docs/zh/user_guide/dump/pytorch_data_dump_instruct.md`（输出说明）、`docs/zh/support/faq.md`、`docs/zh/baseline/pytorch_data_dump_perf_baseline.md`、quick_start。

## 1. 成功判据

1. 控制台（顺序出现）：每个目标 step 一次 `dump.json is at <dump_path>/step{N}.`；最后一个 step 后打 `msprobe ends successfully.` banner。
2. 训练继续跑（step 范围外不再采集）→ 看到 banner 后 Ctrl+C 安全，不影响已采数据。
3. `python3 <skill_dir>/scripts/check_dump.py <dump_path>` 全 PASS。

## 2. 产物目录逐文件解读

```text
dump_path/
├── step0/
│   ├── rank0/                 # 分布式：每卡一个 rank{ID}
│   │   ├── dump.json          # ★ 核心：API/Module 前反向统计量(+溢出/校验值)，比对的输入
│   │   ├── stack.json         # 调用栈：可疑 API → 回溯到用户代码行
│   │   ├── construct.json     # Module 层级结构（L1 时为空；构图比对必需）
│   │   ├── dump_tensor_data/  # 仅 task=tensor（或 tensor_list）：*.pt / *.npy 真实数据
│   │   └── dump_error_info.log# 仅在 dump 出错时生成 —— 见到就 tail 看原因
│   └── proc{pid}/             # 无 rank 信息进程（单卡即此目录；比对/可视化可解析；
│                              #   大模型中 CPU 预处理 proc 不参与解析）
└── step1/...
```

落盘时机：**pt/npy 逐算子实时写；json 要正常 `stop()` 才完整** —— 异常 kill 会造成"有 pt 没 json 或 json 不全"。

dump.json 要点：顶层 `{task, level, framework, dump_data_dir, data}`；每条目含 `input_args/input_kwargs/output`（L0 另有 `parameters`；backward 条目为 `input/output`）；每 tensor：`type/dtype/shape/Max/Min/Mean/Norm/requires_grad/data_name`(+`md5` 字段 when md5/xor)。统计量为 null 的合法情形：参数本身是 None、不支持的参数类型（有 warning）、bool tensor、NZ 格式 tensor、非 fp32/fp16/bf16 时 Mean/Norm 为 null。nan_check 任务下每 API 只有 `is_nan: 0/1`。

## 3. 性能 / 磁盘基线（16 层 Llama2 4 卡 + Llama2 8 卡，数量级参考）

statistics 模式时间膨胀：L0 ≈1.6x、L1 ≈4.8x、mix ≈5.6x；开 md5 后 L1 ≈19x、mix ≈24x（L0 ≈5.7x）。
tensor 模式单 step 数据量（gb_size=1）：L0 单卡 7.8GB / 8 卡 63GB；**L1 单卡 300GB / 8 卡 2.3TB**；mix ≈L1+L0。
→ 结论：大模型默认 statistics+少量 step；tensor 只用于 L0 或 `list/scope` 圈定的小范围。完整表见 `docs/zh/baseline/pytorch_data_dump_perf_baseline.md`。
实测补充（BEV 多任务感知模型，1k 版，单卡 Ascend910，statistics+L1）：约 2.5 万 API 记录/step，json 产物（dump.json+stack.json）约 33MB/step；进入迭代后含膨胀约 1.5~2min/step；模型构建+数据初始化约 8~10min（一次性，不计入单步）。

## 4. 下游命令速查

```bash
# NPU vs GPU（或两次运行）精度比对 → compare_result_*.xlsx + advisor_*.txt
# ⚠️ compare 入参随版本而异（8.3.3 实测）：CLI 为 -i compare.json，老文档里的 -tp/-gp 在新版已不适用
msprobe -f pytorch compare -i ./compare.json -o ./out                    # CLI：入参为比对配置文件
python3 -c "from msprobe.pytorch import compare_distributed as c; \
  c('<target>/step0','<golden>/step0','./out')"                          # 免配置文件函数式（推荐，自动识别 rank/stack）
msprobe compare -tp train_dump/step0 -gp infer_dump/step0 --consistent_check --backend fsdp -o out  # 训推一致性（老语法，按本机版本核对）
msprobe graph_visualize -tp <target_dump> -gp <golden_dump> -o ./vis    # 需两侧 L0/mix；→ *.vis.db
tensorboard --logdir ./vis --bind_all                                   # 浏览器 6006；防火墙场景 VSCode/ssh -L 转发
msprobe parse -d <bin_dump> -t pt -o ./out                              # ATB/.bin → pt/npy
msprobe overflow_check ...                                              # 整网首个溢出节点
python3 <skill_dir>/scripts/check_dump.py <dump_path> [--verbose]       # 本 skill 自带完整性体检
```

比对结果分析顺序：① `Result` 列筛 FAIL/different → ② `Err_Message`（未匹配/shape/dtype 不一致）→ ③ Mean/Max/Min/Norm 与相对误差（均值相对误差 >1% 视为可疑）→ ④ `NPU_Stack_Info`/stack.json 回溯代码。图模式提示"模型结构为空"：两侧 level 须同为 mix 或 L0，且 construct.json 非空。

## 5. FAQ 精选（症状 → 原因 → 处置）

| 症状 | 原因 | 处置 |
|---|---|---|
| 完全没有 dump 目录/数据 | start/stop 未执行到；config_path 没生效；rank 配了未运行的卡 | 确认循环真进入（打日志）；单卡 `rank: []`；核对实际 Rank ID |
| 个别 API 无数据 | 调用在 start/stop 区间外；`from torch import relu` 提前绑定绕过封装 | 挪区间；改 `torch.relu(x)` |
| 加了工具 loss/gnorm 变了、NaN 消失 | 统计量 item() 引入 D2H 同步改变了竞态 | `ASCEND_LAUNCH_BLOCKING=1` 验证；dump 用 `"async_dump": true` |
| L0/mix 下 gnorm 偏移 | hook 改变反向累加顺序 | 改用 L1 采集验证 |
| 某些模块反向数据缺失 | 模型用了废弃 `register_backward_hook`（日志有提示） | 模型代码改 `register_full_backward_hook` |
| vLLM: `two devices, cpu and npu:0` | Debugger 实例化早于 `LLM(...)` | 移到 LLM 构造之后 |
| 静默缺数据（特征值检测冲突） | NPU ASD 特性干扰 | `export NPU_ASD_ENABLE=0` |
| `contains special characters` | 路径解析后含非法字符（如 `abc++`、空格、中文） | 路径只用 `[A-Za-z0-9_/.-]` |
| Megatron/MindSpeed `activation_func must be F.gelu` 等类型校验错 | 库持有预绑定 API 引用被工具重包装 | Debugger 实例化提前到导包后；或注释 `support_wrap_ops.yaml` 里 `-gelu/-silu` |
| mix/L0 下首个 forward 即 `TypeError: mul(): argument 'input' (position 1) must be Tensor, not tuple`（栈里有 `msprobe .../api_dump/api_registry.py` + 量化模拟模块，典型 horizon_plugin_pytorch 的 `call_with_hooks`） | msprobe 注册在业务模块上的 hook 与"手动复制 `module._call_impl`"的 shim 冲突：shim 里 `BackwardHook.setup_input_hook` 把参数变形成 tuple 后交给被包装 API | 降级 `statistics+L1`（不挂模块 hook，绕开冲突；代价 construct.json 空、无构图比对）；或注释 `support_wrap_ops.yaml` 的 `mul`/`add`/`sub`/`cat`/`matmul` 等 shim 涉及 API（连锁崩溃逐个剔）保 mix，但这些 API 不再采集。详见 framework-integration.md §6 |
| 采集完成后 `pkill` 只杀了训练 worker → dump 目录 mtime 被刷新/数据被覆盖 | torchrun elastic agent 默认 `max_restarts>0`，worker 死后从头重启再跑，新进程重采**覆盖同 dump_path**（设计行为） | 先杀 agent（torchrun 进程）再确认 worker 清零；ssh 下 `pkill -f "train.py xxx"` 会匹配到远程 shell 自身命令行导致自杀（ssh 返回 255、训练没停成）→ 模式写 `[t]rain\.py` 括号断串；杀完 `ls -l` 核对 mtime |
| ssh 远程采集：`nohup ./xxx.sh &` 报 `Permission denied` | 仓库里的启动脚本常无执行位（NAS 上 640/644） | 用 `bash ./xxx.sh` 显式解释器启动，勿改用户文件权限 |
| `Failed to compile Op [AsStrided]` | transpose 包装与图编译冲突 | 注释 `support_wrap_ops.yaml` 中 `Tensor:` 下 `- t`、`- transpose` |
| `HCCL error code: EI0006` | CANN 过旧 | 升级 CANN |
| overflow check 报 `_clear_overflow_npu ... 107002` | 设备未绑定 | 单卡 `torch.npu.set_device('npu:0')`，多卡 `set_device(f'npu:{rank}')` |
| dataloader 后抛 `msprobe: exit after iteration {}` | 工具用异常结束运行的正常机制 | 忽略 traceback |
| npy dtype 与 dump.json 不一致 | NPU→CPU 搬运 cast 行为，`.pkl` 里 dtype 才权威 | 以 pkl 为准 |
| 反复 dump 数据被覆盖 | 设计行为 | 换 dump_path |
| 非 2D 输入的 matmul 权重梯度采不到 | UnsafeViewBackward 已知限制 | 用 L0 parameters_grad 数据替代 |
| GPU/NPU API 集合对不齐 | torch 版本+硬件差异 | 正常，用 mix 模块级兜底或 `-lm` 映射 |
| 内核级(L2) dump 报 `NameError: torch_npu` | GPU 环境不支持 L2；NPU 缺 torch_npu | 仅 NPU 用 L2 |
| 首迭代没数据、只有 step1 起 | step 从 **0** 计数,配置写成从 1 起 | "前 N 步"配 `["0-{N-1}"]`；续训对齐用 `set_init_step` |
| 采到的 loss/权重与原训练对不上 | `seed_all()` 重设了随机种子 | 原脚本的 `manual_seed` 放 `seed_all()` 之后,或 `seed_all(seed=原种子)` |
| Windows: `ModuleNotFoundError: No module named 'fcntl'` | file_utils 顶层 import POSIX 文件锁 | [../assets/msprobe_win_compat.py](../assets/msprobe_win_compat.py) 垫片(单进程 no-op 安全) |
| Windows: 所有路径报 `contains special characters` | 内部 realpath 产出 `E:\...`,反斜杠不在白名单 | 同上垫片;config 一律正斜杠 |
| `import msprobe` 成功但无 `msprobe.pytorch` | site-packages 有同名无关假包遮蔽 | 假包目录重命名挪开,`pip install mindstudio-probe` 重装 |
| 日志 `Full backward hook is firing...` / `Triton not available` / `No megatron find` | 工具挂钩子固有输出,非报错 | 忽略；CPU/GPU/Windows 采集链路的其他无害日志见 no-npu-golden-dump.md §5 |
| mmengine/感知栈导入期打 `ModuleNotFoundError("No module named 'decode'")`(带引号打印)、`Horizon plugin not found`、`Please install pytorch_metric_learning/faiss...`、collect_env 显示 `CUDA available: True`(NPU 被 mmengine 报成 CUDA) | 仓库自身可选依赖探测的打印,与 dump 无关 | 忽略；真崩溃会有 `[rank0]: Traceback` 与 `ChildFailedError`,以日志末尾的异常树为准 |

## 6. 采集完成后自检清单（交给用户前逐项确认）

- [ ] `step{N}` 数量 == config 的 step 集合；每 step 下 rank 目录覆盖预期卡数
- [ ] 每个 rank 目录有非空 `dump.json`（`check_dump.py` 自动）
- [ ] 无比对预期的空 `data` 段；无意外 `dump_error_info.log`
- [ ] 需构图比对时：`construct.json` 非空且两侧 level 一致
- [ ] 双端可比对：输入一致（seed/shuffle/数据）、step 编号对齐（必要时 `set_init_step`）
- [ ] 磁盘余量 ≥ 已产出量 × 预计剩余 step 数（tensor 模式尤其）

## 7. NPU vs GPU 比对分析报告（交付规范 + 配对假象甄别）

> 来源：8.3.3 双端 statistics+L1 实测（BEV 多任务感知模型，钉集 bs=1 5 步）。

### 7.1 报告必须含两大板块（缺一不交付）

**① dump 数据目录（NPU 与 GPU 双侧都要）**
- 两个 dump_root 绝对路径；step 目录清单；每 step 进程目录名（`rank` 还是 `proc{pid}`，双侧可能不同、要写明）。
- dump.json 大小、API 条目数、`check_dump.py` 校验结论。
- **可比性证据**：数据/代码/采样顺序如何钉住（同一物理盘/同一 ckpt/同 seed/shuffle=False/samples=1；清单 json md5、首 step API 家族调用次数双侧一致）。

**② 比对结果与结论**
- 比对命令与输出目录（各 step 的 `compare_result_*.xlsx` + `advisor_*.txt` 路径）。
- 总体统计：比对行数 / 匹配 / Warning / 未匹配、数值行 NRE 分位数（p50/p90/p99/max）。
- 极端差异**按"配对假象 vs 真实发散"分类**（甄别流程见 §7.3）。
- advisor Suspect Nodes 的判读（很多是 Python 标量假象，见 §7.4）。
- 与既有根因的对照；局限与下一步建议（tensor 级追"第一跳"、md5 确定性比对、`data_mapping.yaml` 人工配对等）。

### 7.2 compare 前置：bench 目录要可写 + 进程目录名必须是 `rank`

- 非分布式/`rank:[]` 单卡：NPU 侧落盘目录名常为 `rank`，但 GPU/CPU 侧常为 `proc{pid}`；compare_distributed 会报 `dump_dir contains 'proc12345'. Expected 'rank'`。
- 又若 golden 侧 dump 写在共享盘上、属主是另一台机器的 root，会报 `path ... is not writable`（compare 要求 bench 目录可写）。
- 处置（不动原始数据）：`cp -r <golden_root> <golden_copy>`（自己属主）→ `mv stepN/proc{pid} stepN/rank` → 用副本路径作 bench_dir。

### 7.3 配对假象甄别（先做，再下结论）

两平台 Python 标量/操作符类 API（`Tensor.__lt__`/`__eq__`/`__truediv__`/`sum`/`__sub__` 等，shape 常为 `[]`）调用次数天然不同（NPU 侧多出 `IS_NPU_AVAILABLE` 分支/数据搬运等），strict-name 按 `api.{index}` 配对会把不同代码行配成一对，产出 NRE 1e7~1e14% 的吓人行 + advisor 每步同一 Suspect Node。

一条命令查双侧各家族调用次数（计数一致才可信为真发散）：

```python
import json, re
from collections import Counter
def fams(p):
    d=json.load(open(p)); c=Counter()
    for k in d["data"]:
        m=re.match(r"(.+?)\.\d+\.", k)
        if m: c[m.group(1)]+=1
    return c
n=fams("npu/step0/rank/dump.json"); g=fams("gpu/step0/rank/dump.json")
for f in ["Functional.conv2d","Functional.grid_sample","Functional.linear","Tensor.sum","Tensor.__lt__","Tensor.__truediv__"]:
    print(f, "NPU", n.get(f,0), "GPU", g.get(f,0), "ALIGNED" if n.get(f,0)==g.get(f,0) else "COUNT_DIFF->index 配对不可信")
```

计数一致的家族（典型 conv2d/matmul/linear/grid_sample/MHA）其大误差才是真发散；计数不同的家族：
- 用 `stack.json` 抽查同 index 是否指向同一代码行（双侧 stack.json 格式 `{id: [[api 名列表],[stack 行列表]]}`，按名查）——指向不同行即坐实假象。
- 需要可靠数值时用 `msprobe -f pytorch compare -i compare.json -dm data_mapping.yaml` 手工映射（注意 8.3.3 `fuzzy_match=True` 自身崩，见 §7.4）。

### 7.4 8.3.3 实测坑

- `fuzzy_match=True`（compare_distributed 的 kwarg）5 步全崩：`Multiprocess statistics compare failed! Reason: Length mismatch: Expected axis has 18 elements, new values have 20 elements`（不同 API 入参数量差异致 pandas 列数不齐）→ **不可用**，改 data_mapping.yaml 或升版本。
- GPU/CPU 侧 statistics 每步记录数可能恒定（实测恒为 31000，疑似落盘截尾上限）→ 尾部 API 在 golden 侧缺失，target 侧这些 API 报未匹配；关键计算族计数一致且完整匹配，主体结论不受影响，但报告要在局限里写明。
- advisor 的 Suspect Node 常落在 `Tensor.__eq__.*.forward.input.N`（Python int 标量，两侧 1 vs 0）等处，其 output bool 两侧一致——**纯误报**，别据此追查。
- L1 下 `construct.json` 为空，compare 仅做 API 级统计比对，无模块级/构图视图（mix 在量化 shim 上会崩，见 framework-integration.md §6.3）。
