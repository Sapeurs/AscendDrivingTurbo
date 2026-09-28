# config.json 全参数参考

> 来源：`docs/zh/user_guide/dump/config_json_introduct.md`（全文核对）。
> 默认模板：`<site-packages>/msprobe/config.json`（未指定 config_path 时使用，默认全 rank/全 step 的 L1 statistics）。
> `PrecisionDebugger(...)` 构造参数（task/dump_path/level/step）优先级高于 config.json，但可配项少。

## 1. 顶层通用参数

| 参数 | 必选 | 类型/默认 | 说明 |
|---|---|---|---|
| `task` | 可选 | str，默认 `"statistics"` | `"statistics"` 仅统计量；`"tensor"` 统计量+真实 tensor 数据；`"acc_check"` 精度预检（PyTorch，采集勿选）；`"nan_check"` NaN/Inf 检测（PyTorch）；`"structure"` 仅模型结构与调用栈 |
| `dump_path` | **必选** | str | 输出目录。路径字符限 `[A-Za-z0-9_/.-]`；重复运行会**覆盖**同名数据 |
| `rank` | 可选 | list[int\|str]，默认全采 | 采哪些卡：`[1, "0", "4-6"]`。**单卡必须 `[]`**。PyTorch：Rank ID 0..总卡数-1，配了实际未运行的卡 → 该 rank 数据为空。MindSpore：每节点均从 0 计数，一次配置对所有节点生效；静态图 L0 不支持指定 rank |
| `step` | 可选 | list[int\|str]，默认全采 | 采哪些迭代：`[0, 1, "2", "4-6"]`。必须指定训练脚本中真实存在的 step |
| `level` | 可选 | str，默认 `"L1"` | `"L0"` 模块级；`"L1"` API 级；`"L2"` kernel 级（PyTorch 见 pytorch_kernel_dump；list 必填）；`"mix"` L0+L1；`"debug"` 单点保存。L0/mix 仅 PyTorch/MSAdapter/MindSpore 动态图支持 |
| `async_dump` | 可选 | bool，默认 false | 异步落盘（step 结束统一写，训练过程不触发同步）。**显存溢出风险**；`task=tensor` 时必须配 `list` 限定范围；不支持 `summary_mode=md5` 与复数统计 |
| `dump_enable` | 可选 | bool | 动态启停开关：运行中修改 json 该字段（及其他字段）即时生效。初始设 `false`，需要时改 `true`。vLLM 场景若之后要切 level，初始 level 须设 `L0` 否则切换可能失败。仅 PyTorch |
| `extra_info` | 可选 | bool，默认 true | 是否输出 `stack.json`/`construct.json` |
| `precision` | 可选 | `"low"`(默认)\|`"high"` | high：统计量用 fp32 算（更准，大数值有显存溢出风险）；low：按原类型算 |
| `risk_level` | 可选 | 默认 `"FOCUS"` | API 风险过滤（仅 PyTorch，level=L1/mix 生效）：`ALL` 全采；`CORE` 只采融合计算/通信/精密计算等高风险 API；`FOCUS` = CORE + 关注类，排除 reshape/transpose/permute/to/view 等形状变换 |

## 2. task 子配置块

### 2.1 `"statistics": {...}`（最常用）

```json
"statistics": {
    "scope": [], "list": [], "tensor_list": [],
    "data_mode": ["all"], "summary_mode": "statistics",
    "slice": [], "request_id": ""
}
```

| 参数 | 说明 |
|---|---|
| `scope` | 区间锁定：**长度必须为 2**，工具命名格式的完整 API/Module 名，dump 两者之间数据。如 `["Tensor.add.0.forward", "Functional.square.2.forward"]`。level=L0 配模块名、L1 配 API 名、mix 均可 |
| `list` | 自定义采集算子列表。API 全称（`"Tensor.permute.1.forward"`）精确采；小写关键字（`"relu"`）**子串匹配**一类 API；mix 级别还可配模块名，展开 dump 该模块全部内部数据。level=L2 时 list 必填 |
| `tensor_list` | 对这些 API **额外保存完整 tensor**（统计量+真实数据），statistics 模式下混合采集的入口。nan_check 任务下含义不同：指定溢出时触发 `npu_nan_test` 深入分析的 API（子串匹配、落盘到 `extra-info/`） |
| `data_mode` | `["all"]` 或组合 `["forward","backward","input","output"]`（除 all 外可自由组合）。MindSpore 静态图只能单选；nan_check 下选 input 须同时选 output |
| `summary_mode` | `"statistics"`(默认，仅统计量) \| `"md5"`(统计量+CRC-32 校验值，PyTorch 用 CRC-32、MS 静态图用 MD5) \| `"xor"`(仅 XOR 校验值字段名为 md5，无 max/min 等；配 xor_checksum 编译包可加速) |
| `slice` | 对 tensor 切片后再统计/保存，list[dict]，key ∈ `dim`(默认0)/`size`(生效条件维度长度)/`begin`(闭)/`end`(开，负值支持)。示例：`[{"size":50,"begin":10,"end":20}]` = 第 0 维长度为 50 时保留 [10,20)。仅 statistics/tensor 任务，L0/L1/mix |
| `request_id` | 推理按请求切片：str，如 `"chatcmpl-req-0"`（vLLM 注意 chatcmpl- 前缀）。**必须**搭配 `debugger.start(scheduled_tokens={"chatcmpl-req-0": 10, ...})`；优先级高于 slice。仅 PyTorch 动态图 statistics/tensor |

### 2.2 `"tensor": {...}`（真实数据全复刻）

字段同 statistics（scope/list/data_mode/summary_mode/slice/request_id），另有两个确定性专用参数：

| 参数 | 说明 |
|---|---|
| `bench_path` | **md5 实时差异分析**：传入上次 `summary_mode=md5` 采集的数据目录（本次也要 summary_mode=md5），dump 中逐 tensor 与标杆比对 CRC-32，发现差异即自动落盘该节点真实数据 |
| `diff_nums` | 最大允许差异次数（默认 1，`-1`=持续检测到结束），仅配 bench_path 时生效 |

### 2.3 `"acc_check": {...}`（精度预检，PyTorch）

`white_list`/`black_list`（同时配置=白名单减黑名单）、`error_data_path`（未达标 API 数据保存路径）。采集数据时勿选此 task。

### 2.4 `"nan_check": {...}`（NaN/Inf，PyTorch）

`scope`/`list`/`tensor_list`/`data_mode` 同 statistics。硬性前提：
1. 带 `--include-mod=nan_check` 编译的包；CANN ≥ 8.5.0
2. `level` 必须 `"L1"`
3. 运行前 `export INF_NAN_MODE_FORCE_DISABLE=1`
4. 结果：dump.json 每 API 含 `is_nan` 字段（0/1，不保存统计值）。寄存器级检测，输出正常但判溢出 = 过程溢出（正常现象）；int64 结果不保证准确

### 2.5 `"structure"` / `"exception_dump"`

- `structure`：仅模型结构+调用栈（level=mix）。
- `exception_dump`：MindSpore 异常 dump，level=L2（静态图还需 jit_level=O0/O1）。

## 3. load 配置段（覆盖加载，PyTorch 专用）

顶层与 task 同级，用已有 L0/mix tensor dump 覆盖本次运行某模块输入，隔离前序累计误差：

```json
"load": {
    "path": "/home/data_dump_a",
    "modules": ["Module.relu.ReLU.forward.0"],
    "step": [], "rank": [],
    "dump_after_load": true
}
```

- `path`：源 dump 根目录（step{N}/ 的上一层）。
- `modules`：条目名 = dump_tensor_data 下 `.pt` 文件名去掉 `.input.{i}.pt`/`.kwargs.{key}.pt` 后缀，格式 `Module.{dotted}.{ClassName}.forward.{N}`，**forward.{N} 不可省略**（梯度累积时同模块多次调用对应不同 N）；不支持 backward。
- `dump_after_load`：false=只覆盖不 dump（看 loss 验证）；true=覆盖后继续 dump。
- 前提：源 dump 为 `task=tensor` + `level=L0|mix`；模块结构/命名两侧一致；shape/dtype 不匹配仅 warning 但仍替换（forward 可能报错）。
- 验证覆盖生效：对两次 dump 跑 `msprobe compare`，被覆盖模块 Cosine=1.0。

## 4. 场景速配

| 需求 | 配置组合 |
|---|---|
| 首次摸底（训练前几步） | statistics + mix + step[0,1] + risk_level 默认 |
| NPU/GPU 比对（API 粒度足够） | statistics + L1 + step 对齐 |
| 构图比对 / TensorBoard 可视化 | statistics + mix（两侧 level 一致，construct.json 非空） |
| 大模型怕磁盘爆 | statistics + L1 + `risk_level: "CORE"` + 少量 step |
| 确定性差异自动抓现场 | tensor + L1 + summary_mode=md5 + bench_path + diff_nums |
| 推理只采某个请求 | statistics + mix + request_id + start(scheduled_tokens=...) |
| 只看反向梯度 | statistics + `data_mode: ["backward"]` |
| 单点定位可疑模块内部 | 先 mix 定位模块 → `list: ["<模块名>"]` 展开 → tensor_list 存真实值 |
