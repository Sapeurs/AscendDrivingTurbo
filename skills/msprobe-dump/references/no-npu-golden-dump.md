# 无 NPU 环境采集(CPU/GPU/Windows,golden 数据)

> 来源:2026-09 Windows 11 + Python 3.12 + torch 2.10.0+cpu 实测,msprobe 26.0.0(本地源码安装)。
> 场景:本机没有昇腾 NPU(或就是 Windows),但需要一份**结构完全一致的 dump 数据**——最常见是当
> `msprobe compare` 的 **golden 侧**(如 CPU/GPU 训练采 golden,NPU 采 target),或学习/演示采集链路。

## 1. 可行性原理(为什么不需要 NPU 也能 dump)

- msprobe 的 PyTorch 采集链路(`statistics`/`tensor` + `L0/L1/mix`)是**纯 Python 钩子**,
  `PrecisionDebugger` 只在导 torch 本身时硬依赖;`torch_npu` 全部是 try/except 容错导入。
- 源码 `python/msprobe/pytorch/common/utils.py`:

  ```python
  try:
      import torch_npu
  except ImportError:
      is_gpu = True   # 没有 torch_npu → 按 GPU/CPU 路径走,跳过全部 NPU 专属包装
  else:
      is_gpu = False
  ```

- 产物结构、dump.json 字段、命名规则与 NPU 侧完全一致(单进程落在 `proc{pid}/` 而非 `rank{R}/`),
  **可直接作为 `msprobe compare -gp <golden>/step0` 的输入**与 NPU target 比对。
- 不支持的:NPU 专属功能(`L2` kernel 级、`nan_check`、`aclgraph_dump`、overflow_check 等)——本来就需要 NPU/编译组件。

## 2. 安装(无 CANN 环境)

三条路,任选:

```bash
# a) PyPI + 国内镜像(网络差/代理挂掉时;实测 tuna 可用)
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple mindstudio-probe

# b) 本地源码直装 —— 源码构建默认是纯 Python(除非设 MSPROBE_CPP_BUILD=1),
#    因此 Windows/Linux 无 CANN 也能装,不需要 build.py 编译链
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-build-isolation <msprobe源码仓库路径>
#    (先 pip install hatchling;直接 pip install . 若构建隔离下载 hatchling 失败,加 --no-build-isolation)

# c) 离线 whl(与 a 等价,见 install-and-env.md §3.2)
```

### 装前必查:同名垃圾包遮蔽

PyPI/历史遗留里存在与本包**同名的无关 `msprobe` 包**(import 成功但只是命名空间残壳或另一工具)。
判别与处置:

```bash
pip show mindstudio-probe                      # 没有此包 = 没装真包
python -c "import msprobe; print(msprobe.__path__)"   # _NamespacePath(...) 或指向陌生目录 = 假包
python -c "from msprobe.pytorch import PrecisionDebugger"  # ModuleNotFoundError: msprobe.pytorch = 被遮蔽
# 处置:把 site-packages 下假 msprobe 目录重命名挪开(勿删,可逆),再装真包
```

## 3. Windows 专属:两处 Unix-only 依赖 + 兼容垫片

| # | 报错 | 根因(源码位置) | 处置 |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'fcntl'` | `core/common/file_utils.py` 顶层 `import fcntl`,仅做 json 读写建议锁 | 用垫片置 no-op(单进程/各 rank 独立文件,无锁竞争,安全) |
| 2 | 一切路径都报 `contains special characters` | `FILE_VALID_PATTERN = ^[a-zA-Z0-9_.:/-]+$` 不含 `\`,而 `FileChecker.common_check`/`FileOpen.check_file_path` 内部 `os.path.realpath` 在 Windows 产出 `E:\...` | 垫片放开 `\\`(冒号 `:` 本来就允许,**盘符路径可用**) |

**用法**:复制 [../assets/msprobe_win_compat.py](../assets/msprobe_win_compat.py) 到训练脚本同目录,在
`from msprobe...` **之前** `import msprobe_win_compat`。不改 site-packages,随时可整体移除。

配置书写规矩(Windows):

- `config_path` 在进入工具后有一段**原始字符串**校验(`pytorch/common/utils.py FILE_PATTERN`,不含 `:` 与 `\`)→
  给绝对路径用正斜杠,如 `"E:/proj/train/config.json"`,或简单用 `"./config.json"` 并从脚本目录启动。
- `dump_path` 同理一律正斜杠;推荐绝对路径,避免 CWD 漂移。

## 4. 语义纠偏(实测核对源码,通用于所有平台)

1. **step 从 0 计数**:`current_iter = loop + init_step`,第一次 `debugger.step()` 前 loop=0 →
   首迭代产物目录是 `step0`。所以"采集**前 10 步**" = `"step": ["0-9"]`;配 `["1-10"]` 会多采一步、
   且永远采不到第 1 个迭代(step0)。断点续训对齐用 `set_init_step(n)`。
2. **seed_all() 会重设随机种子**:`seed_all()` 内部固定 seed(默认 1234)。若原脚本自己有
   `torch.manual_seed(x)`,必须**先 `seed_all()` 再执行原脚本的 manual_seed**(或 `seed_all(seed=x)`),
   否则采集跑出来的数据/初始化与原训练不一致,失去"同一份数据"的可比性。
3. **采集完成后训练照常继续**,不会自动退出:配置的最后一个 step 落盘、打印
   `msprobe ends successfully.` 后,后续 step 的 start/stop 变成空转。小模型直接跑完无妨;
   大模型建议按原姿势尽早终止省时间。
4. **`statistics` 模式没有 `.pt` 文件属正常**:`check_dump.py` 表格里 tensor 文件数为 0/- 且 PASS;
   只有 `task=tensor` 或 `tensor_list` 命中才有 dump_tensor_data。

## 5. 已知无害日志/告警(非报错,勿浪费时间排查)

| 输出 | 说明 |
|---|---|
| `UserWarning: Full backward hook is firing when gradients are computed with respect to module outputs...` | 工具给模型挂反向钩子的固有提示(输入 tensor 不 require grad 时 PyTorch 的警告),不影响采集 |
| `[msprobe] Triton not available, skip patch Triton.run` / `No Triton run target patched` | 环境没装 triton,正常跳过 |
| `No megatron find.` | 非 Megatron 环境,探测信息 |
| `Custom api yaml is empty: .../custom_wrap_ops.yaml` | 未注册自定义 API,正常 |
| Windows 控制台中文乱码 | GBK 码页显示问题,与 dump 无关;`set PYTHONIOENCODING=utf-8` 可缓解 |

## 6. 最小可复现示例(线性模型,CPU)

```diff
  import torch
  import torch.nn as nn
+ import msprobe_win_compat                     # 仅 Windows;Linux CPU 不需要
+ from msprobe.pytorch import PrecisionDebugger, seed_all
+ seed_all()
  torch.manual_seed(0)                          # 原脚本种子,放 seed_all 之后保持数据一致
+ debugger = PrecisionDebugger(config_path="E:/proj/config.json")

  for epoch in range(1, epochs + 1):
+     debugger.start(model)                     # mix/L0 传 model;只 dump 子层(model.fc)
      pred = model(x); loss = criterion(pred, y)
      optimizer.zero_grad(); loss.backward(); optimizer.step()
+     debugger.stop(); debugger.step()
```

config(statistics + mix + 前 10 步):

```json
{
    "task": "statistics",
    "dump_path": "E:/proj/dump_out",
    "rank": [],
    "step": ["0-9"],
    "level": "mix",
    "async_dump": false,
    "extra_info": true,
    "statistics": {"scope": [], "list": [], "tensor_list": [],
                   "data_mode": ["all"], "summary_mode": "statistics"}
}
```

跑完校验:`python <skill_dir>/scripts/check_dump.py <dump_path>`,10 个 step 全 PASS 即成。
下游:`msprobe compare -tp <npu_dump>/step0 -gp <本golden>/step0 -o ./compare_out`。
