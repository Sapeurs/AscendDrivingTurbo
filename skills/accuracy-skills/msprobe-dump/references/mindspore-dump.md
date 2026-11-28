# MindSpore / MSAdapter 场景接入 dump

> 来源：`docs/zh/user_guide/dump/mindspore_data_dump_instruct.md`、`mindspore_dump_quick_start.md`、`msadapter_data_dump_instruct.md`。
> 入口 API 是 `msprobe.mindspore.PrecisionDebugger`（**不是** DataDump）；无 CLI、无 env 开关；运行就是 `python xxx.py`。

## 1. 支持矩阵（先确认可行性）

| | 静态图 GRAPH_MODE | 动态图 PYNATIVE_MODE |
|---|---|---|
| 支持级别 | **仅 ms_backend + jit_level=O0/O1**：L0（Cell 级，需 MindSpore **≥2.7.0**）、L2（Kernel 级）。ge_backend / jit_level=O2 **不支持** | L0 / L1 / mix / L2 / debug 全支持 |
| start 位置 | L0：`start(model)`；**L2：`start()` 必须在模型实例化和 `mindspore.communication.init` 之前** | 训练循环内 start/stop/step |
| 输出目录 | L0 同动态图；L2 = MindSpore 官方 Ascend O0/O1 dump 布局 | L0/mix 且 MS≥2.7.0 有 jit 装饰 Cell 时，拆 `graph/`+`pynative/` 两级目录（最外层装饰 Cell 数据会重复，因 dump 算子两种模式都在） |

动态图内 `@mindspore.jit`：capture_mode=ast（PSJit）装饰部分按 API 采；bytecode（PIJit）回退 pynative 按 API 采；level=L2 只采装饰内 kernel。

## 2. 接口（与 PyTorch 版语义一致，命名换成 Cell）

```python
from msprobe.mindspore import PrecisionDebugger, seed_all
from msprobe.mindspore.common.utils import MsprobeStep     # MindSpore Callback

debugger = PrecisionDebugger(config_path="./config.json")  # 静态图必须传 config_path
debugger.start(model=None, token_range=None, rank_id=None) # model: Cell/List/Tuple；L1 传 model 可额外采 primitive API
debugger.stop(); debugger.step(); debugger.set_init_step(n)
debugger.save(variable, name); debugger.register_custom_api(mindspore, "matmul")
```

- `stop()`/`step()` 仅支持**未使用 Model 高阶 API** 的场景（动态图+静态图）。
- 用了 `Model.train()` 回调体系时，用 `MsprobeStep(debugger)` 回调代替手工三层接口：

```python
trainer.train(1, train_dataset, callbacks=[MsprobeStep(debugger)])
```

- 静态图 O0/O1 断点续训：加 `MsprobeInitStep()` 回调自动对齐初始 step。
- `seed_all(seed=1234, mode=False, rm_dropout=False)`：mode=True 开确定性算子+确定性 AllReduce/ReduceScatter/Reduce；rm_dropout 需在实例化 Dropout 前调用。
- 静态图 L0（Ascend Graph）大/密集 tensor 报 TensorDump 失败时：设 MindSpore 自身 env `MS_DUMP_SLICE_SIZE` / `MS_DUMP_WAIT_TIME`。
- L1 白名单文件：`<site-packages>/msprobe/mindspore/dump/dump_processor/hook_cell/support_wrap_ops.yaml`。

## 3. 最小示例

### 3.1 动态图（无 Model API）

```python
import mindspore as ms
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
from msprobe.mindspore import PrecisionDebugger, seed_all
seed_all()
debugger = PrecisionDebugger(config_path="./config.json")

for data, label in train_dataset:
    debugger.start()            # L1 非 primitive；L0/mix 或要 primitive 数据 → debugger.start(model)
    grad = grad_fn(data, label) # forward+backward
    optimizer(grad)
    debugger.stop()
    debugger.step()
```

### 3.2 静态图 O0/O1（ms_backend）

```python
ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend",
               jit_config={"jit_level": "O0"})
debugger = PrecisionDebugger(config_path="./config.json")
for data, label in data_loader:
    debugger.start(model)
    grad_net = ms.grad(model)(data)
    debugger.step()             # 静态图 L0 循环内无 stop
```

L2（Kernel 级）：`debugger.start()` 紧跟实例化之后（模型/通信初始化之前），循环外 `stop(); step()`。

### 3.3 config.json

与通用规范相同（task=statistics|tensor|exception_dump；rank/step/level/scope/list/data_mode/summary_mode），MindSpore 差异点：
- rank 为**每节点从 0 计**，一次配置对所有节点生效；静态图 L0 不支持指定 rank。
- 静态图 summary_mode 可配统计项列表，如 `["max","min"]`（L0 仅支持 statistics 或 max/min/mean/l2norm 组合；L2 支持 md5/statistics+全统计项）。
- L1 时 construct.json 为空（构图比对需 L0/mix）。

### 3.4 成功判据与产物

日志 `dump.json is at <dump_path>/step*` + banner `msprobe ends successfully.`；目录 `dump_path/step{N}/{rank{R}|proc{pid}}/`，MindSpore 下 tensor 文件为 **`.npy`**。命名前缀：Tensor=mindspore.Tensor、Functional=mindspore.ops、Primitive、Mint=mindspore.mint、MintFunctional、MintDistributed、Distributed=mindspore.communication.comm_func、Jit、Cell=mindspore.nn.Cell；条目格式与 PyTorch 对应（Cell 级 `Cell.{cell_name}.{ClassName}.forward.{N}`）。

## 4. MSAdapter（PyTorch 脚本经 MSAdapter 迁移）

底层是 MindSpore → **接口仍从 `msprobe.mindspore` 导入**，但对象是 torch.nn.Module / torch API：

```python
import mindspore as ms
import torch                    # ⚠️ 必须在 import msprobe 之前完成 torch 导入（工具靠此识别 MSAdapter 场景）
import torch.nn as nn
from msprobe.mindspore import PrecisionDebugger, seed_all
seed_all()
debugger = PrecisionDebugger(config_path='./config.json')

grad_fn = ms.value_and_grad(train_step, grad_position=0)
for inputs in data:
    debugger.start(model=net)   # net: torch.nn.Module
    out, grad = grad_fn(inputs)
    debugger.stop()
    debugger.step()
```

- 仅支持 L0 / L1 / mix；`start` 无 rank_id 参数；start+stop 必须在训练 for 循环内。
- 产物同 MindSpore（dump.json `framework: "mindtorch"`，tensor 记录多 `requires_grad` 字段）；npy 前缀走 torch 侧（Tensor=torch.Tensor、NPU=torch_npu 亲和、Module=torch.nn.Module…）。
- API 白名单仍是 pytorch 侧 `msprobe/pytorch/dump/api_dump/support_wrap_ops.yaml`。

## 5. 公共注意事项

- inplace 模块/API 及其上一节点的反向数据可能缺失（自动微分限制）；参/参梯不参与 L1 比对。
- 加工具后 loss/gnorm 变化 → item() 同步 / hook 机制，见 troubleshooting。
- 跨框架（MS vs PyTorch）比对需手工 API 映射。
- 性能基线：`docs/zh/baseline/mindspore_data_dump_perf_baseline.md`。
