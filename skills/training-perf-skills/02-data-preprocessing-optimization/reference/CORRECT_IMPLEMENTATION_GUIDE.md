# 数据预处理异步化 — 正确实施指南（通用版）

> 本文档与 SKILL.md §11.4 七条铁律配套；所有代码示例中的键名均为**占位符**，
> 必须按"步骤 0 诊断"在目标仓库中实地确认，禁止照抄任何仓库（包括本文档示例）的键名。

---

## ⚠️ 核心原则

1. ✅ **平台设计唯一正确姿势**：真实 `BaseDataPreprocessor` 实例 + 预取线程内
   host 阻塞拷贝 + 零流序原语（见 SKILL.md §11.4，逐条对照）
2. ✅ **必须使用 `BaseDataPreprocessor.npu()` 进行 H2D**（真实实例，禁止手写复刻 cast_data）
3. ✅ **必须在异步线程中搬运嵌套元数据**（cast_metadata）
4. ✅ **device 获取不依赖业务键名**，按优先级：
   - 首选：真实预处理器实例自带 `self.data_preprocessor.device`
   - 次选：`next(model.parameters()).device`
   - 末选：嗅探数据批中的张量键（`.device`）——键名因业务而异，必须由诊断确定
5. ✅ **进入模型 kwargs 的容器只允许 plain dict/list**——PassthroughDataPreprocessor 移除了
   默认 cast_data 的"Mapping→plain dict 隐性消毒"，dict 子类（defaultdict 等）会撞
   DDP `_to_kwargs` 的 `type(obj)(pairs)` 重构（torch_npu 栈实测 TypeError）；
   预构建容器存回 data_batch 前必须 `dict(...)` 落地
6. ✅ **生产级 patch 往往是"循环层 + 环境层 + 模型层"三件套**（§11.5），
   单移植循环层时不得把全部收益归因预处理代码
7. ✅ **业务键名/类名/文件路径一律不写死**——本指南只规定"角色"，
   具体落点由目标仓库诊断决定

---

## 📋 修改清单（按"文件角色"，不绑定路径）

| # | 文件角色 | 修改内容 | 如何定位该文件 |
|---|---------|---------|--------------|
| 1 | 模型主文件（BaseModel 派生类所在） | 注册 `PassthroughDataPreprocessor` | `grep -rn "@MODELS.register_module" <code_path> --include="*.py"` 找模型注册处 |
| 2 | 训练配置文件（model dict 定义处） | 配置 `data_preprocessor` | `grep -rn "model\\s*=\\s*dict\\|data_preprocessor" <config_dir>` |
| 3 | 训练循环文件（TrainLoop 派生类所在） | 实现异步预取双缓冲 | `grep -rn "class.*TrainLoop\\|def.*run_epoch" <code_path>` |
| 4 | 模型主文件的训练入口（mmengine 约定为 forward_train，或重写的 forward/loss） | 消费预取元数据（保留原同步路径 fallback） | `grep -rn "def forward_train\|def loss\|def forward" <code_path>` |

> 若目标仓库存在与"逐条把嵌套元数据搬上卡"等价的代码段（常见于模型训练入口），
> 它就是你 cast_metadata 要**前移**的内容——读什么键、搬什么字段、产出什么结构，
> 全部以该段代码为准。

---

## 🔧 实施步骤

### 步骤 0: 数据流诊断（必做，先于一切修改）

在训练循环的 `run_iter` 首次调用处注入一次性诊断，输出：

```python
def _meta_fields(elem):
    """统一取元数据字段载体：BaseDataElement.metainfo 或裸 dict（老式形态）"""
    f = getattr(elem, "metainfo", None)
    return f if isinstance(f, dict) else (elem if isinstance(elem, dict) else None)

def debug_data_flow(self, data_batch):
    print(f"顶层键: {list(data_batch.keys())}")
    print(f"张量键: {[k for k, v in data_batch.items() if isinstance(v, torch.Tensor)]}")
    for k, v in data_batch.items():
        if isinstance(v, (list, tuple)) and len(v) > 0:
            fields = _meta_fields(v[0])
            if fields is not None:
                print(f"元数据容器键: {k}; 字段键: {list(fields.keys())}")
                print(f"  list 型字段: {[mk for mk, mv in fields.items() if isinstance(mv, list)]}")
```

诊断结论要回答三个问题：
1. **元数据容器键**是什么（逐样本元数据所在的顶层键，载体为 metainfo
   （BaseDataElement）或裸 dict；键名随仓库而异——老式 mmdet 常用 `img_metas`，
   新式命名各不同，一律以实测为准，不得假设）；
2. **需前移的字段**是容器中哪些 default_collate 处理不了的嵌套 list
   （常见如标注目标、标定矩阵等，字段名因业务而异）；
3. **模型训练入口在哪里消费这些字段**（决定第 4 处修改的落点与产出键名）。

### 步骤 1: 注册 PassthroughDataPreprocessor

**文件角色**: 模型主文件（类定义之前的模块级）

```python
import torch
from mmengine.registry import MODELS
from torch import nn
from typing import Union

NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

if NPU_AVAILABLE:
    @MODELS.register_module()
    class PassthroughDataPreprocessor(nn.Module):
        """空操作数据预处理器 for NPU：跳过默认的主线程同步 H2D，
        由训练循环中的预取路径完成 H2D。"""
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data  # type: ignore
```

**检查点**: `Union` 等类型注解的 import 齐全；注册发生在 NPU 条件块内（GPU 行为不受影响）。

**副作用检查（启用前必做）**: PassthroughDataPreprocessor 对 train/val/test **一律**恒等透传。
若验证窗口内会跑 val/test 而 val 路径没有自己的预处理，数据会停留 CPU → 报错。
确认 val_interval/val_begin 不命中，或仅训练循环消费预取数据。

### 步骤 2: 配置 data_preprocessor

**文件角色**: 训练配置文件，model dict 定义之前

```python
if NPU_AVAILABLE:
    data_preprocessor_ = dict(type="PassthroughDataPreprocessor")
else:
    data_preprocessor_ = None   # GPU 保持 mmengine 默认

model = dict(
    type="<按目标仓库原值保留>",
    data_preprocessor=data_preprocessor_,   # ← 新增
    ...
)
```

### 步骤 3: 训练循环实现异步预取（核心）

以 `templates/async_prefetch_loop.py` 为骨架，三要素：

```python
# __init__ 末尾（NPU 条件块内）
self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
self.data_preprocessor = MODELS.build(dict(type="BaseDataPreprocessor")).npu()
self.stream = torch.npu.Stream()      # 仅作分配/执行上下文，非流序异步

# 预取线程函数（步骤 0 的键在这里以配置注入）
def _prefetch():
    with torch.npu.stream(self.stream):
        idx, data_batch = next(dataloader_iter)
        data_batch = self.data_preprocessor(data_batch, True)  # host 阻塞 H2D
        cast_metadata(data_batch)                              # 同样阻塞
        return idx, data_batch

# 双缓冲主循环
future = submit_prefetch()
while True:
    idx, batch = future.result()          # 返回即"已驻卡"
    if batch is None: break
    future = submit_prefetch()            # 与当前步计算重叠
    self.run_iter(idx, batch)
```

cast_metadata 内部要点：
- `to_device` 默认阻塞（铁律 4）；
- device 取 `self.data_preprocessor.device`（原则 4）；
- 元数据容器与字段名用**配置常量**，值来自步骤 0，不硬编码业务键名；
- 产出**plain dict**（原则 5/铁律 7）。

### 步骤 4: 模型训练入口消费预取元数据

```python
# 训练入口（如 forward_train）中,原"逐条搬元数据上卡"代码段处:
if NPU_AVAILABLE and "<PREPRO_META_KEY>" in data:
    # 预取线程已完成搬运,直接消费(键名与产出结构按步骤 0 诊断对齐)
    data["<原消费键>"] = data["<PREPRO_META_KEY>"]
else:
    # 保留原同步路径(fallback,含 GPU)
    ...
```

**必须保留 fallback**：预取未启用（如单测、非 NPU 环境）时原逻辑可独立工作。

---

## 🐛 常见错误及避免方法

### 错误 1: KeyError——照抄了别的仓库的键名
**避免**: 一切键名出自步骤 0 诊断；示例中的名字都是占位符。

### 错误 2: 手写复刻 cast_data 做 H2D
真实 cast_data 只搬 Tensor/BaseDataElement，`np.ndarray` 留在 CPU；复刻时把
ndarray 也搬上卡会改变下游布尔索引语义 → 随机 step 崩溃。
**避免**: 永远调用真实 `BaseDataPreprocessor` 实例。

### 错误 3: 加 Event/record_stream/跨流异步"优化"H2D
torch_npu 栈上该模式实测不可靠（流同步失败竞态）。
**避免**: host 阻塞拷贝 + 零流序原语；并行度全部来自线程层。

### 错误 4: dict 子类进模型 kwargs
defaultdict 等原样进入 DDP `_to_kwargs` 的 `type(obj)(pairs)` 重构 → TypeError。
**避免**: 预构建容器 `dict(...)` 落地。

### 错误 5: 类型注解缺 import（Union 等）
**避免**: 注册类后立刻 py_compile 检查。

### 错误 6: val/test 路径被 PassthroughDataPreprocessor 透传
**避免**: 步骤 1 的副作用检查。

---

## 📊 预期收益（量化口径，非承诺数字）

收益 = **主线程可隐藏预处理耗时占单步时间比例 × ~0.8**。实施前用一次性计时
（DEBUG 日志记录 load/h2d/meta 段耗时）量化可隐藏比例，再写入方案承诺。

可观测信号（相对本仓库基线，非绝对值）：
- `data_time` 显著下降（预处理搬离主线程的直接计量）；
- step 均值下降幅度与可隐藏比例同量级；
- P95 改善通常大于均值改善（同步 H2D 尖峰被结构性消解）；
- 显存峰值 +1 驻留 batch 量级（双缓冲代价，需对照显存阈值）。

**警示**: 禁止引用任何"其他项目的百分比"做本仓库承诺。

---

**配套**: SKILL.md §11.4 七条铁律 / §11.5 环境护栏与进程卫生 / templates/
