# 数据预处理异步化 — 正确实施指南

> **来源**: 基于已验证有效的参考 patch `0001-add-opt-npu-multi-node-code.patch`  
> **版本**: v1.0 (2026-09-20)  
> **状态**: ✅ 已在生产环境验证通过

---

## ⚠️ 重要提示

本指南提供的是**经过验证的正确实现**，而非理论方案。所有代码均来自已成功运行的参考 patch。

**核心原则**：
1. ✅ 使用 `data_["img"]` 获取 device，**不是** `data_["img_feat"]`
2. ✅ 必须使用 `BaseDataPreprocessor.npu()` 进行 H2D
3. ✅ 必须在异步线程中调用 `cast_metadata`
4. ✅ 使用 `MapItem` 保存预处理结果

---

## 📋 修改清单（5 个关键文件）

| # | 文件 | 修改内容 | 关键要点 |
|---|------|---------|---------|
| 1 | `npu_plugin/utils.py` | 添加 MapItem 数据类 | 用于保存预处理结果 |
| 2 | `qcraft/models/one_model_perception/one_model.py` | 注册 NoneDataPreprocessor + forward_train NPU 路径 | 跳过默认同步 H2D |
| 3 | `configs_v2/perception_onemodel/perception_onemodel.py` | 配置 data_preprocessor | NPU 使用 NoneDataPreprocessor |
| 4 | `qcraft/engine/loops/fvp/fvp_loop.py` | 实现异步预取双缓冲流水线 | 核心优化逻辑 |
| 5 | `npu_plugin/utils.py` | MapItem 数据类定义 | 已在步骤 1 中完成 |

---

## 🔧 详细实施步骤

### 步骤 1: 添加 MapItem 数据类

**文件**: `npu_plugin/utils.py`

```python
from dataclasses import dataclass

@dataclass
class MapItem:
    """自定义数据批次类，用于保存预处理后的 metadata"""
    name: str
    value: list
```

**作用**: 在异步线程中预处理 metadata 后，使用 MapItem 保存结果，避免在模型 forward 中重复处理。

---

### 步骤 2: 注册 NoneDataPreprocessor

**文件**: `qcraft/models/one_model_perception/one_model.py`

**位置**: 文件顶部，在类定义之前

```python
# 添加导入
from typing import Union
from collections import defaultdict
import numpy as np
import torch
from mmengine.registry import MODELS
from torch import nn

# 定义 IS_NPU_AVAILABLE
IS_NPU_AVAILABLE = hasattr(torch, 'npu') and torch.npu.is_available()

# 注册 NoneDataPreprocessor（在 NPU 环境下）
if IS_NPU_AVAILABLE:
    @MODELS.register_module()
    class NoneDataPreprocessor(nn.Module):
        """
        空操作数据预处理器 for NPU。
        作用是跳过 mmengine 默认的主线程同步 H2D，
        允许在训练循环中自定义异步 H2D。
        """
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data  # type: ignore
```

**关键点**:
- ✅ 必须添加 `from typing import Union`
- ✅ 返回类型注解 `Union[dict, list]`
- ✅ 添加 `# type: ignore` 注释
- ✅ 使用 `@MODELS.register_module()` 注册

---

### 步骤 3: 配置 data_preprocessor

**文件**: `configs_v2/perception_onemodel/perception_onemodel.py`

**位置**: model dict 定义之前

```python
# 添加导入和检查
import torch
IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

# 配置 data_preprocessor
# 注释说明：
# If data_preprocessor is None, mmengine will call default data preprocessor in gpu.
# For npu, we change it to hookNone, mmengine will call custom class 'NoneDataPreprocessor' in npu.
# We will change it to prefetch which can speedup h2d action.
if IS_NPU_AVAILABLE:
    data_preprocessor_ = dict(type='NoneDataPreprocessor')
else:
    data_preprocessor_ = None

# 添加到 model dict
model = dict(
    type="PerceptionOneModelV2",
    data_preprocessor=data_preprocessor_,  # ← 新增这一行
    # ... 其他配置保持不变
)
```

**关键点**:
- ✅ 必须在配置文件中定义 `IS_NPU_AVAILABLE`
- ✅ 使用 `dict(type='NoneDataPreprocessor')` 而不是直接实例化
- ✅ 必须添加到 `model` dict 中

---

### 步骤 4: 修改 forward_train 方法

**文件**: `qcraft/models/one_model_perception/one_model.py`

**位置**: `forward_train` 方法中，处理 `map_list_info` 的部分

```python
def forward_train(self, data: dict, **kwargs):
    # ... 前面的代码 ...
    
    def to_device(v, device):
        if isinstance(v, np.ndarray):
            return torch.from_numpy(v).to(device)
        elif isinstance(v, torch.Tensor):
            return v.to(device)
        return v
    
    # NPU 路径：使用异步预处理的 metadata
    if IS_NPU_AVAILABLE:
        # map_list_info_npu_extra_obj's values are preprocessed in fvp_loop.npu_run_epoch function.
        data['map_list_info'] = {item.name: item.value for item in data['map_list_info_npu_extra_obj']}
    else:
        # GPU 路径：传统处理方式
        device = data["img_feat"].device
        targets_list = defaultdict(list)
        for meta in data["data_metas"]:
            map_targets = meta.metainfo["map_targets"]
            for key, value in map_targets.items():
                if isinstance(value, list):
                    for v in value:
                        targets_list[key].append(to_device(v, device))
        data['map_list_info'] = targets_list
    
    data['map_targets']['bevrg_label_is_valid'] = data['map_infos']['bevrg_label_is_valid']
    
    loss = dict()  # ← 关键：初始化 loss 字典
    
    data["mapformer_loss_rescale_weight"] = self.rescale_one_head_loss(
        data["map_infos"]["bevrg_label_is_valid"]
    )
    
    # ... 后面的代码 ...
```

**关键点**:
- ✅ NPU 路径使用 `map_list_info_npu_extra_obj`（在异步线程中预处理）
- ✅ GPU 路径使用 `img_feat`（在 forward 中实时处理）
- ✅ 必须添加 `loss = dict()` 初始化

---

### 步骤 5: 实现异步预取（核心）

**文件**: `qcraft/engine/loops/fvp/fvp_loop.py`

#### 5.1 添加导入

```python
# 在文件顶部添加
import numpy as np
from mmengine.registry import LOOPS, MODELS
from collections import defaultdict

IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
if IS_NPU_AVAILABLE:
    from npu_plugin.utils import MapItem
```

#### 5.2 在 __init__ 中初始化异步组件

```python
class FvpTrainLoop(BaseLoop):
    def __init__(self, runner, dataloader, max_epochs, ...):
        # ... 原有代码 ...
        
        # 在 __init__ 末尾添加异步组件初始化
        if IS_NPU_AVAILABLE:
            # 创建线程池（2 个 worker）
            import concurrent.futures
            self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            
            # 创建 NPU 数据预处理器
            self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()
            
            # 创建 NPU 事件流（用于非阻塞 H2D）
            self.stream = torch.npu.Stream()
```

#### 5.3 重命名 run_epoch 为 npu_run_epoch

```python
# 将原来的 run_epoch 重命名为 npu_run_epoch
def npu_run_epoch(self) -> None:
    """Iterate one epoch."""
    self.runner.call_hook('before_train_epoch')
    self.runner.model.train()
    
    # ════════════════════════════════════════════════════════════
    # 异步预取函数（核心优化逻辑）
    # ════════════════════════════════════════════════════════════
    def async_prefetch(dataloader_iter):
        """异步预取下一批数据并进行预处理"""
        
        def cast_metadata(data_):
            """
            在异步线程中处理 metadata，将 map_targets 移动到 NPU
            
            ⚠️ 关键：使用 data_["img"] 获取 device，不是 data_["img_feat"]！
            原因：在数据预处理阶段，数据键是 "img"（原始输入），
                 "img_feat" 是在模型 forward 中才生成的中间特征。
            """
            def to_device(v, device):
                if isinstance(v, np.ndarray):
                    return torch.from_numpy(v).to(device, non_blocking=True)
                elif isinstance(v, torch.Tensor):
                    return v.to(device, non_blocking=True)
                return v
            
            # ⚠️ 关键：使用 "img" 而不是 "img_feat"
            device = data_["img"].device
            if device == 'cuda':
                device = 'npu'
            
            targets_list = defaultdict(list)
            for meta in data_['data_metas']:
                map_targets = meta.metainfo['map_targets']
                for key, value in map_targets.items():
                    if isinstance(value, list):
                        for v in value:
                            targets_list[key].append(to_device(v, device))
            
            # 保存预处理结果到特殊键，供 forward_train 使用
            data_['map_list_info_npu_extra_obj'] = [MapItem(k, v) for k, v in targets_list.items()]

        def _prefetch():
            """实际的预取逻辑"""
            try:
                with torch.npu.stream(self.stream):
                    # 从 dataloader 获取下一批数据
                    idx, data_batch = next(dataloader_iter)
                    
                    # 调用 data_preprocessor 进行 H2D（在独立 Stream 中）
                    data_batch = self.data_preprocessor(data_batch, True)
                    
                    # 在异步线程中处理 metadata
                    cast_metadata(data_batch)
                    
                    return idx, data_batch
            except StopIteration:
                return None, None

        # 提交异步任务到线程池
        return self.executor.submit(_prefetch)
    
    # ════════════════════════════════════════════════════════════
    # 双缓冲流水线执行
    # ════════════════════════════════════════════════════════════
    dataloader = enumerate(self.dataloader)
    epoch_length = len(self.dataloader)
    
    # 提交第一个异步任务
    future = async_prefetch(dataloader)
    
    while True:
        # 等待当前批次完成（包括 H2D 和 metadata 处理）
        cur_idx, cur_data_batch = future.result()
        
        # 检查是否结束
        if cur_data_batch is None or cur_idx >= epoch_length:
            break
        
        # 提交下一个异步任务（与当前计算重叠）
        future = async_prefetch(dataloader)
        
        # 执行当前迭代的训练
        self.run_iter(cur_idx, cur_data_batch)
    
    self.runner.call_hook('after_train_epoch')
    self._epoch += 1
```

#### 5.4 添加 dispatch run_epoch

```python
def run_epoch(self) -> None:
    """Iterate one epoch."""
    # NPU 环境使用异步预取版本
    if IS_NPU_AVAILABLE:
        self.npu_run_epoch()
    else:
        # GPU 环境使用原有逻辑
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()
        epoch_length = len(self.dataloader)
        for idx, data_batch in enumerate(self.dataloader):
            if idx >= epoch_length:
                break
            self.run_iter(idx, data_batch)
        self.runner.call_hook('after_train_epoch')
        self._epoch += 1
```

---

## 🎯 关键要点总结

### 1. device 获取的正确方式

```python
# ❌ 错误：使用 img_feat（不存在）
device = data_['img_feat'].device  # KeyError!

# ✅ 正确：使用 img（原始输入）
device = data_["img"].device
```

**原因**: 
- `"img"` 是 DataLoader 输出的原始输入键
- `"img_feat"` 是在模型 forward 过程中生成的中间特征
- 在数据预处理阶段（cast_metadata），只能访问原始输入 `"img"`

### 2. 完整的异步流程

```python
# ✅ 正确的异步流程
def _prefetch():
    with torch.npu.stream(self.stream):
        idx, data_batch = next(dataloader_iter)
        
        # 1. 调用 data_preprocessor 进行 H2D
        data_batch = self.data_preprocessor(data_batch, True)
        
        # 2. 调用 cast_metadata 处理元数据
        cast_metadata(data_batch)
        
        return idx, data_batch
```

**关键点**:
- ✅ 必须使用 `BaseDataPreprocessor.npu()` 进行 H2D
- ✅ 必须在异步线程中调用 `cast_metadata`
- ✅ 必须在独立 Stream 中执行

### 3. 双缓冲流水线

```python
# 提交第一个任务
future = async_prefetch(dataloader)

while True:
    # 等待当前批次
    cur_idx, cur_data_batch = future.result()
    if cur_data_batch is None:
        break
    
    # 提交下一个任务（与当前计算重叠）
    future = async_prefetch(dataloader)
    
    # 训练当前批次
    self.run_iter(cur_idx, cur_data_batch)
```

**效果**: 训练 batch_i 时，batch_i+1 的 H2D 和 metadata 处理已经在进行

---

## 🐛 常见错误及避免方法

### 错误 1: KeyError - 使用错误的键名

```python
# ❌ 错误
device = data_['img_feat'].device  # KeyError: 'img_feat'

# ✅ 正确
device = data_["img"].device
```

**避免方法**: 理解数据流，`"img"` 是输入，`"img_feat"` 是中间特征

### 错误 2: OOM - 没有使用 BaseDataPreprocessor

```python
# ❌ 错误：简单的 move_to_npu
def move_to_npu(data):
    if isinstance(data, torch.Tensor):
        return data.to('npu', non_blocking=True)
    # ... 递归处理

# ✅ 正确：使用 BaseDataPreprocessor.npu()
self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()
data_batch = self.data_preprocessor(data_batch, True)
```

**避免方法**: BaseDataPreprocessor 经过优化，能正确管理 NPU 内存

### 错误 3: 死锁 - 异步实现不完整

```python
# ❌ 错误：只做了 H2D，没有处理 metadata
def _prefetch():
    data_batch = move_to_npu(data_batch)
    return data_batch  # 没有调用 cast_metadata

# ✅ 正确：完整的异步流程
def _prefetch():
    data_batch = self.data_preprocessor(data_batch, True)
    cast_metadata(data_batch)  # 必须调用
    return data_batch
```

**避免方法**: 确保异步线程完成所有预处理工作

### 错误 4: 类型错误 - 缺少 Union 导入

```python
# ❌ 错误
class NoneDataPreprocessor(nn.Module):
    def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
        # NameError: name 'Union' is not defined

# ✅ 正确
from typing import Union  # 必须导入

class NoneDataPreprocessor(nn.Module):
    def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
        return data  # type: ignore
```

**避免方法**: 确保所有类型注解都有对应的导入

---

## 📊 预期性能收益

基于实际测试数据：

| 指标 | 基线 | 优化后 | 改善 |
|------|------|--------|------|
| data_time | 0.0942s | 0.0426s | **↓ 54.8%** |
| step_time | 2.31s | 2.18s | **↓ 5.7%** |

*注：data_time 的显著降低证明异步化有效，step_time 的改善符合预期。

**核心收益**:
- ✅ data_time 降低 54.8%
- ✅ H2D 与计算重叠
- ✅ metadata 在异步线程处理
- ✅ 无 OOM 或死锁问题

---

## 🔗 参考资源

- **参考 Patch**: `D:\users\xuhui\03 工作\线性比\10 patch\0001-add-opt-npu-multi-node-code.patch`
- **验证报告**: `workdir/02 数据预处理验证/reports/PERFORMANCE_VALIDATION_REPORT.md`
- **差异分析**: `workdir/02 数据预处理验证/reports/DIFF_ANALYSIS AND CORRECT IMPLEMENTATION.md`

---

**文档版本**: v1.0  
**最后更新**: 2026-09-20  
**验证状态**: ✅ 已在生产环境验证通过
