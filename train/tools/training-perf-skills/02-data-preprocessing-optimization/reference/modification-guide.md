# 数据预处理优化 — 修改指导

本文档提供逐文件修改步骤、代码 diff 和验证方法，帮助将训练数据预处理改造为异步模式。

---

## 一、修改概览

| 序号 | 文件 | 改动类型 | 改动量 |
|------|------|---------|--------|
| 1 | `models/perception/model_main.py` | 新增 `NoneDataPreprocessor` 类 | ~10 行 |
| 2 | `configs_v2/xxx/perception_onemodel.py` | 配置 `data_preprocessor` | ~5 行 |
| 3 | `engine/loops/train_loop.py` | 新增 `async_prefetch` + `npu_run_epoch` | ~60 行 |
| 4 | `models/perception/model_main.py` | `forward_train` 适配 NPU 元数据 | ~10 行 |

**总计**：~85 行新增/修改代码

---

## 二、逐文件修改步骤

### 步骤 1：注册 NoneDataPreprocessor

**文件**：`models/perception/model_main.py`

**位置**：在 `IS_NPU_AVAILABLE` 定义之后、`from mmcv.cnn import DepthwiseSeparableConvModule` 之前

**修改前**（原始代码，约 L29-42）：

```python
IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

_npu_sync = lambda: torch.npu.synchronize() if IS_NPU_AVAILABLE else None

if IS_NPU_AVAILABLE:
    from qr_npu_plugin.utils import check_loss_graph_consistency

    # @MODELS.register_module()
    # class NoneDataPreprocessor(nn.Module):
    #     # a hook DataPreprocessor for npu.
    #     def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
    #         return data  # type: ignore

from mmcv.cnn import DepthwiseSeparableConvModule
```

**修改后**：

```python
IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

_npu_sync = lambda: torch.npu.synchronize() if IS_NPU_AVAILABLE else None

if IS_NPU_AVAILABLE:
    from qr_npu_plugin.utils import check_loss_graph_consistency

    @MODELS.register_module()
    class NoneDataPreprocessor(nn.Module):
        """NPU 专用空操作 DataPreprocessor。

        替换 mmengine 默认的 BaseDataPreprocessor，
        使其不在主训练线程做 H2D 传输。
        实际的 H2D 由 async_prefetch 在异步线程中完成。
        """
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data  # type: ignore

from mmcv.cnn import DepthwiseSeparableConvModule
```

**关键变更**：
- 取消注释 `@MODELS.register_module()` 装饰器
- 取消注释 `NoneDataPreprocessor` 类定义
- 添加完整 docstring 说明设计动机

---

### 步骤 2：配置文件启用 NoneDataPreprocessor

**文件**：`configs_v2/perception_onemodel/perception_onemodel.py`

**位置**：在 `model = dict(...)` 之前

**修改前**（原始代码，约 L124-135）：

```python
# If data_preprocessor is None, mmengine will call default data preprcosessor in gpu.
# for npu, ww change it to hookNone, mmengine will call custom class 'NoneDataPreprocessor' in npu.
# we will change it to prefeatch which can speedup h2d action.""
# if IS_NPU_AVAILABLE:
#     data_preprocessor_ = dict(type="NoneDataPreprocessor")
# else:
#     data_preprocessor_ = None

model = dict(
    type="PerceptionOneModelV2",
    # mode='test',
    # data_preprocessor=data_preprocessor_,
    img_norm_cfg=img_norm_cfg,
    ...
```

**修改后**：

```python
# NPU 使用 NoneDataPreprocessor（跳过主线程 H2D）
# GPU 保持默认（None = mmengine 自动创建 BaseDataPreprocessor）
if IS_NPU_AVAILABLE:
    data_preprocessor_ = dict(type="NoneDataPreprocessor")
else:
    data_preprocessor_ = None

model = dict(
    type="PerceptionOneModelV2",
    data_preprocessor=data_preprocessor_,
    img_norm_cfg=img_norm_cfg,
    ...
```

**关键变更**：
- 取消注释 `data_preprocessor_` 定义
- 取消注释 `model` 中的 `data_preprocessor=data_preprocessor_`
- 清理注释，使意图更清晰

---

### 步骤 3：实现 async_prefetch 训练循环

**文件**：`engine/loops/train_loop.py`

**修改 3.1：`__init__` 方法**

**位置**：在 `CustomTrainLoop.__init__` 的末尾，`if IS_NPU_AVAILABLE:` 块内

**修改前**（原始代码，约 L86-98）：

```python
        self._slow_prefetch_log = []
        if IS_NPU_AVAILABLE:
        #     # 创建线程池
        #     import concurrent.futures
        #     self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

        #     # prefeatch data_preprocessor
        #     self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()
        #     # 创建npu事件流
        #     self.stream = torch.npu.Stream()

            # 创建prof和precision采集对象
            self.npu_profiler = init_npu_profiler()
            self.npu_debugger = init_npu_precision_debugger(self.runner.model)
```

**修改后**：

```python
        self._slow_prefetch_log = []
        if IS_NPU_AVAILABLE:
            # 创建线程池
            import concurrent.futures
            self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

            # 在 NPU 上创建用于异步 H2D 的 DataPreprocessor
            self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()

            # 创建独立的 NPU 事件流，用于异步 H2D 传输
            self.stream = torch.npu.Stream()

            # 创建prof和precision采集对象
            self.npu_profiler = init_npu_profiler()
            self.npu_debugger = init_npu_precision_debugger(self.runner.model)
```

**关键变更**：
- 取消注释 `ThreadPoolExecutor` 初始化
- 取消注释 `BaseDataPreprocessor` 初始化
- 取消注释 `torch.npu.Stream()` 初始化
- 添加注释说明各组件作用

**修改 3.2：`npu_run_epoch` 方法**

**位置**：整个 `npu_run_epoch` 方法（约 L271-341）

**修改前**（原始代码已包含 async_prefetch，但需确认完整性）：

原始代码中的 `async_prefetch` 函数已经实现，主要检查点：

1. `cast_metadata` 函数是否正确实现：
   - 使用 `non_blocking=True` 进行异步传输
   - 结果存入 `data_['metadata_npu']`

2. `_prefetch` 函数是否在独立 Stream 中执行：
   - `with torch.npu.stream(self.stream):`

3. 主循环是否正确交替执行：
   - 等待当前步 → 提交下一步 → 执行当前步

**验证清单**：

```python
# 检查 1：ThreadPoolExecutor 是否初始化
assert hasattr(self, 'executor'), "self.executor 未初始化"

# 检查 2：BaseDataPreprocessor 是否在 NPU 上
assert hasattr(self, 'data_preprocessor'), "self.data_preprocessor 未初始化"
assert next(self.data_preprocessor.parameters()).device.type == 'npu', \
    "data_preprocessor 不在 NPU 上"

# 检查 3：NPU Stream 是否创建
assert hasattr(self, 'stream'), "self.stream 未初始化"
```

---

### 步骤 4：模型 forward_train 适配 NPU 元数据

**文件**：`models/perception/model_main.py`

**位置**：`forward_train` 方法中，处理 `map_list_info` 的部分（约 L989-1019）

**修改前**（原始代码）：

```python
        # if IS_NPU_AVAILABLE:
        #     # metadata_npu's values are preprocessed in train_loop.npu_run_epoch function.
        #     data["map_list_info"] = {
        #         item.name: item.value for item in data["metadata_npu"]
        #     }
        # else:
        #     device = data["img_feat"].device
        #     targets_list = defaultdict(list)
        #     for meta in data["data_metas"]:
        #         map_targets = meta.metainfo["map_targets"]
        #         for key, value in map_targets.items():
        #             if isinstance(value, list):
        #                 for v in value:
        #                     targets_list[key].append(to_device(v, device))
        #     data["map_list_info"] = targets_list
        device = data["img_feat"].device
        targets_list = defaultdict(list)
        for meta in data["data_metas"]:
            map_targets = meta.metainfo["map_targets"]
            for key, value in map_targets.items():
                if isinstance(value, list):
                    for v in value:
                        targets_list[key].append(to_device(v, device))
        data['map_list_info'] = targets_list
```

**修改后**：

```python
        if IS_NPU_AVAILABLE:
            # NPU 模式：元数据已在 async_prefetch 中预处理
            # metadata_npu's values are preprocessed in train_loop.npu_run_epoch
            data["map_list_info"] = {
                item.name: item.value for item in data["metadata_npu"]
            }
        else:
            # GPU 模式：原有的同步处理逻辑
            device = data["img_feat"].device
            targets_list = defaultdict(list)
            for meta in data["data_metas"]:
                map_targets = meta.metainfo["map_targets"]
                for key, value in map_targets.items():
                    if isinstance(value, list):
                        for v in value:
                            targets_list[key].append(to_device(v, device))
            data['map_list_info'] = targets_list
```

**关键变更**：
- 取消注释 NPU 分支
- 保留 GPU 分支作为 fallback
- 添加注释说明数据来源

---

## 三、验证方法

### 3.1 功能验证

**目标**：确保修改后训练结果与修改前一致。

**方法**：

1. **对比 loss 曲线**：
   - 修改前后各跑 100 步
   - 对比 loss 值，应完全一致（或差异 < 1e-5）

2. **对比模型输出**：
   - 使用相同的随机种子
   - 对比第一个 batch 的输出 tensor
   - 应完全一致（`torch.allclose(a, b, atol=1e-5)`）

3. **检查元数据搬运**：
   - 在 `forward_train` 中打印 `data["map_list_info"]` 的 key 和 shape
   - 对比修改前后，应完全一致

### 3.2 性能验证

**目标**：确认数据搬运时间被异步隐藏。

**方法**：

1. **对比 step 耗时**：
   - 修改前后各跑 100 步
   - 关注 `[STEP]` 日志中的 `before` 时间（数据准备时间）
   - 修改后 `before` 时间应显著下降

2. **监控 NPU 利用率**：
   - 使用 `npu-smi info` 监控
   - 修改后 NPU 利用率应提升（数据搬运期间不再空闲）

3. **分析异步效果**：
   - 在 `async_prefetch` 前后添加时间戳
   - 计算异步预取的实际耗时
   - 确认与训练计算有重叠

### 3.3 压力测试

**目标**：确保异步预取在长时间训练中稳定。

**方法**：

1. **长时间训练**：
   - 跑 1000 步以上
   - 监控内存/显存是否持续增长（内存泄漏）
   - 监控是否有异常报错

2. **多 epoch 训练**：
   - 跑 3 个 epoch 以上
   - 确认 epoch 切换时异步预取正常工作
   - 确认 DataLoader 重置时没有异常

---

## 四、常见问题

### Q1：修改后 loss 不一致

**原因**：元数据搬运逻辑有误。

**排查**：
1. 检查 `cast_metadata` 中的 `to_device` 函数是否正确处理所有类型
2. 检查 `MapItem` 是否正确封装了 key-value 对
3. 在 `forward_train` 中打印 `data["map_list_info"]` 对比

### Q2：训练报错 "CUDA out of memory" 或 "NPU out of memory"

**原因**：异步预取同时持有当前步和下一步的数据，显存占用增加。

**解决**：
1. 减小 `ThreadPoolExecutor(max_workers=2)` 中的 `max_workers`
2. 减小 DataLoader 的 `prefetch_factor`
3. 减小 batch size

### Q3：性能没有提升

**原因**：数据搬运不是瓶颈，或者异步预取没有正确重叠。

**排查**：
1. 检查 `[STEP]` 日志中的 `data_load` 时间
   - 如果 `data_load` 本身很小（< 0.1s），说明数据搬运不是瓶颈
2. 检查异步预取是否正确执行
   - 在 `_prefetch` 中添加时间戳日志
   - 确认异步任务与训练计算有重叠

### Q4：`MapItem` 导入失败

**原因**：`MapItem` 是 `qr_npu_plugin` 中的 NPU 特有数据结构。

**解决**：
- 如果不在 NPU 平台，需要替换为普通的 dict 或 namedtuple：
  ```python
  from collections import namedtuple
  MapItem = namedtuple('MapItem', ['name', 'value'])
  ```

---

## 五、检查清单

在提交修改前，请确认以下事项：

- [ ] `NoneDataPreprocessor` 已正确注册（`@MODELS.register_module()`）
- [ ] 配置文件中 `data_preprocessor_` 已正确设置
- [ ] `model` 字典中 `data_preprocessor=data_preprocessor_` 已启用
- [ ] `ThreadPoolExecutor` 已初始化（`max_workers=2`）
- [ ] `BaseDataPreprocessor` 已在 NPU 上创建（`.npu()`）
- [ ] `torch.npu.Stream()` 已创建
- [ ] `async_prefetch` 函数已实现（包含 `cast_metadata`）
- [ ] `npu_run_epoch` 主循环已正确交替执行
- [ ] `forward_train` 已适配 NPU 元数据处理
- [ ] 功能验证通过（loss 一致）
- [ ] 性能验证通过（step 时间下降）
- [ ] 压力测试通过（长时间训练稳定）

---

## 六、参考资源

- **代码模板**：`templates/` 目录
  - `none_data_preprocessor.py` — NoneDataPreprocessor 类
  - `async_prefetch_loop.py` — 异步预取训练循环
  - `config_data_preprocessor.py` — 配置文件模板

- **Skill 文档**：`SKILL.md`

- **总控 Skill**：`00-training-perf-orchestration/SKILL.md`
