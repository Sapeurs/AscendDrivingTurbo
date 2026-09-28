# 数据预取与多线程优化全过程总结

> 本文总结 OneModel 感知大模型在昇腾 NPU 平台上进行数据预取与多线程（stream/thread）优化的完整过程，包括背景痛点、优化原理、代码修改点、实施细节与效果，并给出实践建议。

---

## 1. 背景与痛点

### 1.1 未优化时的核心问题

| 痛点                                     | 具体表现                                                                                      | 影响                                                                |
| ---------------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| **MMEngine 串行执行机制导致 Host-Bound** | 基于 MMEngine 框架的默认执行流串行执行数据预处理和前向计算，存在显著的串行阻塞问题            | 效率低下，NPU 大量时间空闲等待                                      |
| **NPU 算力闲置与资源利用率严重失衡**     | 在漫长的 CPU 预处理和 H2D 传输阶段，NPU 处于完全空闲等待状态，NPU 平均利用率极低（通常 <20%） | CPU 与 NPU 的工作负载在时间轴上无重叠，无法形成异构计算的流水线并行 |
| **多机线性度劣化**                       | H2D 操作依赖于 ARM CPU 的数据搬运能力，慢节点拖累整体同步进度                                 | 训练线性加速比严重劣化                                              |

### 1.2 优化前基线性能

| 指标             | 数值      |
| ---------------- | --------- |
| 1 机（8卡）单 step 耗时 | **6.92s** |
| 8 机（64卡）单 step 耗时 | **8.69s** |
| 8 机线性度       | **79.6%** |

**关键观察**：串行执行模式下，预处理开销完全无法被掩盖，NPU 在数据准备阶段处于空闲状态。

---

## 2. 优化原理

### 2.1 流水线并行思想

核心思想是将**数据预处理**和**模型计算**从串行改为并行，形成流水线：

```
优化前（串行）：
  [数据预处理] → [H2D传输] → [Forward] → [Backward] → [数据预处理] → ...
  ──────────────────────────────────────────────────────────────────────→ 时间
  NPU 空闲 ████████████  NPU 计算 ████████  NPU 空闲 ████████████

优化后（流水线并行）：
  主线程：                    [Forward₁] → [Backward₁] → [Forward₂] → ...
  预取线程+独立Stream：[预处理₂+H2D₂] ──────────── [预处理₃+H2D₃] ──────
  ──────────────────────────────────────────────────────────────────────→ 时间
  NPU 计算 ████████████████████████████████████████████████████████████
```

### 2.2 五个代码修改点（涉及 3 个文件）

整体优化涉及 **3 个文件、5 处代码修改**，缺一不可：

| # | 修改点 | 文件 | 作用 |
|---|--------|------|------|
| 1 | 注册 `NoneDataPreprocessor` | `models/perception/model_main.py` | 空操作预处理器，跳过 mmengine 默认的主线程同步 H2D |
| 2 | 配置 `data_preprocessor` | `configs_v2/perception_onemodel/perception_onemodel.py` | NPU 使用 `NoneDataPreprocessor`，GPU 保持默认 |
| 3 | 初始化异步组件 | `engine/loops/train_loop.py` `__init__` | 创建 `ThreadPoolExecutor`、`BaseDataPreprocessor.npu()`、`torch.npu.Stream()` |
| 4 | 实现 `async_prefetch` + `cast_metadata` | `engine/loops/train_loop.py` `npu_run_epoch` | 异步数据加载 + H2D + 元数据搬运（`non_blocking=True`） |
| 5 | `forward_train` 适配 NPU 元数据 | `models/perception/model_main.py` `forward_train` | NPU 使用已预处理的 `metadata_npu`，GPU 走原同步路径 |

### 2.3 各修改点详解

#### 修改点 1：NoneDataPreprocessor

```python
# model_main.py — 在 IS_NPU_AVAILABLE 条件块内注册
if IS_NPU_AVAILABLE:
    @MODELS.register_module()
    class NoneDataPreprocessor(nn.Module):
        """NPU 专用空操作 DataPreprocessor。"""
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data
```

**为什么需要**：mmengine 的 `BaseModel.train_step()` 会自动调用 `data_preprocessor(data)` 在主线程做同步 H2D。注册一个空操作的预处理器后，mmengine 不再阻塞主线程，实际的 H2D 由 `async_prefetch` 在异步线程中完成。

#### 修改点 3：初始化异步组件

```python
# train_loop.py — CustomTrainLoop.__init__
if IS_NPU_AVAILABLE:
    import concurrent.futures
    self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()
    self.stream = torch.npu.Stream()
```

三个组件各司其职：
- **`ThreadPoolExecutor(max_workers=2)`**：异步执行数据加载和预处理
- **`BaseDataPreprocessor.npu()`**：在 NPU 上执行实际的 H2D 传输
- **`torch.npu.Stream()`**：独立的 NPU 事件流，H2D 与计算不互相阻塞

#### 修改点 4：async_prefetch + cast_metadata

```python
# train_loop.py — npu_run_epoch 内部
def async_prefetch(dataloader_iter):
    def cast_metadata(data_):
        """将 map_targets 元数据从 CPU/numpy 搬到 NPU（non_blocking=True）。"""
        device = data_["img"].device
        targets_list = defaultdict(list)
        for meta in data_['data_metas']:
            map_targets = meta.metainfo['map_targets']
            for key, value in map_targets.items():
                if isinstance(value, list):
                    for v in value:
                        targets_list[key].append(to_device(v, device))
        # 用 MapItem 封装，供 forward_train 使用
        data_['metadata_npu'] = [
            MapItem(k, v) for k, v in targets_list.items()
        ]

    def _prefetch():
        try:
            with torch.npu.stream(self.stream):
                idx, data_batch = next(dataloader_iter)
                data_batch = self.data_preprocessor(data_batch, True)  # 异步 H2D
                cast_metadata(data_batch)                               # 异步元数据搬运
                return idx, data_batch
        except StopIteration:
            return None, None

    return self.executor.submit(_prefetch)

# 主循环：交替执行，预取与计算重叠
future = async_prefetch(dataloader)
while True:
    cur_idx, cur_data_batch = future.result()   # 等待当前批
    if cur_data_batch is None: break
    future = async_prefetch(dataloader)          # 立即提交下一批
    self.run_iter(cur_idx, cur_data_batch)       # 执行当前步训练
```

**关键点**：
- `cast_metadata` 处理的是复杂嵌套元数据（`map_targets`），包含 numpy 数组和 tensor，需要逐个搬到 NPU
- 使用 `MapItem`（来自 `qr_npu_plugin.utils`）封装 key-value 对，通过 `data_['metadata_npu']` 传递给模型
- `non_blocking=True` 确保 H2D 不阻塞 CPU 线程

#### 修改点 5：forward_train 适配

```python
# model_main.py — forward_train
if IS_NPU_AVAILABLE:
    # NPU：元数据已在 async_prefetch 中预处理
    data["map_list_info"] = {
        item.name: item.value for item in data["metadata_npu"]
    }
else:
    # GPU：原有的同步处理逻辑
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

---

## 3. 优化过程

### 3.1 调优阶段对比

| 阶段               | 2 卡耗时 | 16 卡耗时 | 线性度                 | 说明                                |
| ------------------ | -------- | --------- | ---------------------- | ----------------------------------- |
| 单独加预取         | ~4s      | ~9s       | **50%**                | 16 卡线性度只有 50%，单独预取无提升 |
| 加 stream + thread | —       | —        | 有改善                 | 加了 stream 后有些改善              |
| 去掉 wait_stream   | —       | —        | 进一步改善             | 配合独立线程进一步优化              |
| 综合优化后         | —       | —        | profiling 预处理更齐整 | 预处理变得齐整                      |

> 注：2 卡 = 1 机 × 2 NPU，16 卡 = 2 机 × 8 NPU。最终性能数据以 1 机（8卡）和 8 机（64卡）为准。

### 3.2 关键发现

- **单独加预取无收益**：16 卡线性度仍 50%，说明仅靠预取不够
- **必须配合 stream/thread 才有效**：独立 Stream 让 H2D 与计算不互相阻塞
- **去掉 wait_stream 是关键一步**：消除了流水线中的不必要同步点
- **NoneDataPreprocessor 是前提**：不跳过 mmengine 默认预处理器，异步 H2D 会被主线程的同步 H2D 覆盖

### 3.3 最终合入的 5 个优化点

| # | 优化点 | 文件 | 说明 |
|---|--------|------|------|
| 1 | 注册 `NoneDataPreprocessor` | `model_main.py` L36-40 | 跳过 mmengine 默认主线程 H2D |
| 2 | 配置 `data_preprocessor` | `perception_onemodel.py` L127-135 | NPU 启用 NoneDataPreprocessor |
| 3 | 初始化异步组件 | `train_loop.py` L87-94 | ThreadPoolExecutor + BaseDataPreprocessor.npu() + NPU Stream |
| 4 | async_prefetch + cast_metadata | `train_loop.py` L279-315 | 异步数据加载 + H2D + 元数据搬运 |
| 5 | forward_train NPU 适配 | `model_main.py` L996-1019 | NPU 使用预处理好的元数据 |

---

## 4. 优化效果

### 4.1 性能数据对比

| 指标           | 优化前 | 优化后    | 收益        |
| -------------- | ------ | --------- | ----------- |
| 1 机（8卡） step 耗时 | 6.92s  | **5.21s** | **↓22.7%** |
| 8 机（64卡） step 耗时 | 8.69s  | **6.53s** | **↓24.8%** |
| 8 机线性度     | 79.6%  | **79.8%** | +0.2pp      |

### 4.2 关键改善

- **性能提升**：单机与多机的耗时均减少 20% 以上，性能明显提升
- **NPU 使用率提升**：训练阶段的 NPU 使用率从 <20% 提升至 **90% 以上**
- **数据预处理开销被完全掩盖**：流水线并行使得 H2D 传输与模型计算重叠

---

## 5. 数据预取实践建议

### 5.1 通用建议

| 建议                           | 说明                                                  |
| ------------------------------ | ----------------------------------------------------- |
| **预取必须配合 stream/thread** | 单独加预取无收益，必须与独立 Stream、独立线程组合使用 |
| **去掉 wait_stream**           | 这是关键一步，消除流水线中的同步阻塞点                |
| **NoneDataPreprocessor 是前提** | 不跳过 mmengine 默认预处理器，异步 H2D 会被主线程同步 H2D 覆盖 |
| **profiling 验证**             | 通过 MindStudio Insight 确认预处理与计算是否真正并行  |

### 5.2 关键结论

> 数据预取是**必要但非充分**的优化，必须与独立 Stream、独立线程、NoneDataPreprocessor 组合使用才有效果。完整的优化需要修改 3 个文件、5 处代码。

### 5.3 注意事项

- **NPU Stream 创建开销**：不要为每个小操作都创建独立 Stream，合理复用
- **多机场景更敏感**：H2D 依赖 ARM CPU 搬运能力，慢节点会拖累全局同步
- **MapItem 依赖**：`cast_metadata` 使用 `qr_npu_plugin.utils.MapItem`，这是 NPU 平台特有的数据结构；GPU 平台需替换为普通 dict 或 namedtuple
- **显存占用略增**：异步预取同时持有当前步和下一步的数据，显存/内存占用略有增加
- **代码激活状态**：当前代码中上述 5 处修改点处于注释待激活状态，需取消注释后启用

### 5.4 修改文件清单

| 文件 | 修改内容 |
|------|---------|
| `models/perception/model_main.py` | NoneDataPreprocessor 注册（L36-40）+ forward_train NPU 适配（L996-1019） |
| `configs_v2/perception_onemodel/perception_onemodel.py` | data_preprocessor 配置（L127-135） |
| `engine/loops/train_loop.py` | 异步组件初始化（L87-94）+ async_prefetch 实现（L279-315） |
