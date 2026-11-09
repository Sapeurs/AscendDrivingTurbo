# 数据预处理异步化 — 通用实施框架

> **目标**: 适配任意 mmengine 训练代码；文档中出现的具体键名一律为诊断输出**示例**，非配置模板

---

## 🎯 核心理念

**通用框架 ≠ 固定代码**，而是：
1. ✅ 提供诊断工具，理解数据流
2. ✅ 提供决策树，选择正确的实现
3. ✅ 提供模板代码，快速适配
4. ✅ 提供验证方法，确保正确性

**但先服从平台铁律（SKILL.md §11.4，七条）**——本框架所有"通用化/配置化"只作用于
键名与字段，不作用于以下三点，任何业务下不得变通：
- 主数据搬运 = 调用真实 `BaseDataPreprocessor` 实例，**禁止手写复刻 cast_data**；
- 拷贝 host 阻塞 + 分配/写入同 stream 上下文，**禁止 Event/record_stream/跨流异步**；
- 进入模型 kwargs 的容器一律 plain dict/list（dict 子类会撞 DDP 参数重构）；
- 收益按"可隐藏耗时 ×0.8"量化承诺，崩溃先查模型侧 `.cpu()/.cuda()`/`torch.where` 脆弱算子。

---

## 📋 通用实施流程（7 步）

### 步骤 0: 数据流诊断（最关键）

在修改代码之前，**必须**先理解数据流：

```python
# 在训练循环中添加诊断代码
def debug_data_flow(self, data_batch):
    """诊断数据流，找出正确的键名和结构"""
    print("\n" + "="*80)
    print("DATA FLOW DIAGNOSTICS")
    print("="*80)
    
    # 1. 打印顶层键
    print(f"\n[1] 顶层键: {list(data_batch.keys())}")
    
    # 2. 找出张量类型的键（用于确定 device）
    tensor_keys = []
    for key, value in data_batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  - {key}: Tensor, shape={value.shape}, device={value.device}")
            tensor_keys.append(key)
        elif isinstance(value, dict):
            print(f"  - {key}: Dict with keys {list(value.keys())}")
        elif isinstance(value, list):
            print(f"  - {key}: List of length {len(value)}")
    
    # 3. 嗅探元数据容器（不预设键名；字段载体两种形态：mmengine BaseDataElement
    #    的 metainfo 属性 / 裸 dict 元素（老式 img_metas 风格））
    def _meta_fields(elem):
        f = getattr(elem, 'metainfo', None)
        return f if isinstance(f, dict) else (elem if isinstance(elem, dict) else None)

    meta_keys = [k for k, v in data_batch.items()
                 if isinstance(v, (list, tuple)) and len(v) > 0
                 and _meta_fields(v[0]) is not None]
    for mk in meta_keys:
        container = data_batch[mk]
        print(f"\n[2] 元数据容器键: {mk}, 长度: {len(container)}")
        first_meta = container[0]
        print(f"  类型: {type(first_meta)}")
        fields = _meta_fields(first_meta)
        shape = ('metainfo(BaseDataElement)'
                 if isinstance(getattr(first_meta, 'metainfo', None), dict) else '裸dict')
        print(f"  载体形态: {shape}")
        print(f"  字段键: {list(fields.keys())}")

        # 找出列表类型的字段（需要异步处理）
        for key, value in fields.items():
            if isinstance(value, list):
                print(f"    - {key}: List (需要异步处理)")
        if shape == '裸dict':
            print("  ⚠️ 裸 dict 形态可能误匹配非元数据的 dict 列表，以消费位置实际读法为准")
    
    # 4. 确定 device 获取方式
    print(f"\n[3] 建议的 device 获取方式:")
    if tensor_keys:
        print(f"  device = data_batch['{tensor_keys[0]}'].device")
    else:
        print(f"  ⚠️ 没有找到张量，需要手动检查")
    
    print("="*80 + "\n")

# 在 run_iter 开始处调用
def run_iter(self, idx, data_batch):
    if idx == 0:  # 只在第一次调用
        self.debug_data_flow(data_batch)
    # ... 原有代码
```

**输出示例**：
```
DATA FLOW DIAGNOSTICS
================================================================================

[1] 顶层键: ['inputs', 'img_metas', 'mode']
  - inputs: Tensor, shape=torch.Size([1, 6, 3, 928, 1600]), device=cpu
  - img_metas: List of length 1

[2] 元数据容器键: img_metas, 长度: 1
  类型: <class 'mmengine.structures.data_sample.DataSample'>
  载体形态: metainfo(BaseDataElement)
  字段键: ['img_path', 'ori_shape', 'lidar2img', 'timestamp']
    - lidar2img: List (需要异步处理)
    - timestamp: List (需要异步处理)

[3] 建议的 device 获取方式:
  device = data_batch['inputs'].device
```

**关键信息**：
- ✅ 输入张量键与元数据容器键 = 诊断实际打印值（上方仅为示例输出，换仓库可能全不同）
- ✅ 需异步处理的字段 = 容器中**消费位置实际读取**的 list 型字段；载体可为 metainfo 或裸 dict

---

### 步骤 1: 确定设备获取方式

**优先级**（不依赖任何业务键名的方案排在前面）：

```
方案 A(首选): 真实预处理器实例自带 device
   device = self.data_preprocessor.device     # MODELS.build(BaseDataPreprocessor).npu() 之后
方案 B(次选): 模型参数所在 device
   device = next(model.parameters()).device
方案 C(末选): 嗅探数据批中的张量键 —— 键名必须来自步骤 0 诊断
   device_key = find_device_key(data_batch); device = data_batch[device_key].device
```

**方案 C 的键名决策树**：

```
问 1: 数据中有哪些张量键？
├─ 使用诊断代码找出所有张量键
└─ 取主输入张量（通常最大的那个）

问 2: 这个键在 data_preprocessor 后还在吗？
├─ 是 → 使用这个键获取 device
└─ 否 → 检查 data_preprocessor 输出，找新的张量键
```

**常见键名**：
| 模型类型 | 可能的键名 |
|---------|-----------|
| 单目/多目 | `"img"`, `"image"`, `"inputs"`, `"image0"` |
| 点云 | `"points"`, `"lidar"` |
| 多模态 | `"img"`, `"points"`, `"image"`, `"lidar"` |

**验证方法**：
```python
# 在 cast_metadata 开始处添加
print(f"DEBUG: data_ keys = {list(data_.keys())}")
print(f"DEBUG: tensor keys = {[k for k, v in data_.items() if isinstance(v, torch.Tensor)]}")
```

---

### 步骤 2: 确定需要异步处理的 Metadata

**决策树**：

```
问 1: 元数据容器中有哪些列表类型的字段？（载体为 metainfo 属性或裸 dict）
├─ 使用诊断代码找出所有列表字段
└─ 这些字段通常需要异步处理（因为 default_collate 无法处理）

问 2: 这些字段需要移动到 NPU 吗？
├─ 是 → 在 cast_metadata 中处理
└─ 否 → 保持原样
```

**常见需要处理的字段**：
| 字段类型 | 示例 | 处理方式 |
|---------|------|---------|
| 传感器标定 | lidar2img 等矩阵 | 搬运到 NPU |
| 标注派生 | anno_* 系列嵌套 list | 按模型侧实际读取搬运 |
| 数值序列 | timestamp 等 | 搬运到 NPU |
| 字符串标识 | img_path | 保持 CPU（字符串） |

---

### 步骤 3: 实现通用的 cast_metadata

**模板代码**：

```python
def cast_metadata(data_, target_keys, meta_list_key, prepro_key, device):
    """
    通用的 metadata 搬运函数（在预取线程中调用）

    Args:
        data_: 数据批次
        target_keys: 需要搬运的嵌套元数据字段名列表（metainfo 字段或裸 dict 键；
                     从步骤 0 诊断获得；None=自动取 list 字段）
        meta_list_key: 顶层元数据容器键（从步骤 0 诊断获得；老式 mmdet 约定如 img_metas
                       仅为示例，各仓库命名不同，不得假设）
        prepro_key: 预取产物存放键（模型训练入口按此键消费）
        device: 目标 device（首选真实预处理器实例的 .device，见步骤 1 方案 A）
    """
    def to_device(v, device):
        # host 阻塞(铁律):在预取线程内完成,不占主线程;改 non_blocking 需先加
        # SKILL.md §11.5 环境护栏。
        if isinstance(v, np.ndarray):
            return torch.from_numpy(v).to(device)
        elif isinstance(v, torch.Tensor):
            return v.to(device)
        return v

    from collections import defaultdict
    targets = defaultdict(list)
    for meta in data_.get(meta_list_key, []):        # 键名来自诊断,不硬编码
        # 字段载体：mmengine BaseDataElement.metainfo 或裸 dict 本身（老式形态）
        fields = getattr(meta, 'metainfo', None)
        if not isinstance(fields, dict):
            fields = meta if isinstance(meta, dict) else None
        if fields is None:
            continue
        keys = target_keys or [
            k for k, v in fields.items() if isinstance(v, list)
        ]
        for key in keys:
            value = fields.get(key)
            if isinstance(value, list):
                for v in value:
                    targets[key].append(to_device(v, device))

    # 铁律 7:plain dict 落地(勿把 defaultdict 直接放进 data_batch)
    data_[prepro_key] = {k: v for k, v in targets.items()}
```

**使用示例**：
```python
# 全部参数来自步骤 0 诊断结果(下列键名仅为示例,不可照抄)
cast_metadata(
    data_batch,
    target_keys=['<字段1>', '<字段2>'],   # 诊断出的嵌套 list 字段
    meta_list_key='<元数据容器键>',        # 诊断出的顶层容器键
    prepro_key='<预取产物键>',             # 与模型训练入口消费处约定一致
    device=self.data_preprocessor.device,
)
```

---

### 步骤 4: 实现通用的 device 查找

```python
def find_device_key(data_batch):
    """
    自动查找用于获取 device 的键
    
    策略：
    1. 优先查找常见的输入键名
    2. 其次查找第一个张量键
    3. 最后返回 None（需要手动指定）
    """
    # 常见输入键名（按优先级排序）
    common_keys = ['inputs', 'img', 'image', 'image0', 'points', 'lidar']
    
    for key in common_keys:
        if key in data_batch and isinstance(data_batch[key], torch.Tensor):
            return key
    
    # 查找第一个张量键
    for key, value in data_batch.items():
        if isinstance(value, torch.Tensor):
            return key
    
    return None
```

---

### 步骤 5: 适配训练入口（消费预取元数据）

训练入口方法名最常见的是 mmengine 分发约定 `forward_train`（train_step → loss →
forward(mode='train') → forward_train）；仓库直接重写 `forward`/`loss` 或非
mmengine 框架时，以该仓库实际消费元数据的方法为锚，替换下方示例方法名即可。

**模板代码**（示例以 forward_train 约定名为锚）：

```python
def forward_train(self, data, **kwargs):
    # ... 前面的代码 ...

    if NPU_AVAILABLE and '<预取产物键>' in data:
        # NPU 路径：消费预取线程已搬上卡并落地为 plain dict 的元数据
        # （键名与产出结构 = 步骤 0 诊断 + 循环侧 cast_metadata 的配置）
        data['<原消费键>'] = data['<预取产物键>']
    else:
        # GPU 路径 / 预取未启用：保留原有同步处理逻辑作为 fallback
        device_key = find_device_key(data)
        if device_key:
            device = data[device_key].device
            # ... 原有的 metadata 处理逻辑 ...

    loss = dict()
    # ... 后面的代码 ...
```

**注意**：进入模型 kwargs 的容器一律 plain dict/list（SKILL.md §11.4 铁律 7）——
PassthroughDataPreprocessor 透传后 defaultdict 等 dict 子类会原样到达 DDP 参数重构路径。

---

## 🔧 通用化实施检查清单

### Phase 1: 诊断阶段

- [ ] 运行诊断代码，获取数据流信息
- [ ] 确定输入张量键名（`"img"`, `"inputs"`, `"image"` 等）
- [ ] 确定需要异步处理的 metadata 字段
- [ ] 验证 data_preprocessor 后的数据结构

### Phase 2: 实施阶段

- [ ] 使用通用模板代码
- [ ] 配置正确的键名和字段
- [ ] 实现通用的 device 查找
- [ ] 实现通用的 cast_metadata

### Phase 3: 验证阶段

- [ ] 添加调试输出，验证数据流
- [ ] 运行训练，检查是否有 KeyError
- [ ] 检查 data_time 是否降低
- [ ] 检查训练是否稳定

---

## 📊 不同业务场景示例

### 场景 1: 单目检测模型

**诊断结果**：
```
输入键: "img"
需要处理的字段: ["anno_boxes", "anno_labels"]
```

**配置**：
```python
DEVICE_KEY = "inputs"
TARGET_KEYS = ["anno_boxes", "anno_labels"]
```

### 场景 2: 多模态融合模型

**诊断结果**：
```
输入键: "inputs" (图像), "points" (点云)
需要处理的字段: ["lidar2img", "timestamp"]
```

**配置**：
```python
DEVICE_KEY = "inputs"  # 或 "points"
TARGET_KEYS = ["lidar2img", "timestamp"]
```

### 场景 3: 纯点云模型

**诊断结果**：
```
输入键: "points"
需要处理的字段: ["anno_boxes_3d"]
```

**配置**：
```python
DEVICE_KEY = "points"
TARGET_KEYS = ["anno_boxes_3d"]
```

---

## 🎯 通用化的关键

### 1. 不要硬编码键名

```python
# ❌ 错误：硬编码
device = data_["img"].device

# ✅ 正确：动态查找
device_key = find_device_key(data_)
device = data_[device_key].device
```

### 2. 不要硬编码字段

```python
# ❌ 错误：硬编码字段名 + 假定载体必为 metainfo
value = meta.metainfo['<从别的仓库照抄的字段名>']

# ✅ 正确：配置化 + 两种载体形态统一取字段
fields = getattr(meta, 'metainfo', None)      # mmengine BaseDataElement
if not isinstance(fields, dict):
    fields = meta if isinstance(meta, dict) else None   # 老式裸 dict
for key in TARGET_KEYS:
    if fields is not None and key in fields:
        # 处理该字段
```

### 3. 提供诊断工具

```python
# ✅ 必须：提供诊断代码
def debug_data_flow(data_batch):
    # 打印所有键、类型、结构
    # 帮助用户理解数据流
```

### 4. 提供配置接口

```python
# ✅ 必须：允许用户配置
CONFIG = {
    'device_key': 'inputs',  # 用户根据诊断结果配置
    'target_keys': ['lidar2img', 'timestamp'],  # 以诊断结果为准，此处仅为形态示例
}
```

---

## 📝 通用实施指南总结

### 核心原则

1. **先诊断，后实施** - 必须理解数据流
2. **配置化，不硬编码** - 允许适配不同业务
3. **提供工具，不硬塞代码** - 帮助用户理解
4. **验证优先，不盲目实施** - 确保正确性

### 实施步骤

```
步骤 0: 运行诊断代码 → 理解数据流
步骤 1: 确定 device 键名 → 配置 DEVICE_KEY
步骤 2: 确定目标字段 → 配置 TARGET_KEYS
步骤 3: 使用通用模板 → 快速实施
步骤 4: 添加调试输出 → 验证正确性
步骤 5: 运行训练 → 验证性能
```

### 预期结果

- ✅ 适配任意 mmengine 训练代码
- ✅ 不需要修改核心逻辑
- ✅ 只需要配置键名和字段
- ✅ 快速实施，减少错误

