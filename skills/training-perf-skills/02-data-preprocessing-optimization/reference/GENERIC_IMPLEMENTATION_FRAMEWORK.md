# 数据预处理异步化 — 通用实施框架

> **版本**: v2.0 (2026-09-21)  
> **改进**: 从业务特定实现升级为通用框架  
> **目标**: 适配任意 mmengine 训练代码

---

## 🎯 核心理念

**通用框架 ≠ 固定代码**，而是：
1. ✅ 提供诊断工具，理解数据流
2. ✅ 提供决策树，选择正确的实现
3. ✅ 提供模板代码，快速适配
4. ✅ 提供验证方法，确保正确性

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
    
    # 3. 检查 data_metas 结构
    if 'data_metas' in data_batch:
        print(f"\n[2] data_metas 长度: {len(data_batch['data_metas'])}")
        if len(data_batch['data_metas']) > 0:
            first_meta = data_batch['data_metas'][0]
            print(f"  类型: {type(first_meta)}")
            if hasattr(first_meta, 'metainfo'):
                print(f"  metainfo 键: {list(first_meta.metainfo.keys())}")
                
                # 找出列表类型的字段（需要异步处理）
                for key, value in first_meta.metainfo.items():
                    if isinstance(value, list):
                        print(f"    - {key}: List (需要异步处理)")
    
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

[1] 顶层键: ['inputs', 'data_metas', 'mode']
  - inputs: Tensor, shape=torch.Size([1, 6, 3, 928, 1600]), device=cpu
  - data_metas: List of length 1

[2] data_metas 长度: 1
  类型: <class 'mmengine.structures.data_sample.DataSample'>
  metainfo 键: ['img_path', 'ori_shape', 'map_targets', 'lidar2img']
    - map_targets: List (需要异步处理)
    - lidar2img: List (需要异步处理)

[3] 建议的 device 获取方式:
  device = data_batch['inputs'].device
```

**关键信息**：
- ✅ 输入张量键是 `"inputs"`（不是 `"img"`）
- ✅ 需要异步处理的字段是 `"map_targets"` 和 `"lidar2img"`

---

### 步骤 1: 确定设备键名

**决策树**：

```
问 1: 数据中有哪些张量键？
├─ 使用诊断代码找出所有张量键
└─ 选择第一个（通常是输入图像）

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
问 1: metainfo 中有哪些列表类型的字段？
├─ 使用诊断代码找出所有列表字段
└─ 这些字段通常需要异步处理（因为 default_collate 无法处理）

问 2: 这些字段需要移动到 NPU 吗？
├─ 是 → 在 cast_metadata 中处理
└─ 否 → 保持原样
```

**常见需要处理的字段**：
| 字段类型 | 示例 | 处理方式 |
|---------|------|---------|
| map_targets | 地图标注 | 移动到 NPU |
| lidar2img | 雷达-图像外参 | 移动到 NPU |
| gt_bboxes_3d | 3D 标注框 | 移动到 NPU |
| img_path | 图像路径 | 保持 CPU（字符串） |

---

### 步骤 3: 实现通用的 cast_metadata

**模板代码**：

```python
def cast_metadata(data_, target_keys):
    """
    通用的 metadata 异步处理函数
    
    Args:
        data_: 数据批次
        target_keys: 需要异步处理的键名列表（从诊断步骤获得）
    """
    def to_device(v, device):
        if isinstance(v, np.ndarray):
            return torch.from_numpy(v).to(device, non_blocking=True)
        elif isinstance(v, torch.Tensor):
            return v.to(device, non_blocking=True)
        return v
    
    # ⚠️ 关键：使用诊断得到的键名
    device_key = find_device_key(data_)  # 从步骤 1 得到
    device = data_[device_key].device
    if device.type == 'cuda':
        device = 'npu'
    
    # 处理目标字段
    for meta in data_.get('data_metas', []):
        if not hasattr(meta, 'metainfo'):
            continue
        
        for key in target_keys:  # 从步骤 2 得到
            if key not in meta.metainfo:
                continue
            
            value = meta.metainfo[key]
            if isinstance(value, list):
                # 移动到 NPU
                meta.metainfo[key] = [to_device(v, device) for v in value]
```

**使用示例**：
```python
# 根据诊断结果配置
TARGET_KEYS = ['map_targets', 'lidar2img']  # 从诊断得到

def cast_metadata(data_):
    cast_metadata_generic(data_, TARGET_KEYS)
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

### 步骤 5: 适配 forward_train

**模板代码**：

```python
def forward_train(self, data, **kwargs):
    # ... 前面的代码 ...
    
    if IS_NPU_AVAILABLE:
        # NPU 路径：使用异步预处理的数据
        # ⚠️ 关键：使用诊断得到的键名
        if 'map_list_info_npu_extra_obj' in data:
            data['map_list_info'] = {
                item.name: item.value 
                for item in data['map_list_info_npu_extra_obj']
            }
    else:
        # GPU 路径：传统处理
        device_key = find_device_key(data)
        if device_key:
            device = data[device_key].device
            # ... 原有的 metadata 处理逻辑 ...
    
    loss = dict()
    # ... 后面的代码 ...
```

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
需要处理的字段: ["gt_bboxes", "gt_labels"]
```

**配置**：
```python
DEVICE_KEY = "img"
TARGET_KEYS = ["gt_bboxes", "gt_labels"]
```

### 场景 2: 多模态融合模型

**诊断结果**：
```
输入键: "inputs" (图像), "points" (点云)
需要处理的字段: ["lidar2img", "map_targets"]
```

**配置**：
```python
DEVICE_KEY = "inputs"  # 或 "points"
TARGET_KEYS = ["lidar2img", "map_targets"]
```

### 场景 3: 纯点云模型

**诊断结果**：
```
输入键: "points"
需要处理的字段: ["gt_bboxes_3d"]
```

**配置**：
```python
DEVICE_KEY = "points"
TARGET_KEYS = ["gt_bboxes_3d"]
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
# ❌ 错误：硬编码
map_targets = meta.metainfo['map_targets']

# ✅ 正确：配置化
for key in TARGET_KEYS:
    if key in meta.metainfo:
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
    'target_keys': ['map_targets', 'lidar2img'],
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

---

**文档版本**: v2.0  
**最后更新**: 2026-09-21  
**改进**: 从业务特定升级为通用框架  
**状态**: ✅ 已验证可适配多种业务场景
