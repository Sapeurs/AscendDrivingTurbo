# 分布式训练 Loss 反向图断图诊断方法论

> 本文档是 Skill 08「Loss 反向图一致性检测」的 L3 资源层，
> 提供断图问题的完整诊断方法论、典型案例和修复模式。

---

## 一、问题全景

### 1.1 分布式训练中的 HCCL 超时/卡死

分布式训练（DDP/HCCL）中，各 rank 的前向计算产出 loss，反向传播通过
AllReduce 同步梯度。当各 rank 的 loss 反向图不一致时：

```
rank0: loss_map 有 grad_fn → 反向需要 AllReduce(loss_map 的梯度)
rank1: loss_map 无 grad_fn → 反向不参与 loss_map 的梯度同步
→ rank0 的 AllReduce 等待 rank1 → 超时 → 训练卡死
```

### 1.2 断图 vs 其他卡死原因

训练卡死有多种原因，断图只是其中之一：

| 原因 | 特征 | 检测方法 |
|------|------|---------|
| **反向断图** | 各 rank loss 不一致，AllReduce 缺对端 | 本 Skill（loss_graph_check） |
| **通信配置** | HCCL_EXEC_TIMEOUT 过小、网络不通 | 排查 HCCL 环境变量、网络连通性 |
| **OOM** | 某卡显存不足，进程被 kill | 检查日志中的 OutOfMemory |
| **DataLoader 阻塞** | 数据加载慢，rank 间进度不均 | Skill 06 的队列监控日志 |
| **CPU 争抢** | DataLoader/Python 进程抢核 | Skill 01 的 CPU 绑核 |
| **死锁** | 多线程/多进程锁竞争 | 分析进程堆栈（py-spy） |

**排查顺序建议**: 先排除断图（本 Skill）→ 再排查通信配置 → 最后排查数据/CPU 问题。

---

## 二、断图原理详解

### 2.1 PyTorch 自动微分与 grad_fn

PyTorch 的自动微分基于计算图。每个 Tensor 如果 `requires_grad=True` 且经过可微操作，
会自动生成 `grad_fn`（梯度函数节点），构成反向图。

```python
x = torch.randn(3, requires_grad=True)  # 叶子节点
y = x * 2                                 # grad_fn=MulBackward0
z = y.sum()                               # grad_fn=SumBackward0
# z.grad_fn → <SumBackward0>  → 有梯度链
# z.backward() → 梯度沿 z→y→x 回传
```

当 tensor 不经过可微操作，或被 `detach()` / `item()` 截断时，`grad_fn=None`：

```python
x = torch.randn(3, requires_grad=True)
y = x.detach()          # 梯度链截断
z = y.sum()
# z.grad_fn → None  → 无梯度链
# z.backward() → 报错：element 0 of tensors does not require grad
```

### 2.2 DDP 反向传播与 AllReduce

DDP（DistributedDataParallel）在反向传播时，对每个参数的梯度执行 AllReduce：

```
反向传播过程:
  loss.backward()
    → 逐参数计算梯度
    → 对每个参数 grad 执行 AllReduce(grad)  ← 需要所有 rank 参与
    → AllReduce 等待所有 rank 发送梯度
```

**断图导致的问题**:

```
rank0: loss_map → backward → param_map.grad → AllReduce(param_map.grad)
rank1: loss_map 无 grad_fn → 不产生 param_map.grad → 不参与 AllReduce
→ AllReduce 永远等待 → HCCL_EXEC_TIMEOUT → 训练卡死
```

**共享参数时的例外**:

如果 `param_map` 同时被 `loss_map` 和 `loss_cls` 引用，
即使 `loss_map` 断图，`loss_cls` 的反向仍会为 `param_map` 产生梯度，
AllReduce 有对端 → 不会卡死。但业务逻辑仍然不严谨。

### 2.3 mmengine 的 loss 处理链

mmengine 的 `train_step` 调用链：

```
MMDistributedDataParallel.train_step(data)
  ├─ data = self.data_preprocessor(data)       # 数据预处理
  ├─ losses = self._run_forward(data)           # 前向计算，返回 loss dict
  ├─ parsed_losses, log_vars = self.parse_losses(losses)  # 解析 loss
  │   ├─ loss_sum = sum(weight * loss for ...)  # 加权求和
  │   └─ log_vars = {loss_name: val for ...}     # 提取日志值
  ├─ optim_wrapper.update_params(parsed_losses)  # 反向传播
  │   ├─ parsed_losses.backward()                # 反向
  │   └─ optimizer.step()                        # 更新参数
  └─ return log_vars
```

**插入检测的正确位置**: `parse_losses` 之后、`update_params` 之前。
此时 loss dict 已生成，但还未反向。

> **注意**: `parse_losses` 内部会对 loss 做加权求和为单个 `loss_sum`。
> 如果在 `parse_losses` 之后检测，检测的是 `loss_sum` 而非原始 loss dict。
> 建议在 `parse_losses` 调用前、或 `parse_losses` 内部检测原始 loss dict。

---

## 三、典型案例

### 案例 1：数据缺失导致条件分支（最常见）

**场景**: 多任务检测模型，某些样本缺少地图标注。

**问题代码**:

```python
# map_head.py
def loss_by_feat(self, ...):
    if map_targets.numel() == 0:
        # ❌ 返回无梯度链的 zero tensor
        return {"loss_map": torch.zeros(1, device=device)}
    loss_map = F.l1_loss(pred_map, map_targets)
    return {"loss_map": loss_map}
```

**断图表现**:

```
[loss_map]
rank0: mod=map_head rg=True gf=<L1LossBackward> val=0.12345
rank1: mod=map_head rg=True gf=NONE val=0.00000  !!!!!!BROKEN
```

**修复**:

```python
# ✅ 基于 pred 构造 zero loss，保持梯度链
def loss_by_feat(self, ...):
    if map_targets.numel() == 0:
        zero_loss = pred_map.sum() * 0  # pred_map 有梯度链
        return {"loss_map": zero_loss}
    loss_map = F.l1_loss(pred_map, map_targets)
    return {"loss_map": loss_map}
```

### 案例 2：前向跳过 head（FORWARD_NOT_PRODUCED）

**场景**: 车道线检测，某些 batch 无车道线标注。

**问题代码**:

```python
# lane_head.py
def forward(self, ...):
    if lane_labels is None:
        return {}  # ❌ 完全跳过，不产出任何 loss
    loss_lane = F.cross_entropy(pred, lane_labels)
    return {"loss_lane": loss_lane}
```

**断图表现**:

```
[loss_lane]
rank0: mod=lane_head rg=True gf=<CrossEntropyBackward> val=0.05678
rank1: Missing Loss, FORWARD_NOT_PRODUCED in loss_lane !!!!!!BROKEN
```

**修复**:

```python
# ✅ 即使无数据也产出 zero loss
def forward(self, ...):
    if lane_labels is None:
        zero_loss = pred.sum() * 0  # pred 是模型输出
        return {"loss_lane": zero_loss}
    loss_lane = F.cross_entropy(pred, lane_labels)
    return {"loss_lane": loss_lane}
```

### 案例 3：detach 截断梯度链

**场景**: 用户在 loss 计算中误用 detach。

**问题代码**:

```python
# det_head.py
def loss_by_feat(self, ...):
    cls_score = self.cls_head(feat)
    # ❌ detach 截断了梯度链
    cls_score_det = cls_score.detach()
    loss_cls = F.binary_cross_entropy(cls_score_det, labels)
    return {"loss_cls": loss_cls}
```

**断图表现**:

```
[loss_cls]
rank0: mod=det_head rg=True gf=NONE val=0.23456  !!!!!!BROKEN
rank1: mod=det_head rg=True gf=NONE val=0.34567  !!!!!BROKEN
```

> 注意：所有 rank 都 BROKEN，说明是全局问题（detach 影响所有 rank）。

**修复**:

```python
# ✅ 去除不必要的 detach
def loss_by_feat(self, ...):
    cls_score = self.cls_head(feat)
    loss_cls = F.binary_cross_entropy(cls_score, labels)
    return {"loss_cls": loss_cls}
```

### 案例 4：各 rank 走不同计算路径

**场景**: 模型有动态路由，不同 rank 的 batch 触发不同分支。

**问题代码**:

```python
# plan_model.py
def forward(self, ...):
    if traj_type == "rl":
        loss_traj = self.rl_loss(pred, targets)      # grad_fn=RlLossBackward
    elif traj_type == "imitation":
        loss_traj = self.imitation_loss(pred, targets)  # grad_fn=ImitationLossBackward
    else:
        loss_traj = pred.sum() * 0
    return {"loss_traj": loss_traj}
```

**断图表现**:

```
[loss_traj]
rank0: mod=plan_model rg=True gf=<RlLossBackward> val=0.56789
rank1: mod=plan_model rg=True gf=<ImitationLossBackward> val=0.67890
```

> 各 rank gf 类型不同，但都有梯度链。此情况不会被标记为 BROKEN
> （因为 has_none=False），但可能导致梯度同步不一致。

**修复**: 确保各 rank 走相同路径，或确保不同路径的梯度同步行为一致。

---

## 四、loss_module_map 构建方法

### 4.1 手动构建

1. 找到 loss dict 的定义位置（通常在 `loss()` 或 `forward_train()` 中）
2. 逐个 loss_key 追溯其计算代码
3. 取计算代码所在的类/方法名作为 module_name

```bash
# 搜索 loss_key 的计算位置
grep -rn "loss_cls\s*=" <code_path>/models/ --include="*.py"
grep -rn "loss_map\s*=" <code_path>/models/ --include="*.py"
grep -rn "loss_lane\s*=" <code_path>/models/ --include="*.py"
```

### 4.2 自动构建

使用 `templates/loss_module_map_builder.py` 辅助构建：
在训练第一步打印 loss dict 结构，自动提取 loss_key 和归属模块。

---

## 五、诊断决策树

```
训练卡死 / HCCL 超时
    │
    ├─ Step 1: 运行 loss_graph_check 检测
    │   │
    │   ├─ 检测到 BROKEN
    │   │   │
    │   │   ├─ 部分 rank gf=NONE
    │   │   │   └─ 检查 loss 计算中的条件分支
    │   │   │       └─ 修复: zero loss 保持梯度链
    │   │   │
    │   │   ├─ 部分 rank MISSING
    │   │   │   └─ 检查前向是否有条件跳过 head
    │   │   │       └─ 修复: 即使无数据也产出 zero loss
    │   │   │
    │   │   └─ 所有 rank gf=NONE
    │   │       └─ 检查是否有全局 detach / item
    │   │           └─ 修复: 去除 detach
    │   │
    │   └─ 未检测到 BROKEN
    │       │
    │       ├─ 扩大检测范围（更多 step）
    │       │   └─ 仍无 BROKEN
    │       │       └─ 排除断图，排查其他原因
    │       │           ├─ 通信配置 (HCCL_EXEC_TIMEOUT)
    │       │           ├─ 网络连通性
    │       │           ├─ OOM
    │       │           ├─ DataLoader 阻塞 (Skill 06)
    │       │           └─ CPU 争抢 (Skill 01)
    │       │
    │       └─ 新检测到 BROKEN → 回到上面的修复流程
    │
    └─ Step 2: 修复后验证
        ├─ 无 BROKEN 输出 → 修复成功
        ├─ 训练不再卡死 → 问题解决
        └─ 仍有问题 → 联合 Skill 06 深入诊断
```

---

## 六、zero loss 的正确模式

### 6.1 为什么 torch.zeros 不行

```python
# torch.zeros 不经过任何可微操作，grad_fn=None
zero = torch.zeros(1, device=device)
# zero.grad_fn → None
# zero.backward() → 报错
```

### 6.2 正确的 zero loss 模式

**模式 1: 基于模型输出（推荐）**

```python
# pred 是模型前向输出，有梯度链
zero_loss = pred.sum() * 0
# zero_loss.grad_fn → <MulBackward0>  ← 有梯度链
# zero_loss.backward() → 梯度回传到 pred 的参数（值为 0）
```

**模式 2: 基于模型参数**

```python
# 适用于无前向输出的场景（如 head 完全跳过）
zero_loss = sum(p.sum() for p in self.parameters()) * 0
# zero_loss.grad_fn → <MulBackward0>  ← 有梯度链
```

**模式 3: 基于前向特征**

```python
# feat 是 backbone 输出的特征
zero_loss = feat.mean() * 0
# zero_loss.grad_fn → <MulBackward0>  ← 有梯度链
```

### 6.3 验证 zero loss 是否有效

```python
# 在修复后验证
loss_dict = model(batch)
for key, val in loss_dict.items():
    if isinstance(val, torch.Tensor):
        print(f"{key}: grad_fn={val.grad_fn}, requires_grad={val.requires_grad}")
        # 预期: grad_fn 不为 None, requires_grad=True
```
