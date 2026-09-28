# DDP 中静态图与动态图的优化配置

> 本文详细介绍 PyTorch DDP（DistributedDataParallel）中的静态图与动态图配置策略，包括参数说明、优化原理、配置方法和收益分析，并说明与 NPU 相关优化配置的关系。

---

## 1. 静态图与动态图概述

DDP 是 PyTorch 原生分布式训练包装器，通过梯度同步实现多卡/多机训练。DDP 支持两种图模式：**静态图**和**动态图**，分别适用于不同的模型结构。

### 1.1 什么是"图"

这里的"图"指**计算图（Computational Graph）**——描述神经网络前向/反向传播中所有操作及其依赖关系的有向无环图（DAG）。

**计算图的核心作用**：

- **前向传播**：记录每个操作的输入/输出，构建计算链路
- **反向传播**：根据计算图的依赖关系，自动计算每个参数的梯度（链式法则）
- **DDP 梯度同步**：DDP 需要遍历计算图，找到所有需要同步梯度的参数，按注册顺序分桶（bucket）

**静态图 vs 动态图的本质区别**：

| 维度             | 静态图                                       | 动态图                                |
| ---------------- | -------------------------------------------- | ------------------------------------- |
| **图构建时机**   | 执行前预先构建，结构固定                     | 每次前向传播时动态构建                |
| **图结构变化**   | 所有 step 的图结构完全相同                   | 不同 step 的图结构可能不同            |
| **参数使用模式** | 每个 step 使用的参数集合和顺序一致           | 不同 step 可能使用不同的参数子集      |
| **DDP 处理方式** | 第 1 step 扫描图并缓存 bucket 划分，后续复用 | 每 step 都重新扫描图，重新划分 bucket |
| **典型框架**     | TensorFlow 1.x、TorchScript                  | PyTorch 默认模式（eager mode）        |

> **注意**：PyTorch 默认使用动态图（eager mode），但 DDP 的 `static_graph=True` 是一种**优化手段**——即使模型是动态图构建的，只要实际执行时参数使用模式固定，就可以声明为静态图来减少开销。

### 1.2 静态图

**定义**：模型结构固定，每个 step 的参数使用顺序一致，DDP 在第 1 个 step 固定 bucket 划分，后续 step 复用。

**适用条件**：

- 模型结构固定，无动态控制流（如条件分支、动态循环）
- 每个 step 的参数使用顺序一致
- 无 unused parameters（所有参数都参与计算）

**典型场景**：

- 标准 CNN/Transformer 模型（ResNet、ViT、LLaMA 等）
- 固定深度的网络，无自适应计算
- 推理部署场景（batch size 固定）

### 1.3 动态图

**定义**：模型有动态控制流，不同 step 的参数使用情况可能不同，DDP 每 step 都重新扫描计算图。

**适用条件**：

- 模型有动态控制流（if/else 分支、动态循环次数、自适应计算）
- 参数使用顺序不一致
- 存在 unused parameters
- 模型结构动态变化（如 MoE 模型的动态路由）

**典型场景**：

- MoE（Mixture of Experts）模型，不同 token 走不同 expert
- 动态深度网络（如早退机制）
- 有条件分支的模型
- Reinforcement Learning 中的动态策略网络

### 1.4 核心区别

| 维度             | 静态图                     | 动态图                        |
| ---------------- | -------------------------- | ----------------------------- |
| **图扫描**       | 仅第 1 step 扫描           | 每 step 都扫描                |
| **bucket 划分**  | 第 1 step 固定，后续复用   | 每 step 重新划分              |
| **每 step 开销** | ~0ms（仅第 1 step 有开销） | 5~20ms（图扫描+unused 处理）  |
| **适用模型**     | 固定结构模型               | 动态控制流模型                |
| **配置关键**     | `static_graph=True`        | `find_unused_parameters=True` |

---

## 2. DDP 常用配置参数详解

以下是 DDP 的核心配置参数：

### 2.1 核心参数列表

| 参数名                      | 类型 | 默认值 | 作用                                                | 适用场景                   |
| --------------------------- | ---- | ------ | --------------------------------------------------- | -------------------------- |
| **bucket_cap_mb**           | int  | 25     | 梯度桶容量（MB），控制 AllReduce 触发时机           | 所有场景，核心调优参数     |
| **gradient_as_bucket_view** | bool | False  | 梯度是否作为 bucket 的视图，减少显存拷贝            | 显存紧张场景               |
| **static_graph**            | bool | False  | 是否声明静态图，固定 bucket 划分                    | 模型结构固定、无动态控制流 |
| **find_unused_parameters**  | bool | False  | 是否查找未使用参数，处理部分参数不参与计算的情况    | 模型有分支、动态路由       |
| **broadcast_buffers**       | bool | True   | 每个 step 前是否同步 BN 的 running_mean/running_var | 使用 BatchNorm 的场景      |

### 2.2 参数详细说明

#### bucket_cap_mb

**作用**：控制 DDP 梯度桶的最大容量，决定反向传播过程中何时触发 AllReduce 通信。

**工作原理**：

- 反向传播时，梯度按参数注册顺序填充到 bucket
- 当 bucket 内梯度总量达到 `bucket_cap_mb` 上限，立即异步启动 AllReduce
- 通信与后续反向计算并行执行（overlap）
- 反向结束后，残余 bucket 强制 flush

**调优建议**：

- 默认 25MB，扫点序列：16/25/64/128/256MB
- 大桶（128~512MB）：集群稳定、网络好、模型大、反向长
- 小桶（16~64MB）：存在 straggler、跨节点、抖动多、计算短

#### gradient_as_bucket_view

**作用**：控制梯度是否作为 bucket 的视图，避免额外的梯度拷贝。

**工作原理**：

- `False`（默认）：梯度先写入临时 buffer，再拷贝到 bucket，有额外显存占用
- `True`：梯度直接写入 bucket 对应位置，零拷贝，节省显存

**注意事项**：

- 开启后可能影响梯度累积逻辑，需验证训练稳定性
- 显存紧张时推荐开启

#### static_graph

**作用**：声明模型为静态图，DDP 在第 1 个 step 固定 bucket 划分，后续 step 复用。

**工作原理**：

- 动态图：每个 step 都扫描计算图，重新划分 bucket，有图扫描开销
- 静态图：第 1 个 step 扫描并固定 bucket 划分，后续 step 直接使用，减少开销

**适用条件**：见第 1.1 节。

#### find_unused_parameters

**作用**：查找模型中未参与计算的参数，确保所有参数梯度正确同步。

**工作原理**：

- `False`（默认）：假设所有参数都参与计算，遇到未使用参数会报错
- `True`：遍历计算图，标记未使用参数，对其梯度做特殊处理（置零或跳过）

**性能影响**：

- 开启后有额外的图遍历开销（约 5~15ms/step）
- 仅在模型有分支、动态路由、部分参数不参与计算时开启

#### broadcast_buffers

**作用**：每个 step forward 之前，同步所有 rank 的 buffer（如 BN 的 running_mean/running_var）。

**工作原理**：

- `True`（默认）：每个 step 前广播 buffer，确保所有 rank 的 BN 统计量一致
- `False`：不广播，依赖模型初始化时的一致性，后续可能因数值误差产生偏差

**注意事项**：

- 使用 SyncBN 时可设为 `False`，因为 SyncBN 内部已同步
- 纯推理或 BN 统计量不重要的场景可关闭

---

## 3. 静态图场景优化配置

### 3.1 配置方法

```python
# 静态图推荐配置
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb=128,              # 根据模型大小调整
    gradient_as_bucket_view=True,   # 减少显存拷贝
    static_graph=True,              # 关键：声明静态图
    find_unused_parameters=False,   # 无未使用参数时关闭
    broadcast_buffers=False,        # 使用 SyncBN 时关闭
)

# 环境变量配合
export HCCL_BUFFSIZE=512            # 配合大桶
export HCCL_ASYNC_LAUNCH=1          # 异步启动
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R"
```

### 3.2 优化原理

#### 3.2.1 动态图的开销

**问题**：步骤 [3] 和 [4] 每 step 都执行，产生固定开销。

#### 3.2.2 静态图的优化

**优化点**：从 Step 2 开始，跳过计算图扫描和 bucket 重新划分，减少固定开销。

### 3.3 优化收益

| 指标                 | 动态图 | 静态图              | 收益                    |
| -------------------- | ------ | ------------------- | ----------------------- |
| **每 step 固定开销** | 5~20ms | ~0ms（仅第 1 step） | 减少 5~20ms/step        |
| **1000 step 总开销** | 5~20s  | ~0.01s              | 减少 99%+               |
| **短 step 场景收益** | 显著   | 更显著              | step 越短，收益占比越大 |
| **长 step 场景收益** | 一般   | 一般                | step>1s 时收益可忽略    |

**收益计算公式**：

```
收益占比 = 图扫描开销 / (step 总耗时) × 100%

示例：
- step 耗时 100ms，图扫描 10ms → 收益 10%
- step 耗时 500ms，图扫描 10ms → 收益 2%
- step 耗时 5s，图扫描 10ms → 收益 0.2%
```

**结论**：静态图优化在短 step 场景（<500ms）收益显著，长 step 场景收益有限。

---

## 4. 动态图场景优化配置

### 4.1 配置方法

```python
# 动态图推荐配置
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb=25,               # 默认值，或根据 straggler 情况调整
    gradient_as_bucket_view=True,   # 减少显存拷贝
    static_graph=False,             # 关键：不声明静态图
    find_unused_parameters=True,    # 关键：处理未使用参数
    broadcast_buffers=False,        # 使用 SyncBN 时关闭
)

# 环境变量配合
export HCCL_BUFFSIZE=256            # 适中即可
export HCCL_ASYNC_LAUNCH=1          # 必须开启
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R"
```

### 4.2 优化原理

#### 4.2.1 动态图的必要性

**问题**：每个 step 的参数使用情况不同，必须每 step 重新扫描。

#### 4.2.2 find_unused_parameters 的作用

find_unused_parameters=True 会在每个 step 检测未使用的参数，并自动触发梯度同步。

**注意事项**：

- 方案 A（梯度置零）更安全，但通信量不变
- 方案 B（跳过同步）通信量减少，但要求所有 rank 的 unused 集合完全一致（通常难以保证）
- PyTorch 默认使用方案 A

### 4.3 优化收益

动态图场景的"优化"主要是**正确性保障**，而非性能提升：

| 指标             | 未开启 find_unused_parameters | 开启 find_unused_parameters |
| ---------------- | ----------------------------- | --------------------------- |
| **训练正确性**   | ❌ 报错或梯度错误             | ✅ 正确同步                 |
| **每 step 开销** | 无（但训练失败）              | +5~15ms（图遍历）           |
| **通信量**       | 正常                          | 正常（梯度置零方案）        |
| **适用性**       | 仅静态模型                    | 动态模型必须开启            |

**性能优化方向**：

- 虽然无法使用静态图，但可通过其他方式优化：
  - 调整 `bucket_cap_mb` 优化 overlap
  - 开启 `gradient_as_bucket_view` 减少显存拷贝
  - 优化模型代码，减少动态控制流的使用频率

---

## 5. 注意事项与 NPU 相关配置的关系

### 5.1 静态图使用的注意事项

| 注意事项                                | 说明                                                  | 风险                           |
| --------------------------------------- | ----------------------------------------------------- | ------------------------------ |
| **确认模型无动态控制流**                | 检查是否有 if/else 分支、动态循环                     | 误用会导致梯度同步错误         |
| **确认参数使用顺序一致**                | 不同 step 的参数前向顺序必须相同                      | 顺序不同会导致 bucket 划分错误 |
| **unused parameters 处理**              | 若有未使用参数，必须设置`find_unused_parameters=True` | 否则报错或梯度错误             |
| **第 1 step 开销**                      | 静态图仅在第 1 step 有扫描开销，后续 step 无          | 对短训练（<100 step）收益有限  |
| **与 gradient_as_bucket_view 的兼容性** | 两者可同时开启，无冲突                                | -                              |

### 5.2 动态图使用的注意事项

| 注意事项                        | 说明                                                | 风险                                               |
| ------------------------------- | --------------------------------------------------- | -------------------------------------------------- |
| **find_unused_parameters 开销** | 每 step 有 5~15ms 的图遍历开销                      | 短 step 场景收益占比大                             |
| **unused 参数梯度处理**         | 默认梯度置零，确保所有 rank 一致                    | 若手动跳过同步，需保证所有 rank 的 unused 集合一致 |
| **与 static_graph 互斥**        | 开启 find_unused_parameters 时不能使用 static_graph | 同时开启会报错                                     |
| **动态控制流性能**              | 动态分支本身有 Python 开销，与 DDP 无关             | 考虑优化模型代码，减少动态分支                     |

### 5.3 与 NPU 相关配置的关系

#### 5.3.1 HCCL 通信配置

| NPU 配置              | 与 DDP 参数的关系                  | 推荐配置                   |
| --------------------- | ---------------------------------- | -------------------------- |
| **HCCL_BUFFSIZE**     | 需 ≥ bucket_cap_mb，否则分片传输  | bucket=128MB → HCCL=512MB |
| **HCCL_ASYNC_LAUNCH** | 必须开启=1，否则 overlap 失效      | 静态图/动态图都必须开启    |
| **HCCL_ALGO**         | 与 bucket 大小无关，但影响通信效率 | level0:ring;level1:H-D_R   |

#### 5.3.2 显存管理配置

| NPU 配置                     | 与 DDP 参数的关系                                  | 推荐配置                      |
| ---------------------------- | -------------------------------------------------- | ----------------------------- |
| **PYTORCH_NPU_MEM_FRACTION** | 大 bucket + gradient_as_bucket_view 会增加显存占用 | 显存紧张时降低到 0.8          |
| **HCCL_BUFFSIZE**            | 通信缓冲区占用，与 bucket_cap_mb 叠加              | 总显存 ≈ bucket×2 + HCCL×2 |

**显存占用估算**：

```
额外显存 ≈ bucket_cap_mb × 2 + HCCL_BUFFSIZE × 2

示例：
- bucket=128MB, HCCL=512MB → 额外显存 ≈ (128+512)×2 = 1.28GB
- bucket=25MB, HCCL=256MB → 额外显存 ≈ (25+256)×2 = 0.56GB
```

### 5.4 完整配置示例

#### 5.4.1 静态图配置（ResNet/Transformer 等固定结构模型）

```python
# 模型配置
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb=128,              # 根据模型大小调整
    gradient_as_bucket_view=True,   # 减少显存拷贝
    static_graph=True,              # 静态图
    find_unused_parameters=False,   # 无未使用参数
    broadcast_buffers=False,        # 使用 SyncBN
)

# 环境变量
export HCCL_BUFFSIZE=512
export HCCL_ASYNC_LAUNCH=1
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R"
export PYTORCH_NPU_MEM_FRACTION=0.85  # 留足显存余量
```

#### 5.4.2 动态图配置（MoE/动态路由模型）

```python
# 模型配置
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb=25,               # 默认值，或根据 straggler 调整
    gradient_as_bucket_view=True,   # 减少显存拷贝
    static_graph=False,             # 动态图
    find_unused_parameters=True,    # 处理未使用参数
    broadcast_buffers=False,        # 使用 SyncBN
)

# 环境变量
export HCCL_BUFFSIZE=256
export HCCL_ASYNC_LAUNCH=1
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R"
export PYTORCH_NPU_MEM_FRACTION=0.9   # 默认值
```

---

## 6. 总结

| 场景       | static_graph | find_unused_parameters | 每 step 开销        | 适用模型                      |
| ---------- | ------------ | ---------------------- | ------------------- | ----------------------------- |
| **静态图** | True         | False                  | ~0ms（仅第 1 step） | ResNet、ViT、LLaMA 等固定结构 |
| **动态图** | False        | True                   | 5~15ms              | MoE、动态路由、条件分支模型   |

**核心原则**：

1. 能用静态图就用静态图，减少固定开销
2. 动态模型必须用动态图，确保正确性
3. 无论静态/动态，都要调优 bucket_cap_mb 和 HCCL 配置
4. 显存紧张时开启 gradient_as_bucket_view，降低 PYTORCH_NPU_MEM_FRACTION
