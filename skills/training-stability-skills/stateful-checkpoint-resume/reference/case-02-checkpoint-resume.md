# 案例02：多任务模型长稳训练机制——断点续训（原始材料摘要）

> 来源: 案例总结（已脱敏）
> 技术能力: AI Infra 工程 / 作战地图 L2: 稳定性提升

## 1 背景

断点续训是保障长周期稳定训练的核心机制。其核心功能在于：当训练任务从
任意中断点恢复时，不仅模型参数能够恢复到精确的保存状态，更能保证整个
训练"上下文"的完全一致性，使得恢复后的训练过程在数学期望上与未中断
情况下的训练过程**严格等价**。然而，在复杂的多任务训练场景下，传统的
断点续训方案难以满足训练上下文完整一致的需求。

## 2 核心问题

传统断点续训机制只关注了三个核心状态：

| 状态 | 载体 |
|------|------|
| 模型参数 | `model.state_dict()` |
| 训练元信息 | `message_hub`（通常包含学习率、迭代次数等） |
| 优化器状态 | `optimizer.state_dict()` |

方案对于单一、确定性数据流（如固定顺序的数据集），该方案能保证训练的
一致性。但对于多任务训练，数据加载环节引入了多种复杂性和不确定性：

- **随机性**: DataLoader 使用 RandomSampler 或基于 DistributedSampler 的
  随机采样，其随机种子状态在中断后丢失，恢复时重新初始化，导致后续看到的
  数据顺序与中断前预设的序列不同。
- **状态性迭代器**: DataLoader 本质是一个迭代器。中断时，其内部迭代状态
  （如当前批次的索引、worker 进程的预取状态）被销毁。恢复时，迭代器重新
  从数据集起点或某个分片起点开始，但无法精确回到中断时"下一个待处理样本"
  的位置。
- **多任务数据混合**: 21 个子任务的数据以动态比例策略进行混合采样
  （例如，通过 BatchSampler、自定义 sampler 实现）。这个混合采样器本身的
  状态（如各任务被采样的轮次、优先级权重衰减等）是训练逻辑的重要组成部分，
  若不保存，恢复后其内部状态重置，会破坏既定的数据混合分布。

**后果**: 这导致恢复后的训练，虽然模型参数和优化器动量是连续的，但用于
训练的数据序列与原本应走的路径发生了偏离。这种偏离导致断点续训后与中断前
模型读取的训练数据不一致，损害 Loss 曲线的连续性，最终可能影响模型性能的
收敛上限和可复现性。这是一种**"隐蔽"的不一致**，因为模型参数看似连续，
但训练数据已悄然改变。

## 3 多任务并行化执行流程

时间轴示意图（展示 n 个任务的高效重叠）：

```
------------------------------------------------------------------------------------------->
任务 1: [DataLoad] -> [H2D] -----------> [Forward] -> [Backward]
任务 2:              [DataLoad] -> [H2D] -----------> [Forward] -> [Backward]
任务 3:                    [DataLoad] -> [H2D] -----------> [Forward] -> [Backward]
...
任务 k:                                              [DataLoad] -> [H2D] -> [Forward] -> [Backward]
...
任务 n:                                                                            [DataLoad] -> ...
```

图例说明：
- `[DataLoad]`: 数据加载与预处理（CPU）
- `[H2D]`: 主机到设备数据传输（Stream_T）
- `[Forward]`/`[Backward]`: 前向/反向计算（Stream_C）
- 水平方向：时间推进方向；垂直方向：不同任务的并行执行
- 重叠区域：硬件资源（CPU/PCIe/NPU）同时被多个任务利用

## 4 解决方案

将 DataLoader 也视为一个有状态对象，并将其状态与模型、优化器一同纳入
检查点的生命周期管理。

### 修改点一：从 DataLoader 到 StatefulDataLoader 的升级

```python
# 修改前:
data_loader = DataLoader(...)

# 修改后:
from torchdata.stateful_dataloader import StatefulDataLoader
data_loader = StatefulDataLoader(...)
```

**原理**: 标准的 PyTorch DataLoader 自身不提供获取或设置其内部迭代状态的
标准接口。StatefulDataLoader 继承了标准 DataLoader，并额外暴露了两个关键方法：

- `train_dataloader.state_dict()`：序列化并返回数据加载器的当前状态。包括：
  - 采样器状态：对于 RandomSampler，可能是当前随机数生成器的状态；对于
    分布式采样器，是当前的 epoch 和迭代索引；对于复杂的 BatchSampler，
    是其内部所有的采样逻辑状态。
  - 批采样器状态：使用了 batch_sampler，保存其当前状态。
  - 迭代器状态：主进程中的迭代进度（下一个批次索引）。
  - （可选）Worker 进程状态：在 `num_workers > 0` 时，需要更复杂的机制
    来持久化每个 worker 子进程的数据预取队列和随机状态。当前聚焦于
    sampler/batch_sampler 层面的状态。
- `train_dataloader.load_state_dict(state_dict)`：接受一个状态字典，并
  精确地将数据加载器恢复到保存时的内部状态。

**意义**: 将 DataLoader 升级为 StatefulDataLoader：使模型能够记住数据加载器
的当前状态，从而记录每次迭代中下一步待读取的数据。

### 修改点二：在检查点保存时集成数据加载器状态

**修改前**: 检查点字典仅包含 state_dict, message_hub 等。

**修改后**: 新增 dataloader 状态：

```python
if pickle.dumps(resumed_dataset_meta) != pickle.dumps(dataset_meta):
    self.logger.warning(
        'The dataset metainfo from the resumed checkpoint is '
        'different from the current training dataset, please '
        'check the correctness of the checkpoint or the training '
        'dataset.'
    )
self.message_hub.load_state_dict(checkpoint['message_hub'])
# resume dataloader
if 'train_dataloader' in checkpoint:
    self.train_dataloader.load_state_dict(checkpoint["train_dataloader"])
    start_iter = checkpoint['train_dataloader']['snapshot']['main_snapshot']['sampler_iter_yielded']
    self.train_dataloader.batch_sampler.resume(start_iter)
# resume optimizer
if 'optimizer' in checkpoint and resume_optimizer:
    self.optim_wrapper = self.build_optim_wrapper(self.optim_wrapper)
    self.optim_wrapper.load_state_dict(checkpoint['optimizer'])
```

**原理**: 在保存检查点的逻辑中，不再只保存模型和优化器，而是主动查询
`train_dataloader` 是否具备状态化能力。如果具备，则将返回的状态字典作为
一个独立键值存入总检查点。

**意义**: 在检查点保存时添加数据加载器状态：确保每个保存的检查点成为
一个完整的训练上下文快照，不仅保存模型的当前参数状态，同时也保存数据的
当前读取位置及相关采样规则。

### 修改点三：在断点恢复时重构完整的训练上下文

**修改前**: 恢复时仅加载模型、信息枢纽和优化器。

**修改后**: 恢复逻辑新增数据加载状态：

```python
if 'train_dataloader' in checkpoint:
    self.train_dataloader.load_state_dict(checkpoint["train_dataloader"])
    start_iter = checkpoint['train_dataloader']['snapshot']['main_snapshot']['sampler_iter_yielded']
    self.train_dataloader.batch_sampler.resume(start_iter)
```

**原理**（两层恢复）:
- **条件加载**: 检查检查点中是否存在保存的数据加载器状态，确保兼容不
  包含此状态的检查点。
- **状态恢复（load_state_dict）**: 框架行为，将保存的状态字典回填，恢复
  数据加载器所有可序列化的内部状态（采样器随机状态、迭代索引等）。
- **显式迭代对齐（resume(start_iter)）**: 业务逻辑的主动对齐。从状态字典
  中精确解析出已产生的迭代次数，显式设置给 `batch_sampler.resume()` 方法。
  在复杂的多任务采样器中，batch_sampler 维护着 21 个子任务各自的采样进度、
  权重等复杂状态；resume 方法接收迭代索引后重新计算和同步其所有内部子状态，
  确保恢复后第一个批次正是 21 个任务按照既定混合策略下应该产生的下一个批次。
  这比单纯依赖采样器自身恢复状态更加健壮和可控。

**Worker 状态难题的实用策略**: 在 `num_workers > 0` 时，完全恢复每个
Python worker 进程的内部状态异常困难。更实用的策略是：恢复时通过
`resume(start_iter)` 将数据加载器的逻辑迭代点前移到中断位置，然后丢弃在
重新初始化 workers 时预取的前几个批次。虽然会浪费少量计算，但保证了数据
序列的绝对正确性。`start_iter` 参数为实施此类策略提供了关键锚点。

**意义**: 确保训练恢复后，数据加载器不是"重新开始"或"随机开始"，而是精确地
从中断的那一刻继续"流式产出"数据。对于多任务模型，在断点恢复时重建完整的
训练上下文：确保训练恢复后，数据加载器不会重新开始或随机初始化，而是从
中断点精确继续，保持数据输出的连续性与一致性。

### 修改点四：新增异常捕获逻辑

**修改前**:
```python
args = parse_args(sys.argv)
main(args)
```

**修改后**: 增加异常捕获机制，异常场景下使平台能够及时发现任务异常：
```python
try:
    args = parse_args(sys.argv)
    main(args)
except OSError as e:
    print(f">>>OSError Occur:{e}")
    traceback.print_exc()
    os.exit(1)
except Exception as e:
    print(f">>>Exception Occur:{e}")
    traceback.print_exc()
    os.exit(2)
```

**意义**: 针对训练作业异常场景直接退出的问题，在模型训练入口处新增
try-catch 异常捕获，使得模型训练异常时能向平台抛出异常，让平台及时捕获
异常重新拉起训练。

## 总结

长稳训练改进方案通过优化实现以下几项突破：
1. **维持数据遍历的一致性**：保证恢复后的数据序列是中断前的严格接续；
2. **无缝对接 message_hub 迭代计数**：在数据加载器迭代状态恢复后，使每个
   数据批次与迭代计数器（iter）重新一一对应，确保损失记录、验证触发、学习率
   调度等基于迭代的逻辑无缝衔接，训练曲线平滑无错位；
3. **提升容错与资源利用率**：结合集群管理工具，支持节点故障后自动重调度，
   并基于含完整数据状态的最新检查点快速恢复，大幅减少长时训练中断的资源
   浪费与时间损失。

（结合生产验证效果：断点续训精度与中断前偏差 <0.1%，恢复时间由最长
8 小时缩短至 30 分钟。）
