# 数据预处理优化 — 修改指导（通用版）

本文档提供按"文件角色"组织的修改步骤与验证方法。
**所有键名、类名、路径均为占位符**——目标仓库中的实际落点由扫描/诊断步骤确定，
禁止照抄任何业务仓库的具体名称。

---

## 一、修改概览

| 序号 | 文件角色 | 改动类型 | 改动量 |
|------|---------|---------|--------|
| 1 | 模型主文件（BaseModel 派生所在） | 新增 `PassthroughDataPreprocessor` 注册 | ~10 行 |
| 2 | 训练配置文件（model dict 所在） | 配置 `data_preprocessor` | ~5 行 |
| 3 | 训练循环文件（TrainLoop 派生所在） | 新增 async 预取 + 双缓冲循环 | ~60 行 |
| 4 | 模型主文件训练入口 | 消费预取元数据（保留原路径 fallback） | ~10 行 |

**定位方法（按角色找文件，不背路径）**：

```bash
# 角色 1/4：模型主文件与训练入口（入口名 mmengine 约定为 forward_train，
# 也可能是直接重写的 loss/forward）
grep -rn "def forward_train\|def loss\|def forward\|@MODELS.register_module" <code_path> --include="*.py"

# 角色 2：训练配置
grep -rn "model\s*=\s*dict\|data_preprocessor" <config_dir> --include="*.py"

# 角色 3：训练循环
grep -rn "class.*TrainLoop\|def.*run_epoch" <code_path> --include="*.py"

# 需前移的元数据搬运段（决定键名）：在训练入口里找"逐条 to(device)"逻辑
# （metainfo[ 仅 mmengine BaseDataElement 形态会命中；老式 list[dict] 元数据
#   无此属性，以 .to(device) 模式定位为准）
grep -rn "\.to(device)\|to_device\|metainfo\[" <模型主文件>
```

> 若目标仓库中上述改动点已存在但被注释（历史尝试残留），优先**审视后激活**而非
> 重写——但必须逐条对照 SKILL.md §11.4 七条铁律检查旧注释代码的语义
> （尤其 non_blocking、device 键名、容器类型）。

---

## 二、逐角色修改步骤

### 步骤 1：注册 PassthroughDataPreprocessor

**位置**：模型主文件模块级、`NPU_AVAILABLE` 定义之后。

```python
if NPU_AVAILABLE:
    @MODELS.register_module()
    class PassthroughDataPreprocessor(nn.Module):
        """NPU 专用空操作 DataPreprocessor。

        替换 mmengine 默认 BaseDataPreprocessor，使其不在主线程做 H2D；
        实际 H2D 由训练循环的异步预取线程完成。
        """
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data  # type: ignore
```

**检查点**：
- `Union`/`nn`/`MODELS` 等 import 齐全，注册后 `python -m py_compile` 通过；
- 仅 NPU 条件块内注册，GPU 行为不变；
- **副作用检查**（启用前必做）：该透传对 val/test 同样生效——确认验证不会在
  验证窗口外被触发，或 val 路径保留默认预处理器。

### 步骤 2：配置 data_preprocessor

**位置**：训练配置文件，model dict 之前。

```python
if NPU_AVAILABLE:
    data_preprocessor_ = dict(type="PassthroughDataPreprocessor")
else:
    data_preprocessor_ = None

model = dict(
    ...,
    data_preprocessor=data_preprocessor_,   # ← 新增
)
```

### 步骤 3：实现异步预取训练循环

以 `templates/async_prefetch_loop.py` 为骨架。三个必查点：

1. **`__init__` 三组件**（NPU 条件块内）：
   ```python
   self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
   self.data_preprocessor = MODELS.build(dict(type='BaseDataPreprocessor')).npu()
   self.stream = torch.npu.Stream()
   ```
2. **`cast_metadata`**：
   - 拷贝默认 **host 阻塞**（`non_blocking` 缺省 False；升 async 需先落实
     SKILL.md §11.5 环境护栏——torch_npu 侧流非阻塞有实测流同步失败竞态）；
   - 元数据容器键/字段键来自**步骤 0 诊断配置**，不硬编码；
   - device 取 `self.data_preprocessor.device`，不依赖业务数据键名；
   - 产出 **plain dict** 存入约定键（铁律 7：dict 子类进 DDP kwargs 会崩）。
3. **双缓冲主循环**：
   - `future.result()` → 判停 → **先提交下一步** → `run_iter(当前)`；
   - 主数据搬运必须调用真实 `BaseDataPreprocessor` 实例（禁止手写复刻 cast_data）；
   - 全程不出现 Event/record_stream/wait/synchronize（铁律 2/3）；
   - `run()` 结束时 `executor.shutdown(wait=True)`。

**验证断言**：

```python
assert hasattr(self, 'executor') and hasattr(self, 'data_preprocessor') \
    and hasattr(self, 'stream')
assert self.data_preprocessor.device.type == 'npu'
```

### 步骤 4：模型训练入口消费预取元数据

在原"逐条把嵌套元数据搬上卡"的代码段处加分支：

```python
if NPU_AVAILABLE and "<PREPRO_META_KEY>" in data:
    # 键名与产出结构 = 步骤 0 诊断 + 循环侧 cast_metadata 的配置
    data["<原消费键>"] = data["<PREPRO_META_KEY>"]
else:
    ...  # 原同步路径保留为 fallback（含 GPU）
```

---

## 三、验证方法

### 3.1 功能验证

1. **loss 一致性**：
   - 配置有 seed：对比修改前后 loss 曲线，应逐条一致（差异 < 1e-5）；
   - 配置无 seed（采样顺序天然不可复现）：口径改为 **loss 量级/趋势一致 + 无 NaN**，
     不要试图逐条对齐（SKILL.md 铁律 6）。
2. **元数据消费核对**：在训练入口打印预取产物的键、shape、dtype、device，
   与同步路径产出对比应一致。
3. **首个 step 重点观察**：PassthroughDataPreprocessor 改变了容器透传语义，
   step 0 崩溃优先怀疑容器类型问题（铁律 7）。

### 3.2 性能验证

1. 对比 step 11~200 均值（Skill 07 解析）；
2. `data_time` 应显著下降（预处理离场的直接计量）；
3. NPU 利用率提升（`npu-smi`）；
4. 收益与"可隐藏耗时 ×0.8"承诺对照，偏差大要归因（见 §11.5 环境层缺失、
   模型侧脆弱算子、瓶颈本不在数据）。

### 3.3 压力测试

1. 长跑 ≥1000 步：监控显存是否持续增长（预取驻留泄漏）、epoch 切换是否正常；
2. 多 epoch：确认 dataloader 重置后预取循环无悬挂 future；
3. 崩溃/终止后执行 §11.5 进程卫生（torchrun 自动重启残留会污染下一轮实验）。

---

## 四、常见问题

### Q1：修改后 loss 不一致 / 随机 step 崩溃

**排查**：
1. `cast_metadata` 的 `to_device` 是否把真实 cast_data **不会**搬运的类型
   （如 np.ndarray）也搬上了卡（违反铁律 1）；
2. 是否混入流序原语（违反铁律 2/3）；
3. 模型侧 `.cpu()/.cuda()` 往返、大索引 `torch.where` 等脆弱算子在时序变化后
   暴露（铁律 5）——崩溃栈落在此类算子时先改写算子再归因预处理。

### Q2：训练报 "out of memory"

双缓冲同时持有当前步+下一步数据，驻留 +1 batch。
**解决**：减小 `max_workers`、DataLoader `prefetch_factor`、batch size；
核查是否有其他进程占用（共享主机按 §11.5 归属核验，勿误杀）。

### Q3：性能没有提升

1. `data_time` 本身很小 → 瓶颈不在数据搬运，本 Skill 收益有限，转 Skill 05/03/04；
2. 预取与计算未重叠 → 检查主循环"先提交下一步再 run_iter"的顺序；
3. CPU/NUMA 争抢 → 对照 §11.5 环境护栏（OMP_NUM_THREADS、绑核、tcmalloc）。

### Q4：`TypeError: first argument must be callable or None`（DDP `_to_kwargs`）

进入模型 kwargs 的 dict 子类（defaultdict 等）被 `type(obj)(pairs)` 重构。
**解决**：预构建容器 `dict(...)` 落地（铁律 7）；这是 PassthroughDataPreprocessor
移除默认 cast_data"隐性消毒"后暴露的问题，与预取逻辑本身无关。

### Q5：仓库里有旧注释的同类实现，能直接激活吗？

先对照七条铁律逐条审查：旧代码常见 `non_blocking=True` 裸用（铁律 3/4）、
自造数据结构（未必违反铁律,但要求消费端同步存在）、device 靠写死键名获取
（步骤 0 重新核对）。审查后满足再激活，否则按本指南骨架重写。

---

## 五、检查清单

- [ ] 步骤 0 诊断完成：元数据容器键/字段键/消费位置均有实测依据
- [ ] `PassthroughDataPreprocessor` 注册（仅 NPU 条件块）+ import 齐全 + py_compile
- [ ] val/test 透传副作用已确认（验证窗口或独立预处理路径）
- [ ] 配置 `data_preprocessor` 且 GPU 分支保持默认
- [ ] 三组件初始化：ThreadPoolExecutor / BaseDataPreprocessor.npu() / Stream
- [ ] 拷贝全程 host 阻塞，零流序原语
- [ ] 预构建容器 plain dict 落地
- [ ] 训练入口消费分支 + 原同步路径 fallback 保留
- [ ] 功能验证（无 seed 口径：量级/趋势 + 无崩溃 + 显存阈值）
- [ ] 性能验证（均值/P95/data_time 对比可隐藏耗时承诺）
- [ ] 长跑/多 epoch 稳定性；终止后进程卫生

---

## 六、参考资源

- **代码模板**：`templates/` 目录
  - `passthrough_data_preprocessor.py` — PassthroughDataPreprocessor 类
  - `async_prefetch_loop.py` — 异步预取训练循环（含键名配置占位与定位方法）
  - `config_data_preprocessor.py` — 配置文件模板
- **平台铁律与环境护栏**：`SKILL.md` §11.4 / §11.5
- **通用实施框架（诊断工具/决策树）**：`reference/GENERIC_IMPLEMENTATION_FRAMEWORK.md`
- **总控 Skill**：`00-training-perf-orchestration/SKILL.md`
