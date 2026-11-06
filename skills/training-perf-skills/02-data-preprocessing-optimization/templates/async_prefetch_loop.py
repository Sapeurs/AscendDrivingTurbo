#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重叠预取训练循环模板（通用版）

用途：
  把"取数 + 预处理 + H2D 传输"封装成后台任务、提前一个 step 执行，
  与本步模型计算重叠，隐藏数据搬运延迟、消除数据瓶颈。

核心组件（本文件所有命名为模板自拟，与任何仓库实现无对应关系）：
  1. ThreadPoolExecutor       — 后台执行取数与 H2D（并行度来自线程层）
  2. torch.npu.Stream()       — 预取线程的分配/执行上下文（不是"流序异步"！见下方铁律）
  3. BaseDataPreprocessor     — 真实 mmengine 实例，默认 host 阻塞 .to(device) 完成 H2D
  4. _preload_annotations()   — 元数据前移环节（即文档中所称 cast_metadata/async_prefetch
                               概念的落点），同样默认 host 阻塞

⚠️ 业务键名不写死（本模板所有键名均为占位配置，实施前按诊断结果填写）：
  - 输入张量键 / 元数据容器键 / 待搬运字段名，随业务代码而变化。
  - 定位方法：在模型训练入口（mmengine 约定为 forward_train，也可能是直接重写的
    forward/loss）中找到"把嵌套元数据逐条搬到 device"的那段原始代码——它读取的
    顶层容器键、嵌套字段键（载体为 BaseDataElement.metainfo 或裸 dict），就是
    需要前移的全部内容；预取路径 = 把这段逻辑原样搬到后台线程，主线程只做消费。
  - device 无需依赖任何数据键名：优先取真实预处理器实例的 .device（零键依赖），
    次选 next(model.parameters()).device。

工作流程：
  1. __init__ 调 _setup_overlap_pipeline() 建线程池、BaseDataPreprocessor、NPU Stream
  2. _iter_step_batches() 统一产出 (step 序号, batch)：有线程池则流水化预取，
     否则退化为顺序遍历
  3. 主循环节奏：等待当前步结果 → 立即提交下一步任务 → 执行当前步训练

使用方式：
  1. 将此代码集成到训练 Loop 类（或注册为 mmengine Loop 子类）
  2. 按上方"定位方法"填写三个占位键名
  3. 在模型训练入口中添加对应的预取元数据消费分支（保留原同步路径作 fallback）

依赖：
  - torch (with npu support)
  - mmengine
  - concurrent.futures
  - numpy
"""

import bisect
import concurrent.futures
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from mmengine.registry import LOOPS, MODELS
from mmengine.runner.loops import BaseLoop
from torch import nn
from torch.utils.data import DataLoader

NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

# ═══════════════════════════════════════════════════════════════
# 业务适配配置 —— 实施前按"定位方法"（见文件头 docstring）填写，
# 以下默认值是 mmengine 项目常见约定，不可盲目照抄。
# ═══════════════════════════════════════════════════════════════
ANNO_SAMPLE_KEY = None              # 顶层：逐样本元数据容器键（按步骤 0 诊断结果填写；
                                    # None = 自动嗅探）。不预置任何仓库的键名。
ANNO_FIELD_NAMES = None             # 嵌套元数据载体中需搬运的字段名列表（metainfo 字段或
                                    # 裸 dict 键）；None = 自动取所有 list 字段
ANNO_PREFETCH_SLOT = "prefetched_annotations"  # 预取结果存放键；模型训练入口按此键消费
PREFETCH_WORKERS = 2                # 线程池大小：1=取数与预处理串行（可能不足）；
                                    # 2=推荐（一个取数、一个预处理）；>2 通常只增驻留内存


def _annotation_carrier(elem):
    """统一取元数据字段载体：优先 mmengine BaseDataElement 的 metainfo 属性，
    退化为裸 dict（老式 img_metas 风格）。两者都不是则返回 None。"""
    info = getattr(elem, "metainfo", None)
    if isinstance(info, dict):
        return info
    return elem if isinstance(elem, dict) else None


def _locate_sample_annotations(batch: dict) -> Optional[List]:
    """ANNO_SAMPLE_KEY 未命中时的自动嗅探兜底（单遍扫描）：
    优先"元素带 metainfo 属性的 list"（mmengine 框架形态），其次
    "元素为裸 dict 的 list"（老式形态）——后者可能误匹配非元数据的 dict 列表
    （如标注列表），务必用消费位置（逐条 to(device) 段）的实际读法确认后再用。
    """
    framework_form, plain_form = None, None
    for value in batch.values():
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            continue
        if framework_form is None and isinstance(_annotation_carrier(value[0]), dict) \
                and hasattr(value[0], "metainfo"):
            framework_form = list(value)
            break
        if plain_form is None and isinstance(value[0], dict):
            plain_form = list(value)
    return framework_form or plain_form


def _push_to_device(value, device):
    """单值上卡：host 阻塞（默认 non_blocking=False）——拷贝在预取线程内完成，
    不占主线程时间，且保证 future.result() 返回时数据已驻卡。
    改 non_blocking=True 前必须先落实 SKILL.md §11.5 环境护栏。
    np.ndarray 先转 Tensor 再上卡；其余类型原样返回。"""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value).to(device)
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


@LOOPS.register_module()
class StreamedDataTrainLoop(BaseLoop):
    """重叠预取训练循环。

    核心思想：
      在 NPU 训练中，数据加载 + 预处理 + H2D 传输可能成为瓶颈。
      本 Loop 把这些操作放到异步线程中执行，与模型计算重叠，隐藏数据搬运延迟。

    架构：
      主线程:    [model.forward(step_i)] [model.forward(step_i+1)]
      异步线程:  [load+preprocess+H2D(step_i+1)] [load+preprocess+H2D(step_i+2)]

    性能收益：
      step 总时间下降 ≈ 可隐藏耗时 ×0.8（先量化再承诺，不要直接引用他处百分比）。

    注意事项（= SKILL.md §11.4 昇腾七条铁律的实施投影，逐条对照，违反=崩溃事故）：
      1. 主数据搬运必须调用真实 BaseDataPreprocessor 实例（.npu() 上卡），
         禁止手写复刻 cast_data（真实语义：np.ndarray 留在 CPU，只有
         Tensor/BaseDataElement 上卡——复刻错了改变下游布尔索引/结构语义）。
      2. 本模板不出现任何 Event/record_stream/wait_event/synchronize。
         安全性来源 = 预取线程函数返回前 host 阻塞拷贝已完成（.to(device)
         默认 non_blocking=False）→ future.result() 拿到的是"已在卡上"的数据。
      3. 张量的"分配"与"H2D 写入"必须发生在同一 stream 上下文（本模板：
         都在 with torch.npu.stream(self.stream) 内）。主流分配+侧流写入
         （或反之）在 torch_npu 上是实测的流同步失败竞态来源，禁止。
      4. 元数据前移（_preload_annotations）默认阻塞拷贝；生产实现中的
         non_blocking=True 不是可移植保证，试验需先加环境护栏（SKILL.md §11.5）。
      5. 实施前扫描模型侧 .cpu()/.cuda() 往返与大索引 torch.where 等脆弱算子
         （预处理前移会改变其到达时序，引爆潜在 bug）。
      6. BaseDataPreprocessor 需要在 NPU 上创建（.npu()）。
      7. 进入模型 kwargs 的容器一律 plain dict：默认预处理器的 cast_data
         会把 Mapping 重建为 plain dict（隐性消毒）；启用 PassthroughDataPreprocessor
         后 defaultdict 等 dict 子类会原样进入 DDP._to_kwargs 的
         `type(obj)(pairs)` 重构 → TypeError（torch_npu 栈实测）。本模板以
         plain dict 落地预构建结果。若目标仓库原有自定义封装结构，新仓库一般
         直接用 plain dict 即可，不必备制。
    """

    def __init__(
        self,
        runner,
        dataloader: Union[DataLoader, Dict],
        max_epochs: int,
        val_begin: int = 1,
        val_interval: int = 1,
        dynamic_intervals: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(runner, dataloader)
        self._max_epochs = int(max_epochs)
        self._max_iters = self._max_epochs * len(self.dataloader)
        self._epoch = 0
        self._iter = 0
        self.val_begin = val_begin
        self.val_interval = val_interval
        self.dynamic_intervals = dynamic_intervals
        self.stop_training = False
        self.executor = None
        self.preprocessor = None
        self.stream = None
        if NPU_AVAILABLE:
            self._setup_overlap_pipeline()

    # ─────────────────────────── 流水线搭建/关停 ───────────────────────────

    def _setup_overlap_pipeline(self) -> None:
        """创建线程池、真实预处理器、独立 NPU 事件流。"""
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=PREFETCH_WORKERS)
        # 在 NPU 上创建用于异步 H2D 的 DataPreprocessor（真实实例，铁律 1）
        self.preprocessor = MODELS.build(dict(type="BaseDataPreprocessor")).npu()
        # 独立事件流仅作预取线程的分配/执行上下文（铁律 2/3）
        self.stream = torch.npu.Stream()

    def _teardown_overlap_pipeline(self) -> None:
        """优雅关停：等待在途预取任务，避免线程持有 NPU 上下文悬挂。"""
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    # ─────────────────────────── 元数据前移 ───────────────────────────

    def _preload_annotations(self, batch: dict) -> None:
        """把模型侧逐条搬运的嵌套元数据前移到预取线程（文档概念对应：cast_metadata）。

        默认 host 阻塞拷贝（安全性铁律）；结果以 plain dict 存入
        batch[ANNO_PREFETCH_SLOT]，供模型训练入口消费（铁律 7）。

        ⚠️ ANNO_SAMPLE_KEY / ANNO_FIELD_NAMES 为占位配置：
        以模型训练入口中原有的"元数据搬上卡"代码为准——那段代码
        读什么键，这里就配置什么键，不要照抄他人业务的字段名。
        """
        # device 不依赖数据键名：真实预处理器实例自带 device
        device = self.preprocessor.device

        # 定位逐样本元数据容器（配置优先，嗅探兜底）
        samples = batch.get(ANNO_SAMPLE_KEY) if ANNO_SAMPLE_KEY else None
        if not samples:
            samples = _locate_sample_annotations(batch)
        if not samples:
            return

        uploaded: Dict[str, list] = {}
        for sample in samples:
            # 字段载体：BaseDataElement.metainfo 或裸 dict 本身（老式形态）
            carrier = _annotation_carrier(sample)
            if carrier is None:
                continue
            # ANNO_FIELD_NAMES=None 时自动取所有 list 型字段
            # （default_collate 处理不了的就是这些）
            names = ANNO_FIELD_NAMES or [
                k for k, v in carrier.items() if isinstance(v, list)
            ]
            for name in names:
                values = carrier.get(name)
                if isinstance(values, list):
                    uploaded.setdefault(name, []).extend(
                        _push_to_device(v, device) for v in values
                    )

        # 铁律 7：plain dict 落地，避免 dict 子类进 DDP kwargs 重构崩溃
        batch[ANNO_PREFETCH_SLOT] = uploaded

    # ─────────────────────────── 预取任务提交 ───────────────────────────

    def _submit_advance(self, step_source):
        """向线程池提交一次"预取下一步"任务，返回 Future（结果为 (idx, batch)
        或 (None, None) 表示 epoch 结束）。"""
        return self.executor.submit(self._prefetch_one, step_source)

    def _prefetch_one(self, step_source):
        """线程池内执行的单步预取：取数 → 预处理 H2D → 元数据前移。"""
        try:
            with torch.npu.stream(self.stream):
                idx, batch = next(step_source)
                # 真实预处理器在预取线程做 H2D：.to(device) 默认
                # non_blocking=False → 本函数返回时数据已驻卡，
                # 主线程无需任何 Event/record_stream 同步。
                batch = self.preprocessor(batch, training=True)
                # 元数据搬运（同样阻塞，在本线程内完成）
                self._preload_annotations(batch)
                return idx, batch
        except StopIteration:
            return None, None

    def _iter_step_batches(self):
        """统一产出 (step 序号, batch)。有线程池时流水化：等待当前步结果 →
        立即提交下一步 → 交还主线程训练；无线程池（GPU 环境）时顺序遍历。"""
        step_source = enumerate(self.dataloader)
        if self.executor is None:
            yield from step_source
            return
        pending = self._submit_advance(step_source)
        while True:
            idx, batch = pending.result()
            if batch is None:
                return
            # 先提交下一步的异步任务（与当前 step 的计算重叠）
            pending = self._submit_advance(step_source)
            yield idx, batch

    # ─────────────────────────── 训练循环主体 ───────────────────────────

    @property
    def max_epochs(self):
        return self._max_epochs

    @property
    def max_iters(self):
        return self._max_iters

    @property
    def epoch(self):
        return self._epoch

    @property
    def iter(self):
        return self._iter

    def run(self) -> torch.nn.Module:
        """启动训练。"""
        self.runner.call_hook("before_train")

        # SyncBatchNorm 转换
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.runner.model = nn.SyncBatchNorm.convert_sync_batchnorm(
                self.runner.model
            )

        while self._epoch < self._max_epochs and not self.stop_training:
            self.run_epoch()
            self._refresh_val_interval()
            if (
                self.runner.val_loop is not None
                and self._epoch >= self.val_begin
                and self._epoch % self.val_interval == 0
            ):
                self.runner.val_loop.run()

        self._teardown_overlap_pipeline()

        self.runner.call_hook("after_train")
        return self.runner.model

    def run_epoch(self) -> None:
        """单 epoch 训练（NPU 流水化与标准路径共用，差异封装在 _iter_step_batches）。"""
        self.runner.call_hook("before_train_epoch")
        self.runner.model.train()

        limit = len(self.dataloader)
        for idx, batch in self._iter_step_batches():
            if idx >= limit:
                break
            self.run_iter(idx, batch)

        self.runner.call_hook("after_train_epoch")
        self._epoch += 1

    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """执行一个 step 的训练。

        参数:
          idx (int): 当前 step 索引。
          data_batch (dict): 数据批次，已在异步线程中完成了 H2D。
        """
        self.runner.call_hook(
            "before_train_iter", batch_idx=idx, data_batch=data_batch
        )

        outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper
        )

        self.runner.call_hook(
            "after_train_iter",
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs,
        )

        self._iter += 1

    def _refresh_val_interval(self) -> None:
        """按 dynamic_intervals 里程碑调整验证间隔。"""
        from mmengine.runner.utils import calc_dynamic_intervals

        milestones, intervals = calc_dynamic_intervals(
            self.val_interval, self.dynamic_intervals
        )
        step = bisect.bisect(milestones, (self.epoch + 1))
        self.val_interval = intervals[step - 1]
