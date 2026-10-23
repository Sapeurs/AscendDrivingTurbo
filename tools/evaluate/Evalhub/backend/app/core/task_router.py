"""TaskRouter：按评测集 source_type 自动选择引擎 Proxy。

"""

from sqlalchemy.orm import Session

from ..models import EvalDataset, EvalTask
from .engine_proxy.evalscope import EvalScopeProxy
from .engine_proxy.base import BaseEngineProxy

# 默认引擎：数据集未同步/未标记来源时按此路由
DEFAULT_ENGINE = "evalscope"

# 引擎注册表：新增引擎只需在 engine_proxy 下加一个 Proxy 类并在此注册。
ENGINE_REGISTRY: dict[str, type[BaseEngineProxy]] = {
    "evalscope": EvalScopeProxy,
}


def get_engine(source_type: str) -> BaseEngineProxy:
    cls = ENGINE_REGISTRY.get(source_type)
    if cls is None:
        raise ValueError(f"未注册的引擎 source_type: {source_type}")
    return cls()


def resolve_engine_for_task(db: Session, task: EvalTask) -> BaseEngineProxy:
    """根据任务的评测集来源决定引擎；混合多种引擎类型则报错。"""
    if not task.eval_names:
        raise ValueError("任务未指定评测集")
    source_types = {
        (db.query(EvalDataset.source_type).filter(EvalDataset.eval_tag == tag).scalar() or "")
        for tag in task.eval_names
    }
    # 去掉空值（未同步的评测集按默认引擎处理）
    source_types.discard("")
    if not source_types:
        return get_engine(DEFAULT_ENGINE)
    if len(source_types) > 1:
        raise ValueError(f"任务混合了多种引擎类型，无法自动路由: {sorted(source_types)}")
    return get_engine(source_types.pop())
