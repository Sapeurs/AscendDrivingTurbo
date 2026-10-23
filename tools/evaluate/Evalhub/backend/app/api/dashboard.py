"""概览看板 API。"""
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..core.engine_proxy.evalscope import EvalScopeProxy
from ..core.engine_proxy.base import EngineError
from ..core.response import ok
from ..database import get_db
from ..models import EvalDataset, EvalResult, EvalTask, ModelConfig, User
from .deps import get_current_user

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _count_by(db: Session, model, field: str) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for row in db.query(getattr(model, field)).distinct().all():
        out[row[0] or ""] = db.query(model).filter(getattr(model, field) == row[0]).count()
    return dict(out)


@router.get("/overview")
def overview(db: Session = Depends(get_db), _=Depends(get_current_user)):
    from sqlalchemy import func

    model_count = db.query(ModelConfig).count()
    user_count = db.query(User).count()

    # 评测集数 = 引擎 + 本地
    try:
        engine_count = len(EvalScopeProxy().list_datasets())
    except EngineError:
        engine_count = 0
    local_count = db.query(EvalDataset).filter(EvalDataset.source_type.notin_(["evalscope", "aisbench"])).count()

    task_total = db.query(EvalTask).count()
    running_count = db.query(EvalTask).filter(EvalTask.status == "running").count()
    scenario_count = db.query(EvalTask).filter(EvalTask.task_type == "simulation").count()

    status_dist: dict[str, int] = _count_by(db, EvalTask, "status")
    task_types: dict[str, int] = _count_by(db, EvalTask, "task_type")

    model_types: dict[str, int] = defaultdict(int)
    for (mt,) in db.query(ModelConfig.model_type).distinct().all():
        model_types[mt or ""] = db.query(ModelConfig).filter(ModelConfig.model_type == mt).count()

    dataset_modalities: dict[str, int] = defaultdict(int)
    for (md,) in db.query(EvalDataset.modality).distinct().all():
        dataset_modalities[md or ""] = db.query(EvalDataset).filter(EvalDataset.modality == md).count()

    # 成功率 = completed / (completed + failed + cancelled)
    completed = status_dist.get("completed", 0)
    failed = status_dist.get("failed", 0)
    cancelled = status_dist.get("cancelled", 0)
    finished_total = completed + failed + cancelled
    success_rate = round(completed / finished_total * 100, 1) if finished_total else 0

    # 平均耗时（已完成任务）
    avg_elapsed = 0
    if completed:
        avg_elapsed = db.query(func.avg(EvalTask.elapsed_seconds)).filter(
            EvalTask.status == "completed", EvalTask.elapsed_seconds > 0
        ).scalar() or 0
        avg_elapsed = round(float(avg_elapsed))

    # 今日新增任务
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    today_tasks = db.query(EvalTask).filter(EvalTask.created_at >= today_start).count()

    # 评测结果总数（已产出数据条数）
    result_count = db.query(EvalResult).count()

    return ok({
        "tasks": task_total,
        "running_tasks": running_count,
        "models": model_count,
        "datasets": engine_count + local_count,
        "datasets_detail": {"engine": engine_count, "local": local_count},
        "scenarios": scenario_count,
        "users": user_count,
        "online": True,
        "task_status": status_dist,
        "task_types": task_types,
        "model_types": dict(model_types),
        "dataset_modalities": dict(dataset_modalities),
        # 新增指标
        "success_rate": success_rate,
        "avg_elapsed": avg_elapsed,
        "today_tasks": today_tasks,
        "result_count": result_count,
    })


@router.get("/trends")
def trends(days: int = 7, db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    created = defaultdict(int)
    finished = defaultdict(int)
    for t in db.query(EvalTask).filter(EvalTask.created_at >= since).all():
        created[t.created_at.date().isoformat()] += 1
    for t in db.query(EvalTask).filter(EvalTask.finished_at >= since).all():
        if t.finished_at:
            finished[t.finished_at.date().isoformat()] += 1
    dates = [(datetime.now(timezone.utc) - timedelta(days=i)).date().isoformat() for i in range(days - 1, -1, -1)]
    return ok([{"date": d, "created": created.get(d, 0), "completed": finished.get(d, 0)} for d in dates])


@router.get("/model-ranking")
def model_ranking(db: Session = Depends(get_db), _=Depends(get_current_user)):
    """按评测集维度：每个评测集内按 overall 分数排列模型。"""
    rows = db.query(EvalResult).filter(EvalResult.domain == "overall").all()
    by_eval: dict[str, list[dict]] = defaultdict(list)
    latest: dict[tuple, float] = {}
    for r in rows:
        key = (r.eval_name, r.model_name)
        latest[key] = r.score  # 按创建时间递增，最终保留最新
    for (eval_name, model_name), score in latest.items():
        by_eval[eval_name].append({"model": model_name, "score": score})
    for k in by_eval:
        by_eval[k].sort(key=lambda x: x["score"], reverse=True)
    return ok([{"eval_name": k, "ranking": v} for k, v in by_eval.items()])


@router.get("/project-support")
def project_support(db: Session = Depends(get_db), _=Depends(get_current_user)):
    counts: dict[str, int] = defaultdict(int)
    for (proj,) in db.query(EvalTask.project_name).all():
        counts[proj or "未分组"] += 1
    return ok([{"project": k, "count": v} for k, v in counts.items()])