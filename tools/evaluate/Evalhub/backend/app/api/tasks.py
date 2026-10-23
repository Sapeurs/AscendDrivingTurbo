"""任务管理 API。"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ..core import task_manager as tm
from ..core import task_router
from ..core.response import ApiCode, fail, ok
from ..database import get_db
from ..models import EvalDataset, EvalTask, TaskLog, TaskProgress
from ..schemas import TaskCreate, TaskOut
from .deps import get_current_user, require_admin

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("")
def list_tasks(
    status: str | None = None,
    task_type: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 20,
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    q = db.query(EvalTask)
    if status:
        q = q.filter(EvalTask.status == status)
    if task_type:
        q = q.filter(EvalTask.task_type == task_type)
    if search:
        q = q.filter(EvalTask.task_name.contains(search))
    total = q.count()
    tasks = q.order_by(EvalTask.id.desc()).offset((page - 1) * page_size).limit(page_size).all()

    # 批量查询进度汇总，避免 N+1
    task_ids = [t.id for t in tasks]
    progress_map: dict[int, dict] = {}
    if task_ids:
        from sqlalchemy import func
        prog_rows = (
            db.query(
                TaskProgress.task_id,
                func.sum(TaskProgress.total_items).label("total"),
                func.sum(TaskProgress.completed_items).label("completed"),
                func.avg(TaskProgress.current_score).label("avg_score"),
            )
            .filter(TaskProgress.task_id.in_(task_ids))
            .group_by(TaskProgress.task_id)
            .all()
        )
        for r in prog_rows:
            p_total = int(r.total or 0)
            p_completed = int(r.completed or 0)
            progress_map[r.task_id] = {
                "progress_total": p_total,
                "progress_completed": p_completed,
                "progress_pct": round(p_completed / p_total * 100) if p_total else 0,
                "avg_score": float(r.avg_score) if r.avg_score is not None else None,
            }

    items = []
    for t in tasks:
        d = TaskOut.model_validate(t).model_dump()
        d.update(progress_map.get(t.id, {}))
        items.append(d)
    return ok({"total": total, "items": items})


@router.get("/{task_id}")
def get_task_detail(task_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    return ok(TaskOut.model_validate(task).model_dump())


@router.delete("/{task_id}")
def delete_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    import shutil
    from pathlib import Path
    from ..core import task_router
    from ..models import EvalResult
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    if task.status == "running":
        return fail(ApiCode.BAD_REQUEST, "运行中的任务不能删除")

    # 1. 删除引擎侧任务数据（best-effort，引擎不可达时仍继续删本地）
    if task.service_task_id:
        try:
            proxy = task_router.get_engine(task.engine or task_router.DEFAULT_ENGINE)
            proxy.delete_task(task.service_task_id)
        except Exception:
            pass  # 引擎不可达不阻断本地删除

    # 2. 删除输出目录（如有）
    if task.output_path:
        out_dir = Path(task.output_path)
        if out_dir.exists():
            try:
                if out_dir.is_dir():
                    shutil.rmtree(out_dir, ignore_errors=True)
                else:
                    out_dir.unlink(missing_ok=True)
            except Exception:
                pass

    # 3. 删除本地 DB 关联数据
    db.query(TaskProgress).filter(TaskProgress.task_id == task_id).delete()
    db.query(EvalResult).filter(EvalResult.task_id == task_id).delete()
    db.query(TaskLog).filter(TaskLog.task_id == task_id).delete()
    db.delete(task)
    db.commit()
    return ok(None, "已删除")


@router.post("")
def create_task(req: TaskCreate, db: Session = Depends(get_db), user=Depends(require_admin)):
    # 推断 task_type
    task_type = req.task_type
    if not task_type:
        types = {db.query(EvalDataset.modality).filter(EvalDataset.eval_tag == tag).scalar() for tag in req.eval_names}
        types.discard(None)
        types.discard("")
        if not types:
            task_type = "llm"
        elif len(types) == 1:
            task_type = types.pop()
        else:
            return fail(ApiCode.BAD_REQUEST, "评测集混合了多种模态，无法自动推断 task_type")

    task = EvalTask(
        task_name=req.task_name,
        project_name=req.project_name,
        task_type=task_type,
        model_names=req.model_names,
        eval_names=req.eval_names,
        n_threads=req.n_threads,
        mode=req.mode,
        created_by=user.username,
        options=req.options,
        status="pending",
    )
    db.add(task)
    db.commit()

    message = "ok"
    if req.run_immediately:
        result = tm.start(db, task)
        if not result["ok"]:
            message = f"任务已创建，但启动失败: {result['message']}"
    return ok(TaskOut.model_validate(task).model_dump(), message)


@router.post("/{task_id}/start")
def start_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    if task.status not in ("pending", "failed", "cancelled"):
        return fail(ApiCode.BAD_REQUEST, f"当前状态不可启动: {task.status}")
    result = tm.start(db, task)
    if not result["ok"]:
        return fail(ApiCode.BAD_REQUEST, result["message"])
    return ok(None, "已启动")


@router.post("/{task_id}/retry")
def retry_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    task.status = "pending"
    task.service_task_id = None
    task.error_message = ""
    db.commit()
    result = tm.start(db, task, resume=True)
    if not result["ok"]:
        return fail(ApiCode.BAD_REQUEST, result["message"])
    return ok(None, "已重试")


@router.post("/{task_id}/pause")
def pause_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    return _control(db, task_id, "pause")


@router.post("/{task_id}/resume")
def resume_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    return _control(db, task_id, "resume")


@router.post("/{task_id}/cancel")
def cancel_task(task_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    return _control(db, task_id, "cancel")


def _control(db: Session, task_id: int, action: str):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    result = tm.control(db, task_id, action)
    if not result["ok"]:
        return fail(ApiCode.BAD_REQUEST, result["message"])
    return ok(None, result["message"])


@router.get("/{task_id}/progress")
def get_progress(task_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    rows = db.query(TaskProgress).filter(TaskProgress.task_id == task_id).all()
    return ok({
        "status": task.status,
        "elapsed_seconds": task.elapsed_seconds,
        "engine": task.engine,
        "service_task_id": task.service_task_id,
        "rows": [
            {"eval_name": r.eval_name, "model_name": r.model_name, "total_items": r.total_items,
             "completed_items": r.completed_items, "current_score": r.current_score, "status": r.status}
            for r in rows
        ],
    })


@router.get("/{task_id}/items")
def get_task_items(
    task_id: int,
    eval_name: str = Query(..., description="评测集名称"),
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
    correct: str = Query("all", pattern="^(all|correct|incorrect|unrecorded)$"),
    subset: str = Query("", description="子集筛选"),
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    """某评测集的逐条明细：题目/参考答案/模型推理结果/评测过程及判定（透传引擎）。"""
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    # mock 模式任务不产生逐条产物，直接返回提示（不依赖引擎内存，引擎重启后仍可判定）
    from ..models import EvalResult
    any_row = db.query(EvalResult).filter(EvalResult.task_id == task_id).first()
    if any_row and isinstance(any_row.detail, dict) and any_row.detail.get("mode") == "mock":
        return ok({"total": 0, "items": [], "mock": True,
                   "message": "该任务为 Mock 模式（模拟数据），未执行真实评测，因此没有逐条明细"})
    if not task.service_task_id:
        return fail(ApiCode.BAD_REQUEST, "任务尚未提交引擎，无明细数据")
    try:
        proxy = task_router.get_engine(task.engine or task_router.DEFAULT_ENGINE)
        data = proxy.get_task_items(task.service_task_id, eval_name, offset, limit, correct, subset)
    except Exception as exc:
        return fail(ApiCode.BAD_REQUEST, f"获取明细失败（引擎可能已重启）: {exc}")
    return ok(data)


@router.get("/{task_id}/logs")
def get_logs(task_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    logs = db.query(TaskLog).filter(TaskLog.task_id == task_id).order_by(TaskLog.id.desc()).limit(200).all()
    return ok([{"level": l.log_level, "message": l.message, "created_at": l.created_at.isoformat()} for l in logs])


@router.get("/{task_id}/report")
def get_report(task_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    task = db.get(EvalTask, task_id)
    if task is None:
        return fail(ApiCode.NOT_FOUND, "任务不存在")
    from ..models import EvalResult
    results = db.query(EvalResult).filter(EvalResult.task_id == task_id).all()
    return ok({
        "task": TaskOut.model_validate(task).model_dump(),
        "results": [{"eval_name": r.eval_name, "model_name": r.model_name, "domain": r.domain,
                     "score": r.score, "total_count": r.total_count, "valid_count": r.valid_count} for r in results],
    })