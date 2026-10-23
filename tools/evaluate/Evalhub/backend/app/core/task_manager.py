"""TaskManager：任务生命周期编排（提交、轮询、启动恢复、结果聚合、自动排队）。"""
import threading
import time
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from ..config import settings
from ..database import SessionLocal
from ..models import EvalDataset, EvalResult, EvalTask, ModelConfig, SystemSetting, TaskLog, TaskProgress
from . import task_router

_active_threads: dict[int, threading.Thread] = {}
_concurrency_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ 日志/进度
def add_log(db: Session, task_id: int, message: str, level: str = "info") -> None:
    db.add(TaskLog(task_id=task_id, log_level=level, message=message))
    db.commit()


def _sync_progress(db: Session, task_id: int, rows: list[dict]) -> None:
    """把引擎返回的进度行同步到 task_progress 表。"""
    for r in rows:
        tp = (
            db.query(TaskProgress)
            .filter(
                TaskProgress.task_id == task_id,
                TaskProgress.eval_name == r["eval_name"],
                TaskProgress.model_name == r["model_name"],
            )
            .first()
        )
        if tp is None:
            tp = TaskProgress(task_id=task_id, eval_name=r["eval_name"], model_name=r["model_name"])
            db.add(tp)
        tp.total_items = r.get("total_items", 0)
        tp.completed_items = r.get("completed_items", 0)
        tp.current_score = r.get("current_score", 0.0)
        tp.status = r.get("status", "pending")
    db.commit()


def _aggregate_results(db: Session, task_id: int, results: list[dict]) -> None:
    """把引擎结果行写入 eval_results（每个 eval×model×domain 一行）。"""
    # 清空该任务旧结果，仅保留该引擎返回的最新聚合
    db.query(EvalResult).filter(EvalResult.task_id == task_id).delete()
    for r in results:
        db.add(
            EvalResult(
                task_id=task_id,
                eval_name=r.get("eval_name", ""),
                model_name=r.get("model_name", ""),
                domain=r.get("domain", "overall"),
                score=float(r.get("score", 0.0)),
                total_count=int(r.get("total_count", 0)),
                valid_count=int(r.get("valid_count", 0)),
                detail=r.get("detail", {}),
            )
        )
    db.commit()


# ------------------------------------------------------------------ 提交
JUDGE_KEY = "judge"  # system_settings 中裁判配置的 key


def _resolve_judge(db: Session):
    """读取系统级裁判配置（system_settings.key='judge'）。

    返回 (配置 value, 对应 ModelConfig|None)；未配置时返回 (None, None)。
    """
    setting = db.query(SystemSetting).filter(SystemSetting.key == JUDGE_KEY).first()
    if setting is None or not setting.value.get("grader_model"):
        return None, None
    mc = db.query(ModelConfig).filter(ModelConfig.model_tag == setting.value["grader_model"]).first()
    return setting.value, mc


def _task_needs_judge(db: Session, task: EvalTask) -> bool:
    """任务所选评测集是否需要裁判模型判别。

    优先读 DB 记录（导入时已把 requires_judge 写入 meta）；缺记录时向引擎兜底查询一次。
    """
    names = set(task.eval_names or [])
    if not names:
        return False
    rows = db.query(EvalDataset).filter(EvalDataset.eval_tag.in_(names)).all()
    covered = set()
    for ds in rows:
        covered.add(ds.eval_tag)
        if (ds.meta or {}).get("requires_judge") or ds.judge_type == "model":
            return True
    missing = names - covered
    if not missing:
        return False
    try:
        items = task_router.get_engine(task_router.DEFAULT_ENGINE).list_datasets()
    except Exception:
        return False
    return any(d.get("requires_judge") for d in items if d.get("eval_tag") in missing)


def _build_payload(db: Session, task: EvalTask, judge_cfg: dict | None, judge_mc: ModelConfig | None) -> dict:
    models = []
    for tag in task.model_names:
        mc = db.query(ModelConfig).filter(ModelConfig.model_tag == tag).first()
        models.append({
            "model_tag": tag,
            "model_name": mc.model_name if mc else tag,
            "model_type": mc.model_type if mc else task.task_type,
            "api_url": mc.api_url if mc else "",
            "api_key": mc.api_key if mc else "",
            "config": mc.config if mc else {},
        })

    # 裁判模型接入信息：结构与被测模型的 ModelSpec 一致，裁判参数覆盖模型 config；
    # 规则评分评测集允许无裁判运行（judge_cfg/judge_mc 为 None）
    grader_spec = {}
    if judge_mc is not None:
        config = dict(judge_mc.config)
        config.update((judge_cfg or {}).get("params", {}))
        grader_spec = {
            "model_tag": judge_mc.model_tag,
            "model_name": judge_mc.model_name,
            "model_type": judge_mc.model_type,
            "api_url": judge_mc.api_url,
            "api_key": judge_mc.api_key,
            "config": config,
        }

    return {
        "task_name": task.task_name,
        "task_type": task.task_type,
        "models": models,
        "eval_tags": task.eval_names,
        "n_threads": task.n_threads,
        "grader_model": task.grader_model,
        "grader_model_spec": grader_spec,
        "options": task.options,
    }


def _running_count(db: Session) -> int:
    return db.query(EvalTask).filter(EvalTask.status == "running").count()


def start(db: Session, task: EvalTask, resume: bool = False) -> dict:
    """启动任务（同步提交引擎，异步轮询结果）。

    裁判模型按评测集要求决定：含裁判类评测集时必须已配置且可用；纯规则评分评测集
    允许无裁判运行（引擎侧也不会注入裁判）。
    """
    judge_cfg, judge_mc = _resolve_judge(db)
    if _task_needs_judge(db, task):
        # 含裁判类评测集：系统级裁判必须已配置且可用
        if judge_cfg is None:
            return {"ok": False, "message": "所选评测集需要裁判模型，请在系统配置中设置裁判模型"}
        if judge_mc is None or not judge_mc.is_active:
            return {"ok": False, "message": f"裁判模型不可用或已停用: {judge_cfg['grader_model']}"}
    elif judge_mc is None or not judge_mc.is_active:
        # 规则评分评测集：裁判未配置/不可用时按无裁判运行
        judge_cfg, judge_mc = None, None

    with _concurrency_lock:
        if _running_count(db) >= settings.max_concurrent_tasks:
            return {"ok": False, "message": f"达到并发上限 {settings.max_concurrent_tasks}"}

    try:
        proxy = task_router.resolve_engine_for_task(db, task)
        task.engine = proxy.engine_name
    except ValueError as exc:
        task.status = "failed"
        task.error_message = str(exc)
        db.commit()
        return {"ok": False, "message": str(exc)}

    # 置 running & 时间戳（resume 保留已完成进度行 snapshot）
    task.status = "running"
    task.started_at = _now()
    task.elapsed_seconds = 0.0
    task.error_message = ""
    task.grader_model = judge_cfg["grader_model"] if judge_cfg else ""  # 审计快照：记录本次评分使用的裁判
    db.commit()
    add_log(db, task.id, f"任务启动（引擎: {task.engine}，裁判: {task.grader_model or '无'}）")

    # 同步提交到引擎，立即持久化 service_task_id（消除时序窗口）
    try:
        payload = _build_payload(db, task, judge_cfg, judge_mc)
        service_task_id = proxy.create_task(payload)
        task.service_task_id = service_task_id
        db.commit()
    except Exception as exc:
        task.status = "failed"
        task.error_message = f"提交引擎失败: {exc}"
        task.finished_at = _now()
        db.commit()
        add_log(db, task.id, task.error_message, level="error")
        return {"ok": False, "message": task.error_message}

    add_log(db, task.id, f"已提交引擎，service_task_id={task.service_task_id}")

    # 后台轮询线程
    if task.id in _active_threads and _active_threads[task.id].is_alive():
        pass
    else:
        t = threading.Thread(target=_poll_loop, args=(task.id,), daemon=True)
        _active_threads[task.id] = t
        t.start()
    return {"ok": True, "message": "started"}


# ------------------------------------------------------------------ 轮询
def _poll_loop(task_id: int) -> None:
    db = SessionLocal()
    try:
        task = db.get(EvalTask, task_id)
        if task is None:
            return
        proxy = task_router.get_engine(task.engine or task_router.DEFAULT_ENGINE)
        while True:
            try:
                task = db.get(EvalTask, task_id)
                if task is None or task.status not in ("running",):
                    break
                try:
                    prog = proxy.get_task_progress(task.service_task_id)
                except Exception as exc:
                    err_msg = str(exc)
                    add_log(db, task_id, f"轮询引擎失败: {err_msg}", level="error")
                    # 引擎 404 表示任务记录已丢失（如引擎重启），标记失败而非无限重试
                    if "404" in err_msg:
                        task.status = "failed"
                        task.error_message = f"引擎任务已丢失（可能引擎重启）: {err_msg}"
                        task.finished_at = _now()
                        db.commit()
                        _schedule_next_pending(db)
                        return
                    time.sleep(settings.poll_interval_seconds)
                    continue

                engine_status = prog.get("status")
                _sync_progress(db, task_id, prog.get("rows", []))
                # started_at 从 SQLite 读回为 naive UTC（时区信息丢失），必须显式按
                # UTC 解释求 epoch；直接 .timestamp() 会按本地时区（如 +8h）解释，
                # 导致 elapsed_seconds 虚增 8 小时
                task.elapsed_seconds = (
                    datetime.now(timezone.utc).timestamp()
                    - task.started_at.replace(tzinfo=timezone.utc).timestamp()
                ) if task.started_at else 0.0

                if engine_status == "completed":
                    results = proxy.get_task_results(task.service_task_id)
                    _aggregate_results(db, task_id, results)
                    task.status = "completed"
                    task.finished_at = _now()
                    db.commit()
                    add_log(db, task_id, "任务完成", level="info")
                    _schedule_next_pending(db)
                    break
                if engine_status == "failed":
                    task.status = "failed"
                    task.error_message = prog.get("error_message", "引擎执行失败")
                    task.finished_at = _now()
                    db.commit()
                    add_log(db, task_id, task.error_message, level="error")
                    _schedule_next_pending(db)
                    break
                if engine_status == "cancelled":
                    task.status = "cancelled"
                    task.finished_at = _now()
                    db.commit()
                    add_log(db, task_id, "任务已取消", level="info")
                    _schedule_next_pending(db)
                    break

                db.commit()
            except Exception as exc:
                # 兜底：任何未预期异常都不能杀死轮询线程，否则任务会永远停留在 running
                try:
                    db.rollback()
                    add_log(db, task_id, f"轮询内部异常（已忽略并重试）: {exc}", level="error")
                except Exception:
                    db.rollback()
                time.sleep(settings.poll_interval_seconds)
                continue
            time.sleep(settings.poll_interval_seconds)
    finally:
        db.close()
        _active_threads.pop(task_id, None)


def _schedule_next_pending(db: Session) -> None:
    """完成后自动排队下一个 pending 任务。"""
    nxt = (
        db.query(EvalTask)
        .filter(EvalTask.status == "pending")
        .order_by(EvalTask.id.asc())
        .first()
    )
    if nxt is not None and _running_count(db) < settings.max_concurrent_tasks:
        add_log(db, nxt.id, "自动排队启动")
        start(db, nxt)


# ------------------------------------------------------------------ 控制
def control(db: Session, task_id: int, action: str) -> dict:
    task = db.get(EvalTask, task_id)
    if task is None:
        return {"ok": False, "message": "任务不存在"}
    proxy = task_router.get_engine(task.engine or task_router.DEFAULT_ENGINE)
    try:
        if action == "pause":
            proxy.pause(task.service_task_id)
            task.status = "paused"
        elif action == "resume":
            proxy.resume(task.service_task_id)
            task.status = "running"
            # 暂停时轮询线程已退出，需重启轮询
            t = threading.Thread(target=_poll_loop, args=(task.id,), daemon=True)
            _active_threads[task.id] = t
            t.start()
        elif action == "cancel":
            proxy.cancel(task.service_task_id)
            task.status = "cancelled"
            task.finished_at = _now()
        else:
            return {"ok": False, "message": f"未知操作: {action}"}
    except Exception as exc:
        return {"ok": False, "message": f"引擎控制失败: {exc}"}
    db.commit()
    add_log(db, task_id, f"执行操作: {action}")
    return {"ok": True, "message": action}


# ------------------------------------------------------------------ 启动恢复
def recover_running_tasks(db: Session) -> None:
    """服务重启时，检查所有 running 任务并同步真实状态。"""
    tasks = db.query(EvalTask).filter(EvalTask.status == "running").all()
    for task in tasks:
        if task.service_task_id:
            try:
                proxy = task_router.get_engine(task.engine or task_router.DEFAULT_ENGINE)
                prog = proxy.get_task_progress(task.service_task_id)
                engine_status = prog.get("status")
                if engine_status == "completed":
                    results = proxy.get_task_results(task.service_task_id)
                    _aggregate_results(db, task.id, results)
                    task.status = "completed"
                    task.finished_at = _now()
                    db.commit()
                    continue
                if engine_status in ("failed", "cancelled"):
                    task.status = "failed" if engine_status == "failed" else "cancelled"
                    task.error_message = prog.get("error_message", "")
                    task.finished_at = _now()
                    db.commit()
                    continue
                # 仍运行 → 重启轮询
                t = threading.Thread(target=_poll_loop, args=(task.id,), daemon=True)
                _active_threads[task.id] = t
                t.start()
            except Exception:
                # 引擎不可达 → 无法确认，标记 failed
                task.status = "failed"
                task.error_message = "引擎不可达，任务状态无法确认"
                task.finished_at = _now()
                db.commit()