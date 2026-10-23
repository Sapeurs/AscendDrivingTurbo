"""EvalScope 运行器：把 evalscope run_task 封装为可托管、可轮询、可取消的任务。

仅支持真实评测：生成 task_config.json 并以子进程拉起 task_entry.py（内部调
evalscope.run_task）；evalscope 不可用时任务直接失败，绝不伪造结果。

EvalScope 输出目录结构（work_dir + no_timestamp=True，产物直接落 out_dir）：
    predictions/<model>/<tag>_<subset>.jsonl   逐条推理明细（逐条 flush，可断点续跑）
    reviews/<model>/<tag>_<subset>.jsonl       逐条评分明细
    reports/<model>/<tag>.json                 Report v2 汇总（primary_metric_identity 取分）
    progress.json                              进度文件（total_count/processed_count/percent）

控制语义（对齐引擎 REST 契约，且优于旧引擎）：
    cancel  terminate 子进程，任务落 cancelled
    pause   terminate 子进程，已完成样本逐条落盘不丢失
    resume  以 use_cache=上轮 work_dir 重启子进程，evalscope 自动跳过已缓存样本（真断点续跑）
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .catalog_meta import get_entry
from .config import STALL_TIMEOUT, TASK_ENTRY, WORK_DIR
from .registry import get_dataset, mark_dataset_ready, registry, tag_files

# 任务级控制信号（cancel/pause/resume）
_CONTROL: dict[str, dict] = {}

# Benchmark tag 前缀 -> 运行时必需的 Python 模块。
# 这些模块在 adapter __init__ 中以 check_import(..., raise_error=True) 检查，
# 缺失会直接 ImportError 中止整个 run_task 调用。
# 引擎在拉起子进程前预检并过滤，避免依赖缺失导致整批评测失败。
_BENCH_DEPS: dict[str, list[str]] = {
    'swe_bench': ['swebench'],
    'deep_swe': ['pier'],
    'terminal_bench': ['harbor'],
    'bfcl_v3': ['bfcl_eval'],
    'bfcl_v4': ['bfcl_eval'],
    'toolathlon': ['httpx', 'websockets'],
    'torgo': ['jiwer', 'jellyfish'],
    'wide_search': ['dateparser'],
    'refcoco': ['pycocoevalcap'],
    'openai_mrcr': ['tiktoken'],
}


def _control(service_task_id: str) -> dict:
    return _CONTROL.setdefault(service_task_id, {
        "cancel": threading.Event(), "pause": threading.Event(), "resume": threading.Event(),
    })


def launch(task) -> None:
    """异步启动一个任务（不阻塞 HTTP 请求）。"""
    _control(task.service_task_id)  # 预置控制信号
    t = threading.Thread(target=_run, args=(task,), daemon=True)
    t.start()


def pause(service_task_id: str) -> None:
    _control(service_task_id)["pause"].set()


def resume(service_task_id: str) -> None:
    c = _control(service_task_id)
    c["pause"].clear()
    c["resume"].set()


def cancel(service_task_id: str) -> None:
    _control(service_task_id)["cancel"].set()


def _available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("evalscope") is not None
    except Exception:
        return False


def _filter_unsupported_datasets(task) -> list[str]:
    """预检并过滤掉依赖缺失的评测集，返回被移除的 tag 列表。

    evalscope adapter 在 __init__ 中以 check_import(..., raise_error=True)
    检查必需模块；缺失会 ImportError 中止整个 run_task 调用（所有模型一起失败）。
    本函数在子进程拉起前预检，跳过无法运行的评测集，保证剩余评测集正常执行。
    """
    import importlib.util

    removed: list[str] = []
    kept: list[str] = []
    for tag in task.request.eval_tags:
        deps = None
        for prefix, modules in _BENCH_DEPS.items():
            if tag.startswith(prefix):
                deps = modules
                break
        if deps is None:
            kept.append(tag)
            continue
        missing = [m for m in deps if importlib.util.find_spec(m) is None]
        if missing:
            removed.append(f"{tag} (缺: {', '.join(missing)})")
        else:
            kept.append(tag)

    if removed:
        task.request.eval_tags = kept
        removed_set = {r.split(' ')[0] for r in removed}
        task.progress = [
            row for row in task.progress
            if row.get('eval_name') not in removed_set
        ]
    return removed


def _run(task) -> None:
    task.status = "running"
    task.started_at = time.time()
    try:
        if not _available():
            task.status = "failed"
            task.error_message = (
                "evalscope 不可用（未安装），无法执行真实评测。"
                "请在引擎所用 Python 环境中执行 `py -m pip install evalscope` 后重试。"
            )
            task.finished_at = time.time()
        else:
            _run_real(task)
    except Exception as exc:  # 兜底：任何异常都不能让任务卡在 running
        task.status = "failed"
        task.error_message = f"引擎运行异常: {exc}"
        task.finished_at = time.time()
    finally:
        registry.save()


# ---------------------------------------------------------------- real
def _needs_judge(task) -> bool:
    """所选评测集中是否有需要 LLM 裁判判别的数据集。"""
    for tag in task.request.eval_tags:
        entry = get_entry(tag) or {}
        if entry.get("requires_judge"):
            return True
    return False


def _judge_config(task) -> dict | None:
    """把主控下发的裁判模型接入信息转换为 evalscope TaskConfig.judge。

    返回 None 表示未提供可用的裁判接入信息（缺 api_url / 模型名）。
    """
    spec = task.request.grader_model_spec
    model_id = (spec.model_name or spec.model_tag or "").strip()
    api_url = (spec.api_url or "").strip()
    if not model_id or not api_url:
        return None
    cfg = dict(spec.config or {})
    return {
        "strategy": "auto",
        "models": [{
            "model_id": model_id,
            "api_url": _normalize_api_url(api_url),
            "api_key": spec.api_key or "EMPTY",
            "eval_type": "openai_api",
            "generation_config": {
                "temperature": float(cfg.get("temperature", 0.01)),
                "max_tokens": int(cfg.get("max_tokens", cfg.get("max_out_len", 4096))),
            },
        }],
    }


def _run_real(task) -> None:
    ctrl = _control(task.service_task_id)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = WORK_DIR / f"{ts}_{task.service_task_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    task.output_path = str(out_dir)

    # 预检依赖：过滤掉运行时必需模块缺失的评测集（如 swebench），
    # 避免 adapter __init__ 中 raise_error=True 的 ImportError 中止整个 run_task
    removed = _filter_unsupported_datasets(task)
    log_path = out_dir / "evalscope.log"
    if removed:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[引擎预检] 以下评测集因依赖缺失已跳过: {', '.join(removed)}\n")
    if not task.request.eval_tags:
        task.status = "failed"
        task.error_message = (
            "所有评测集均因依赖缺失被跳过，无可执行的评测集。"
            f" 被跳过: {', '.join(removed)}"
        )
        task.finished_at = time.time()
        return

    # 裁判类评测集必须先拿到裁判接入信息，避免跑到中途才失败
    if _needs_judge(task) and _judge_config(task) is None:
        task.status = "failed"
        task.error_message = "所选评测集需要裁判模型，但未配置裁判模型/接入信息，请在「系统设置」中配置裁判模型后重试"
        task.finished_at = time.time()
        return

    # 推理端点预检：快速失败，避免子进程卡住几分钟才暴露问题
    _ping_model_endpoint(task)

    _init_progress(task)
    _log_header(log_path, task)

    resume_dir: str | None = None
    while True:
        # 每次 spawn 重写配置（resume 时带 use_cache 指向上轮 work_dir，实现断点续跑）
        cfg_path = out_dir / "task_config.json"
        cfg_path.write_text(
            json.dumps(_build_config(task, out_dir, resume_dir), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with open(log_path, "a", encoding="utf-8") as logf:
            # 显式清掉所有代理环境变量（推理端点走 localhost，不能走代理）
            _env = {k: v for k, v in os.environ.items()
                    if k not in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy",
                                 "NO_PROXY", "no_proxy")}
            _env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.Popen(
                [sys.executable, str(TASK_ENTRY), "--run", str(cfg_path)],
                stdout=logf, stderr=subprocess.STDOUT, env=_env,
            )
            task.process_id = proc.pid
            outcome = _monitor(task, proc, log_path, out_dir)

        if outcome == "cancelled":
            task.status = "cancelled"
            task.finished_at = time.time()
            return
        if outcome == "stalled":
            proc.terminate()
            task.status = "failed"
            task.error_message = (
                f"evalscope 已 {int(STALL_TIMEOUT)} 秒无任何进度/日志输出，判定为挂死并强制终止"
            )
            task.finished_at = time.time()
            return
        if outcome == "failed":
            task.status = "failed"
            task.error_message = _tail(log_path, 2000)
            task.finished_at = time.time()
            return
        if outcome == "paused":
            # 已完成样本逐条落盘，等待 resume（use_cache 续跑）或 cancel
            while True:
                if ctrl["cancel"].is_set():
                    task.status = "cancelled"
                    task.finished_at = time.time()
                    return
                if ctrl["resume"].is_set():
                    ctrl["resume"].clear()
                    ctrl["pause"].clear()
                    resume_dir = str(out_dir)
                    task.status = "running"
                    break
                time.sleep(1)
            continue
        # outcome == "done"
        break

    _update_progress(task, out_dir, final=True)
    task.results = _parse_results(out_dir)
    # 任务跑通即证明数据就绪，写 marker 供数据集页免重复下载
    for tag in task.request.eval_tags:
        mark_dataset_ready(tag)
    task.status = "completed"
    task.finished_at = time.time()


def _monitor(task, proc, log_path: Path, out_dir: Path) -> str:
    """监控子进程：返回 done | failed | paused | cancelled | stalled。"""
    ctrl = _control(task.service_task_id)
    last_sig = None
    last_change = time.time()
    while proc.poll() is None:
        if ctrl["cancel"].is_set():
            proc.terminate()
            return "cancelled"
        if ctrl["pause"].is_set():
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            return "paused"
        # 实时扫描 predictions 目录更新进度
        _update_progress(task, out_dir)
        registry.save()
        try:
            # 只看真实进度（completed_items + progress.json mtime），
            # 不看 evalscope.log mtime —— evalscope 每 60s 写心跳日志会刷新
            # log mtime，导致 stall 检测永远不触发（0/400 挂 3 小时仍判定活跃）
            sig = (
                sum(r.get("completed_items", 0) for r in task.progress),
                (out_dir / "progress.json").stat().st_mtime if (out_dir / "progress.json").exists() else 0,
            )
        except OSError:
            sig = None
        if sig != last_sig:
            last_sig, last_change = sig, time.time()
        elif time.time() - last_change > STALL_TIMEOUT:
            return "stalled"
        time.sleep(2)
    return "done" if proc.returncode == 0 else "failed"


# ---------------------------------------------------------------- 配置生成
def _build_config(task, out_dir: Path, resume_dir: str | None = None) -> dict:
    """生成 task_config.json 内容（公共配置 + models 列表，由 task_entry 逐模型执行）。

    断点续跑：evalscope 的 use_cache 是字符串（上一轮的 work_dir 路径），不是布尔；
    设置后 evalscope 复用该目录已有 predictions/reviews，自动跳过已完成样本。
    首跑不传该 key。
    """
    options = task.request.options or {}
    common = {
        "eval_type": "openai_api",
        "datasets": list(task.request.eval_tags),
        "work_dir": str(out_dir),
        "no_timestamp": True,          # 固定输出目录是断点续跑（use_cache）的前提
        "enable_progress_tracker": True,
        "ignore_errors": True,
        "eval_batch_size": max(1, int(options.get("eval_batch_size") or task.request.n_threads or 1)),
    }
    if resume_dir:
        common["use_cache"] = resume_dir
    # 裁判类评测集：注入系统级裁判模型（规则评分数据集不注入，保持轻量）
    # 关键：规则评分评测集显式传 strategy='rule'，覆盖 evalscope TaskConfig 默认
    # JudgeConfig(strategy='auto', models=[]) —— auto + 空 models 会让推理卡死
    # （evalscope 等自动找裁判模型但永远找不到）。
    if _needs_judge(task):
        judge = _judge_config(task)
        if judge:
            common["judge"] = judge
    else:
        common["judge"] = {"strategy": "rule", "models": []}
    limit = options.get("limit")
    if limit:
        common["limit"] = int(limit)
    models = []
    for spec in task.request.models:
        cfg = dict(spec.config or {})
        models.append({
            "model": spec.model_name or spec.model_tag,
            "api_url": _normalize_api_url(spec.api_url),
            "api_key": spec.api_key or "EMPTY",
            "generation_config": {
                "temperature": float(cfg.get("temperature", 0.01)),
                "max_tokens": int(cfg.get("max_tokens", cfg.get("max_out_len", 512))),
                "retries": int(cfg.get("retries", 2)),
                # 必须设请求超时：evalscope 默认 timeout=None 会让 OpenAI SDK
                # 用 600s 默认超时，远超引擎看门狗的 120s；多模态请求如果因
                # 图片处理/网络问题挂住，整个线程池会全部阻塞且无错误日志
                "timeout": 30,
            },
        })
    return {**common, "models": models}


def _normalize_api_url(api_url: str) -> str:
    """OpenAI 兼容端点归一化：仅当未携带路径时补 /v1（已带路径的配置不改动）。"""
    from urllib.parse import urlparse
    u = (api_url or "").strip().rstrip("/")
    if not u:
        return "http://127.0.0.1:8000/v1"
    if urlparse(u).path in ("", "/"):
        u += "/v1"
    return u


def _log_header(log_path: Path, task) -> None:
    judge_note = "本任务含裁判类评测集，已注入系统级裁判模型" if _needs_judge(task) else "本任务为规则评分评测集，不注入裁判"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== task {task.service_task_id} @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        f.write(f"说明：{judge_note}\n")


def _ping_model_endpoint(task) -> None:
    """启动前探测推理端点可达性——不通就直接 fail，避免子进程卡住。"""
    import httpx
    models = getattr(task.request, "models", None) or []
    if not models:
        return  # 没给模型就跳过，让 evalscope 自己报错
    spec = models[0]
    base_url = (spec.api_url or "").rstrip("/").replace("/v1", "")
    if not base_url:
        return  # 没给端点就跳过，让 evalscope 自己报错
    url = base_url + "/v1/models"
    try:
        # 必须 trust_env=False 防止代理劫持本地请求
        with httpx.Client(timeout=5.0, trust_env=False, verify=False) as client:
            resp = client.get(url)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        task.status = "failed"
        task.error_message = (
            f"推理端点不可达: {url} — {exc}\n"
            f"请确认待测模型（如 mock-llm）已启动且端口正确。"
        )
        task.finished_at = time.time()
        raise  # 让外层 except 接住也没事，已设 failed


# ---------------------------------------------------------------- 进度
def _init_progress(task) -> None:
    """初始化进度行总量：catalog 统计；options.limit 按 subset 生效（limit × 子集数）。"""
    options = task.request.options or {}
    limit = options.get("limit")
    try:
        limit = int(limit) if limit else None
    except (TypeError, ValueError):
        limit = None
    for row in task.progress:
        ds = get_dataset(row["eval_name"]) or {}
        total = int(ds.get("total_items") or 0)
        if limit:
            total = limit * max(1, int(ds.get("subsets") or 1))
        row["total_items"] = total
        row["status"] = "running"


def _update_progress(task, out_dir: Path, final: bool = False) -> None:
    """扫描 predictions 目录更新每行的 completed_items。

    文件布局：predictions/<model>/<tag>.jsonl 或 <tag>_<subset>.jsonl（逐条 flush 追加）。
    """
    for row in task.progress:
        pred_dir = out_dir / "predictions" / row["model_name"]
        if not pred_dir.is_dir():
            continue
        files = tag_files(pred_dir, row["eval_name"])
        if files:
            row["completed_items"] = sum(_count_lines(p) for p in files)
            if row["total_items"] == 0 and row["completed_items"] > 0:
                # 总数未知时至少展示非零进度
                row["current_score"] = 0.0
        if final:
            row["status"] = "completed"
            if row["total_items"] > 0:
                row["completed_items"] = min(row["completed_items"], row["total_items"])


def _count_lines(path: Path) -> int:
    total = 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total += 1
    except OSError:
        pass  # Windows 句柄瞬态占用：下次轮询重试
    return total


# ---------------------------------------------------------------- 结果解析
def _parse_results(out_dir: Path) -> list[dict]:
    """解析 reports/<model>/<tag>.json（Report v2）为统一结果行。

    分数必须用 primary_metric_identity 匹配 metrics[].identity 获取，
    不能按列表顺序取第一个；subsets 中 is_aggregate=True 的是派生汇总行，
    生成 domain 行时排除（避免多余的领域得分行）。
    """
    results: list[dict] = []
    for rp in sorted(out_dir.glob("reports/*/*.json")):
        model_name = rp.parent.name
        eval_name = rp.stem
        try:
            raw = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        primary = raw.get("primary_metric_identity")
        metrics = raw.get("metrics") or []
        m = None
        for x in metrics:
            if x.get("identity") == primary:
                m = x
                break
        if m is None and metrics:
            m = metrics[0]  # 兜底：identity 结构漂移时取第一项，detail 里记录 primary 以便排查
        if m is None:
            continue

        es = raw.get("execution_summary") or {}
        total = int(es.get("requested") or 0)
        valid = int(es.get("succeeded") or 0)
        if total == 0:
            total = _count_total_predictions(out_dir, model_name, eval_name)
        results.append({
            "eval_name": eval_name,
            "model_name": model_name,
            "domain": "overall",
            "score": _to_float(m.get("score")),
            "total_count": total,
            "valid_count": valid,
            "detail": {
                "metric": _metric_name(m),
                "macro_score": m.get("macro_score"),
                "primary_identity": primary,
                "requested": es.get("requested"),
                "succeeded": es.get("succeeded"),
                "errored": es.get("errored"),
                "source": "evalscope_report",
            },
        })

        # 分领域行：仅当同一 metric 下非聚合 subset 多于 1 个时才生成
        subs = []
        for cat in (m.get("categories") or []):
            for s in (cat.get("subsets") or []):
                if not s.get("is_aggregate"):
                    subs.append(s)
        if len(subs) > 1:
            for s in subs:
                results.append({
                    "eval_name": eval_name,
                    "model_name": model_name,
                    "domain": str(s.get("name") or ""),
                    "score": _to_float(s.get("score")),
                    "total_count": int(s.get("num") or 0),
                    "valid_count": int(s.get("num") or 0),
                    "detail": {"source": "evalscope_report_subset", "primary_identity": primary},
                })
    return results


def _metric_name(metric: dict) -> str:
    ident = metric.get("legacy_name") or ""
    if not ident:
        raw = metric.get("identity")
        if isinstance(raw, dict):
            ident = str(raw.get("key") or "")
        elif raw is not None:
            ident = str(raw)
    return ident


def _count_total_predictions(out_dir: Path, model_name: str, eval_name: str) -> int:
    pred_dir = out_dir / "predictions" / model_name
    if not pred_dir.is_dir():
        return 0
    return sum(_count_lines(p) for p in tag_files(pred_dir, eval_name))


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _tail(path: Path, limit: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return text[-limit:]
    except Exception:
        return ""


def to_progress_payload(task) -> dict:
    """把内存任务转换为统一 /progress 响应。"""
    total = sum(r["total_items"] for r in task.progress)
    completed = sum(r["completed_items"] for r in task.progress)
    score = task.progress[0]["current_score"] if task.progress else 0.0
    return {
        "service_task_id": task.service_task_id,
        "status": task.status,
        "total_items": total,
        "completed_items": completed,
        "current_score": score,
        "rows": task.progress,
        "error_message": task.error_message,
    }
