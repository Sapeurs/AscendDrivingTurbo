"""EvalScope adapter 微服务：把 evalscope run_task 暴露为统一引擎 REST 接口。

注：此接口是「主控 → 引擎」的内部微服务协议，返回裸 JSON（不套 {code,message,data}），
    统一响应包装只用于主控面向前端的 API。
"""
import threading

from fastapi import FastAPI, HTTPException

from . import evalscope_runner as runner
from .catalog_meta import get_doc
from .registry import (
    DATASETS,
    registry,
    get_dataset,
    get_download_status,
    check_dataset_downloaded,
    parse_and_download,
)
from .schemas import TaskCreateRequest

app = FastAPI(title="EvalScope Engine Adapter", version="2.0.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine_kind": "evalscope",
        "evalscope_available": runner._available(),
    }


@app.get("/datasets")
def list_datasets():
    """返回评测集列表，每次请求时动态刷新 downloaded 字段。"""
    refreshed = []
    for d in DATASETS:
        d = dict(d)
        d["downloaded"] = check_dataset_downloaded(d["eval_tag"])
        refreshed.append(d)
    return {"datasets": refreshed}


@app.get("/datasets/{eval_tag}/doc")
def dataset_doc(eval_tag: str):
    """评测集官方详细介绍（中文优先，缺失回退英文），供前端详情抽屉渲染。"""
    doc = get_doc(eval_tag)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"未知评测集: {eval_tag}")
    return doc


@app.get("/datasets/{eval_tag}/status")
def dataset_status(eval_tag: str):
    """检查评测集下载状态。"""
    ds = get_dataset(eval_tag)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"未知评测集: {eval_tag}")
    downloaded = check_dataset_downloaded(eval_tag)
    dl_status = get_download_status(eval_tag)
    return {
        "eval_tag": eval_tag,
        "downloaded": downloaded,
        "download_status": dl_status["status"],
        "download_message": dl_status["message"],
        "download_progress": dl_status.get("progress", 0),
    }


@app.post("/datasets/{eval_tag}/download")
def download_dataset(eval_tag: str):
    """触发评测集预下载（后台执行，借 evalscope 官方加载器写入 ModelScope 缓存）。"""
    ds = get_dataset(eval_tag)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"未知评测集: {eval_tag}")

    # 已在下载中
    current = get_download_status(eval_tag)
    if current["status"] == "downloading":
        return {"status": "already_downloading", "message": current["message"]}

    # 已下载（marker 就绪）
    if check_dataset_downloaded(eval_tag):
        return {"status": "already_downloaded", "message": "数据集已下载"}

    # 后台执行下载
    t = threading.Thread(target=parse_and_download, args=(eval_tag,), daemon=True)
    t.start()
    return {"status": "download_started", "message": "下载已启动"}


@app.post("/tasks")
def create_task(req: TaskCreateRequest):
    if not req.models:
        raise HTTPException(status_code=400, detail="models 不能为空")
    if not req.eval_tags:
        raise HTTPException(status_code=400, detail="eval_tags 不能为空")
    # 校验评测集存在（引擎侧）
    for tag in req.eval_tags:
        if get_dataset(tag) is None:
            raise HTTPException(status_code=400, detail=f"未知评测集: {tag}")
    # 预检数据下载：未下载直接快速失败，避免任务冷启动数分钟后才报缺数据
    for tag in req.eval_tags:
        if not check_dataset_downloaded(tag):
            raise HTTPException(status_code=400, detail=f"评测集未下载: {tag}，请先在数据集页面下载")
    task = registry.new_task(req)
    runner.launch(task)
    return {"service_task_id": task.service_task_id}


@app.get("/tasks/{service_task_id}/progress")
def get_progress(service_task_id: str):
    task = registry.get(service_task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return runner.to_progress_payload(task)


@app.post("/tasks/{service_task_id}/pause")
def pause(service_task_id: str):
    task = _require(service_task_id)
    runner.pause(service_task_id)
    task.status = "paused"
    return {"status": task.status}


@app.post("/tasks/{service_task_id}/resume")
def resume(service_task_id: str):
    task = _require(service_task_id)
    runner.resume(service_task_id)
    task.status = "running"
    return {"status": task.status}


@app.post("/tasks/{service_task_id}/cancel")
def cancel(service_task_id: str):
    task = _require(service_task_id)
    runner.cancel(service_task_id)
    task.status = "cancelled"
    return {"status": task.status}


@app.delete("/tasks/{service_task_id}")
def delete_task(service_task_id: str):
    """删除引擎侧任务数据：清理内存注册 + 强制删除输出目录（含被占用的日志文件）。"""
    task = registry.get(service_task_id)
    # 先取消（如果还在运行）
    if task and task.status in ("running", "paused"):
        runner.cancel(service_task_id)
    # 从内存注册表中移除
    registry.remove(service_task_id)
    # 强制删除输出目录
    import shutil
    from pathlib import Path
    if task and task.output_path:
        out_dir = Path(task.output_path)
        if out_dir.exists():
            # 改名后删除，绕过文件句柄占用
            tmp = out_dir.parent / f"_del_{out_dir.name}"
            try:
                out_dir.rename(tmp)
                shutil.rmtree(tmp, ignore_errors=True)
            except Exception:
                # 改名也失败，直接 force 删
                shutil.rmtree(out_dir, ignore_errors=True)
    return {"status": "deleted"}


@app.get("/tasks/{service_task_id}/results")
def get_results(service_task_id: str):
    task = _require(service_task_id)
    return {"status": task.status, "results": task.results, "error_message": task.error_message}


@app.get("/tasks/{service_task_id}/items/{eval_name}")
def get_task_items(
    service_task_id: str, eval_name: str,
    offset: int = 0, limit: int = 50, correct: str = "all", subset: str = "",
):
    """某评测集的逐条明细（题目/参考答案/模型输出/评测过程/判定），支持按判定/子集筛选与分页。"""
    task = _require(service_task_id)
    from .detail_reader import read_items
    return read_items(task, eval_name, offset, limit, correct, subset)


def _require(service_task_id: str):
    task = registry.get(service_task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task
