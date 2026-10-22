"""评测集管理 API（引擎同步、本地上传、两级分类）。"""
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from ..core.engine_proxy.evalscope import EvalScopeProxy
from ..core.engine_proxy.base import EngineError
from ..core.response import ApiCode, fail, ok
from ..database import get_db
from ..models import EvalCategory, EvalDataset
from ..schemas import (
    EvalBatchToggleRequest,
    EvalCategoryCreate,
    EvalCategoryOut,
    EvalCategoryUpdate,
    EvalDatasetCreate,
    EvalDatasetOut,
    EvalImportRequest,
)
from .deps import get_current_user, require_admin

router = APIRouter(prefix="/evals", tags=["evals"])

UPLOAD_DIR = Path("./data/upload")

# 引擎返回的 category 英文 key → 中文名兜底映射（DB 无对应 EvalCategory 时使用）
_CATEGORY_ZH_FALLBACK = {
    "math": "数学", "knowledge": "知识", "code": "代码", "reasoning": "推理",
    "ocr-and-document": "OCR与文档", "visual-reasoning": "视觉推理",
    "speech-recognition": "语音识别", "function-calling": "函数调用",
    "instruction-following": "指令遵循", "long-context": "长文本",
    "summarization": "摘要", "reading-comprehension": "阅读理解",
    "multi-turn": "多轮对话", "hallucination": "幻觉",
    "image-understanding": "图像理解",
}

# 未识别出领域时的兜底分组名（按模态展示）
_MODALITY_ZH = {"llm": "LLM", "vlm": "VLM", "asr": "ASR", "vla": "VLA"}


def _category_by_name(db: Session, name: str) -> int | None:
    if not name:
        return None
    c = db.query(EvalCategory).filter(EvalCategory.name == name).first()
    return c.id if c else None


# ---------------------------------------------------------------- 评测集列表/详情
@router.get("")
def list_evals(
    source: str | None = None,
    category: str | None = None,
    modality: str | None = None,
    search: str | None = None,
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    merged: list[dict] = []

    # 1) 实时从引擎拉取，但只保留管理员已开放的评测集（管理员在「开放管理」中勾选）
    opened = {
        ds.eval_tag
        for ds in db.query(EvalDataset)
        .filter(EvalDataset.source_type.in_(["evalscope", "aisbench"]), EvalDataset.is_active.is_(True))
        .all()
    }
    engine_items: list[dict] = []
    try:
        engine_items = EvalScopeProxy().list_datasets()
    except EngineError:
        engine_items = []
    for d in engine_items:
        d = dict(d)
        if d.get("eval_tag") not in opened:
            continue
        cat_key = d.get("category") or ""
        cat_id = _category_by_name(db, cat_key)
        cat = db.get(EvalCategory, cat_id) if cat_id else None
        cat_name_zh = ""
        if cat:
            cat_name_zh = cat.name_zh or cat.name
        elif cat_key:
            cat_name_zh = _CATEGORY_ZH_FALLBACK.get(cat_key, cat_key)
        if not cat_name_zh:
            # 领域识别不出时按模态兜底分组，避免落到「未分类」
            cat_name_zh = _MODALITY_ZH.get(d.get("modality", "llm"), "")
        merged.append({
            "eval_tag": d.get("eval_tag"), "eval_name": d.get("eval_name", d.get("eval_tag")),
            "modality": d.get("modality", "llm"), "category_id": cat_id,
            "category_name_zh": cat_name_zh,
            "total_items": d.get("total_items", 0),
            "downloaded": d.get("downloaded", False),
            "summary": d.get("summary", ""),
            "tags": d.get("tags", []),
            "requires_judge": d.get("requires_judge", False),
            "source_type": "evalscope", "is_active": True, "meta": d,
        })

    # 2) DB 本地/上传
    locals_ = db.query(EvalDataset).filter(EvalDataset.source_type.notin_(["evalscope", "aisbench"])).all()
    for ds in locals_:
        merged.append(EvalDatasetOut.model_validate(ds).model_dump())

    # 3) 筛选：来源 / 领域分类 / 模态 / 搜索
    if source:
        merged = [d for d in merged if d.get("source_type") == source]
    if category:
        merged = [d for d in merged if d.get("category_id") is not None and str(d.get("category_id")) == str(category)]
    if modality:
        merged = [d for d in merged if d.get("modality") == modality]
    if search:
        kw = search.strip().lower()
        merged = [
            d for d in merged
            if kw in (d.get("eval_name") or "").lower() or kw in (d.get("eval_tag") or "").lower()
        ]

    return ok(merged)


@router.get("/{eval_tag}/download-status")
def download_status(eval_tag: str, _=Depends(get_current_user)):
    """查询评测集下载状态（转发到引擎）。"""
    try:
        data = EvalScopeProxy()._request("GET", f"/datasets/{eval_tag}/status")
        return ok(data)
    except EngineError as exc:
        return fail(ApiCode.INTERNAL_ERROR, f"引擎不可达: {exc}")


@router.post("/{eval_tag}/download")
def download_eval(eval_tag: str, _=Depends(require_admin)):
    """触发评测集下载（转发到引擎，后台执行）。"""
    try:
        data = EvalScopeProxy()._request("POST", f"/datasets/{eval_tag}/download", timeout=30.0)
        return ok(data)
    except EngineError as exc:
        return fail(ApiCode.INTERNAL_ERROR, f"引擎不可达: {exc}")


@router.get("/{eval_tag}/doc")
def eval_doc(eval_tag: str, _=Depends(get_current_user)):
    """评测集官方详细介绍（转发引擎，中文优先）。"""
    try:
        data = EvalScopeProxy()._request("GET", f"/datasets/{eval_tag}/doc")
        return ok(data)
    except EngineError as exc:
        return fail(ApiCode.INTERNAL_ERROR, f"引擎不可达: {exc}")


@router.get("/engine/candidates")
def engine_candidates(db: Session = Depends(get_db), _=Depends(get_current_user)):
    """引擎全量目录 + 开放状态，供「开放管理」组件使用。

    imported 表示 DB 中已有该记录，is_active 表示该记录是否已开放（未导入即未开放）。
    """
    try:
        engine_items = EvalScopeProxy().list_datasets()
    except EngineError:
        engine_items = []
    rows = {
        ds.eval_tag: ds
        for ds in db.query(EvalDataset).filter(EvalDataset.source_type.in_(["evalscope", "aisbench"])).all()
    }
    result = []
    for d in engine_items:
        d = dict(d)
        ds = rows.get(d.get("eval_tag"))
        d["imported"] = ds is not None
        d["is_active"] = bool(ds.is_active) if ds is not None else False
        result.append(d)
    return ok(result)


@router.get("/{eval_tag}")
def get_eval(eval_tag: str, db: Session = Depends(get_db)):
    ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == eval_tag).first()
    if ds is None:
        return fail(ApiCode.NOT_FOUND, "评测集不存在")
    return ok(EvalDatasetOut.model_validate(ds).model_dump())


@router.get("/{eval_tag}/preview")
def preview_eval(eval_tag: str, db: Session = Depends(get_db)):
    ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == eval_tag).first()
    if ds is None:
        return fail(ApiCode.NOT_FOUND, "评测集不存在")
    preview: list[dict] = []
    if ds.data_path:
        p = Path(ds.data_path)
        if p.exists() and p.is_file():
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()[:10]
                preview = [{"line": l} for l in lines]
            except Exception:
                pass
    return ok({"total_items": ds.total_items, "preview": preview, "meta": ds.meta})


# ---------------------------------------------------------------- 同步引擎
@router.post("/sync")
def sync_from_engine(db: Session = Depends(get_db), _=Depends(require_admin)):
    try:
        datasets = EvalScopeProxy().list_datasets()
    except EngineError as exc:
        return fail(ApiCode.INTERNAL_ERROR, f"引擎不可达: {exc}")
    synced = 0
    for d in datasets:
        tag = d.get("eval_tag")
        if not tag:
            continue
        ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == tag).first()
        if ds is None:
            ds = EvalDataset(eval_tag=tag)
            db.add(ds)
        ds.eval_name = d.get("eval_name", tag)
        ds.modality = d.get("modality", "llm")
        ds.total_items = d.get("total_items", 0)
        ds.judge_type = "model" if d.get("requires_judge") else "rule"
        ds.source_type = "evalscope"
        ds.category_id = _category_by_name(db, d.get("category"))
        ds.meta = d
        synced += 1
    db.commit()
    return ok({"synced": synced})


# ---------------------------------------------------------------- 从引擎批量导入
@router.post("/import")
def import_from_engine(req: EvalImportRequest, db: Session = Depends(get_db), _=Depends(require_admin)):
    """把引擎评测集批量导入为本地记录（标记 source_type=evalscope，便于分组/启用控制）。"""
    try:
        engine_items = EvalScopeProxy().list_datasets()
    except EngineError as exc:
        return fail(ApiCode.INTERNAL_ERROR, f"引擎不可达: {exc}")
    by_tag = {d.get("eval_tag"): d for d in engine_items}

    category_id = req.category_id
    if category_id is None and req.category:
        category_id = _category_by_name(db, req.category)

    imported = 0
    for tag in req.eval_tags:
        d = by_tag.get(tag)
        if not d:
            continue
        ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == tag).first()
        if ds is None:
            ds = EvalDataset(eval_tag=tag)
            db.add(ds)
        ds.eval_name = d.get("eval_name", tag)
        ds.modality = d.get("modality", "llm")
        ds.total_items = d.get("total_items", 0)
        ds.judge_type = "model" if d.get("requires_judge") else "rule"
        ds.source_type = "evalscope"
        ds.is_active = True  # 导入即视为「开放」
        ds.category_id = category_id or _category_by_name(db, d.get("category"))
        ds.meta = d
        imported += 1
    db.commit()
    return ok({"imported": imported})


@router.post("/batch-toggle")
def batch_toggle(req: EvalBatchToggleRequest, db: Session = Depends(get_db), _=Depends(require_admin)):
    toggled = 0
    for tag in req.eval_tags:
        ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == tag).first()
        if ds is not None:
            ds.is_active = req.is_active
            toggled += 1
    db.commit()
    return ok({"toggled": toggled})


# ---------------------------------------------------------------- 本地 CRUD
@router.post("")
def create_eval(req: EvalDatasetCreate, db: Session = Depends(get_db), _=Depends(require_admin)):
    if db.query(EvalDataset).filter(EvalDataset.eval_tag == req.eval_tag).first():
        return fail(ApiCode.CONFLICT, f"评测集标识已存在: {req.eval_tag}")
    ds = EvalDataset(**req.model_dump())
    db.add(ds)
    db.commit()
    return ok(EvalDatasetOut.model_validate(ds).model_dump())


@router.delete("/{eval_tag}")
def delete_eval(eval_tag: str, db: Session = Depends(get_db), _=Depends(require_admin)):
    ds = db.query(EvalDataset).filter(EvalDataset.eval_tag == eval_tag).first()
    if ds is None:
        return fail(ApiCode.NOT_FOUND, "评测集不存在")
    db.delete(ds)
    db.commit()
    return ok(None, "已删除")


@router.post("/upload")
def upload_eval(
    file: UploadFile | None = File(None),
    eval_tag: str = Form(""),
    eval_name: str = Form(""),
    modality: str = Form("llm"),
    db: Session = Depends(get_db),
    _=Depends(require_admin),
):
    data_path = ""
    if file is not None:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / file.filename
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        data_path = str(dest.resolve())
    if not eval_tag:
        return fail(ApiCode.BAD_REQUEST, "eval_tag 不能为空")
    ds = EvalDataset(
        eval_tag=eval_tag, eval_name=eval_name, modality=modality,
        source_type="upload", data_path=data_path,
        meta={"filename": file.filename if file else "", "size": file.size if file else 0},
    )
    db.add(ds)
    db.commit()
    return ok(EvalDatasetOut.model_validate(ds).model_dump())


# ---------------------------------------------------------------- 分类
@router.get("/categories/all")
def list_categories(db: Session = Depends(get_db)):
    cats = db.query(EvalCategory).order_by(EvalCategory.sort_order.asc(), EvalCategory.id.asc()).all()
    return ok([EvalCategoryOut.model_validate(c).model_dump() for c in cats])


@router.post("/categories")
def create_category(req: EvalCategoryCreate, db: Session = Depends(get_db), _=Depends(require_admin)):
    if db.query(EvalCategory).filter(EvalCategory.name == req.name).first():
        return fail(ApiCode.CONFLICT, f"分类已存在: {req.name}")
    cat = EvalCategory(**req.model_dump())
    db.add(cat)
    db.commit()
    return ok(EvalCategoryOut.model_validate(cat).model_dump())


@router.put("/categories/{cat_id}")
def update_category(cat_id: int, req: EvalCategoryUpdate, db: Session = Depends(get_db), _=Depends(require_admin)):
    cat = db.get(EvalCategory, cat_id)
    if cat is None:
        return fail(ApiCode.NOT_FOUND, "分类不存在")
    for k, v in req.model_dump(exclude_unset=True).items():
        setattr(cat, k, v)
    db.commit()
    return ok(EvalCategoryOut.model_validate(cat).model_dump())


@router.delete("/categories/{cat_id}")
def delete_category(cat_id: int, db: Session = Depends(get_db), _=Depends(require_admin)):
    cat = db.get(EvalCategory, cat_id)
    if cat is None:
        return fail(ApiCode.NOT_FOUND, "分类不存在")
    if cat.is_builtin:
        return fail(ApiCode.BAD_REQUEST, "内置分类不可删除")
    db.delete(cat)
    db.commit()
    return ok(None, "已删除")