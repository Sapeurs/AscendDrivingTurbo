"""Pydantic v2 请求/响应模型。"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import TASK_TYPES


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------- 鉴权 ----------
class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class UserOut(ORMModel):
    id: int
    username: str
    role: str
    is_active: bool
    profile: dict = Field(default_factory=dict)


# ---------- 模型 ----------
class ModelConfigBase(BaseModel):
    model_tag: str
    model_name: str = ""
    model_type: str = "llm"
    api_url: str = ""
    api_key: str = ""
    config: dict = Field(default_factory=dict)


class ModelConfigCreate(ModelConfigBase):
    pass


class ModelConfigUpdate(BaseModel):
    model_name: Optional[str] = None
    model_type: Optional[str] = None
    api_url: Optional[str] = None
    api_key: Optional[str] = None
    config: Optional[dict] = None
    is_active: Optional[bool] = None


class ModelConfigOut(ORMModel):
    id: int
    model_tag: str
    model_name: str
    model_type: str
    api_url: str
    is_active: bool
    is_connected: bool
    last_verified_at: Optional[datetime] = None
    config: dict = Field(default_factory=dict)


# ---------- 分类 ----------
class EvalCategoryCreate(BaseModel):
    name: str
    name_zh: str = ""
    modality: str = "llm"
    sort_order: int = 0


class EvalCategoryUpdate(BaseModel):
    name_zh: Optional[str] = None
    modality: Optional[str] = None
    sort_order: Optional[int] = None
    is_active: Optional[bool] = None


class EvalCategoryOut(ORMModel):
    id: int
    name: str
    name_zh: str
    modality: str
    sort_order: int
    is_builtin: bool
    is_active: bool


# ---------- 评测集 ----------
class EvalDatasetCreate(BaseModel):
    eval_tag: str
    eval_name: str = ""
    eval_type: str = ""
    modality: str = "llm"
    category_id: Optional[int] = None
    data_path: str = ""
    image_path: str = ""
    total_items: int = 0
    judge_type: str = ""
    grader_model: str = ""
    source_type: str = "upload"
    meta: dict = Field(default_factory=dict)


class EvalDatasetOut(ORMModel):
    id: int
    eval_tag: str
    eval_name: str
    eval_type: str
    modality: str
    category_id: Optional[int] = None
    data_path: str
    total_items: int
    judge_type: str
    grader_model: str
    source_type: str
    is_active: bool
    meta: dict = Field(default_factory=dict)


class EvalImportRequest(BaseModel):
    eval_tags: list[str]
    category_id: Optional[int] = None
    category: Optional[str] = None


class EvalBatchToggleRequest(BaseModel):
    eval_tags: list[str]
    is_active: bool


# ---------- 任务 ----------
class TaskCreate(BaseModel):
    task_name: str
    project_name: str = ""
    task_type: Optional[str] = None  # 不传则按评测集自动推断
    model_names: list[str] = Field(default_factory=list)
    eval_names: list[str] = Field(default_factory=list)
    n_threads: int = 1
    mode: str = "default"
    run_immediately: bool = False
    options: dict = Field(default_factory=dict)

    @field_validator("task_type")
    @classmethod
    def _check_task_type(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in TASK_TYPES:
            raise ValueError(f"不支持的 task_type: {v}")
        return v


class TaskOut(ORMModel):
    id: int
    task_name: str
    task_type: str
    status: str
    model_names: list = Field(default_factory=list)
    eval_names: list = Field(default_factory=list)
    engine: str
    service_task_id: Optional[str] = None
    project_name: str
    n_threads: int
    grader_model: str
    mode: str
    created_by: str = ""
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    elapsed_seconds: float
    output_path: str
    error_message: str
    options: dict = Field(default_factory=dict)
    created_at: Optional[datetime] = None
    # 进度汇总（列表接口额外注入，非 ORM 字段）
    progress_total: int = 0
    progress_completed: int = 0
    progress_pct: int = 0
    avg_score: Optional[float] = None


class TaskProgressOut(ORMModel):
    eval_name: str
    model_name: str
    total_items: int
    completed_items: int
    current_score: float
    status: str


# ---------- 结果 ----------
class ResultOut(ORMModel):
    id: int
    task_id: int
    eval_name: str
    model_name: str
    domain: str
    score: float
    total_count: int
    valid_count: int
    detail: dict = Field(default_factory=dict)
    created_at: Optional[datetime] = None


# ---------- 系统设置 ----------
class JudgeSettingUpdate(BaseModel):
    """管理员保存裁判模型配置。"""
    grader_model: str
    params: dict = Field(default_factory=dict)


class JudgeSettingOut(BaseModel):
    grader_model: str = ""
    params: dict = Field(default_factory=dict)
    updated_by: str = ""
    updated_at: Optional[datetime] = None