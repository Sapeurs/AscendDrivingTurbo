"""ORM 模型（8 张核心表 + 1 张可选对比快照表）。

设计原则：只把会被查询/筛选/索引/外键关联的字段建为真实列，
易变内容收敛进 JSON 列（config / meta / options / detail）。
"""
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(16), default="user")  # admin / user
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    profile: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class ModelConfig(Base):
    __tablename__ = "model_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_tag: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), default="")
    model_type: Mapped[str] = mapped_column(String(16), default="llm")  # llm / vlm / asr
    api_url: Mapped[str] = mapped_column(String(512), default="")
    api_key: Mapped[str] = mapped_column(String(512), default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_connected: Mapped[bool] = mapped_column(Boolean, default=False)
    last_verified_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class EvalCategory(Base):
    __tablename__ = "eval_categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name_zh: Mapped[str] = mapped_column(String(64), default="")
    modality: Mapped[str] = mapped_column(String(16), default="llm")  # llm/vlm/asr/vla
    sort_order: Mapped[int] = mapped_column(Integer, default=0)
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class EvalDataset(Base):
    __tablename__ = "eval_datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    eval_tag: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    eval_name: Mapped[str] = mapped_column(String(255), default="")
    eval_type: Mapped[str] = mapped_column(String(32), default="")
    modality: Mapped[str] = mapped_column(String(16), default="llm")
    category_id: Mapped[Optional[int]] = mapped_column(ForeignKey("eval_categories.id"), nullable=True)
    data_path: Mapped[str] = mapped_column(String(512), default="")
    image_path: Mapped[str] = mapped_column(String(512), default="")
    total_items: Mapped[int] = mapped_column(Integer, default=0)
    judge_type: Mapped[str] = mapped_column(String(32), default="")
    grader_model: Mapped[str] = mapped_column(String(128), default="")
    source_type: Mapped[str] = mapped_column(String(64), default="upload")  # 引擎标识 / upload
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)

    category: Mapped[Optional["EvalCategory"]] = relationship()


class EvalTask(Base):
    __tablename__ = "eval_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    task_name: Mapped[str] = mapped_column(String(255), default="")
    task_type: Mapped[str] = mapped_column(String(16), default="llm")  # llm/vlm/asr/simulation/human_eval
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    # pending / running / paused / completed / failed / cancelled
    model_names: Mapped[list] = mapped_column(JSON, default=list)
    eval_names: Mapped[list] = mapped_column(JSON, default=list)
    engine: Mapped[str] = mapped_column(String(64), default="")
    service_task_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    project_name: Mapped[str] = mapped_column(String(128), default="")
    n_threads: Mapped[int] = mapped_column(Integer, default=1)
    grader_model: Mapped[str] = mapped_column(String(128), default="")
    mode: Mapped[str] = mapped_column(String(32), default="default")
    created_by: Mapped[str] = mapped_column(String(64), default="")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    elapsed_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    output_path: Mapped[str] = mapped_column(String(512), default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class TaskProgress(Base):
    __tablename__ = "task_progress"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("eval_tasks.id"), index=True, nullable=False)
    eval_name: Mapped[str] = mapped_column(String(128), default="")
    model_name: Mapped[str] = mapped_column(String(128), default="")
    total_items: Mapped[int] = mapped_column(Integer, default=0)
    completed_items: Mapped[int] = mapped_column(Integer, default=0)
    current_score: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="pending")


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("eval_tasks.id"), index=True, nullable=False)
    eval_name: Mapped[str] = mapped_column(String(128), default="")
    model_name: Mapped[str] = mapped_column(String(128), default="")
    domain: Mapped[str] = mapped_column(String(64), default="overall")  # overall 为聚合行
    score: Mapped[float] = mapped_column(Float, default=0.0)
    total_count: Mapped[int] = mapped_column(Integer, default=0)
    valid_count: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaskLog(Base):
    __tablename__ = "task_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("eval_tasks.id"), index=True, nullable=False)
    log_level: Mapped[str] = mapped_column(String(16), default="info")
    message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


# 任务类型全集：llm/vlm/asr 由数据集模态自动推断；simulation/human_eval 为显式类型。
TASK_TYPES = ("llm", "vlm", "asr", "agent", "simulation", "human_eval")


class ResultCompare(Base):
    __tablename__ = "result_compares"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    compare_name: Mapped[str] = mapped_column(String(255), default="")
    task_ids: Mapped[list] = mapped_column(JSON, default=list)
    compare_data: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class SystemSetting(Base):
    """系统级配置（key-value）：如裁判模型（key='judge'）。"""

    __tablename__ = "system_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    value: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_by: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)