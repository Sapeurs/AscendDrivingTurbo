"""主控后端应用入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import auth, dashboard, evals, models_api, results, settings_api, tasks
from .core import task_manager
from .database import Base, SessionLocal, engine
from .seed import seed

API_PREFIX = "/api/v1"


def _migrate_sqlite(engine) -> None:
    """对已存在的 SQLite 库做轻量补列/数据迁移（create_all 不会 ALTER 已有表）。"""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(eval_tasks)")]
        if "created_by" not in cols:
            conn.exec_driver_sql("ALTER TABLE eval_tasks ADD COLUMN created_by VARCHAR(64) DEFAULT ''")
        # 物理隔离迁移：停用旧 AISBench 引擎导入的评测集行（幂等；引擎现为 EvalScope）
        conn.exec_driver_sql("UPDATE eval_datasets SET is_active = 0 WHERE source_type = 'aisbench'")

        # 迁移：为 eval_tasks 表添加 AUTOINCREMENT（SQLite 不支持 ALTER，需重建表）
        # 不加 AUTOINCREMENT 时 SQLite 用 max(id)+1 算法，删除后 ID 会被复用
        schema_row = conn.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='eval_tasks'"
        ).fetchone()
        if schema_row and "AUTOINCREMENT" not in schema_row[0]:
            conn.exec_driver_sql("ALTER TABLE eval_tasks RENAME TO eval_tasks_old")
            conn.exec_driver_sql(
                "CREATE TABLE eval_tasks ("
                "id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,"
                "task_name VARCHAR(255) DEFAULT '',"
                "task_type VARCHAR(16) DEFAULT 'llm',"
                "status VARCHAR(16) DEFAULT 'pending',"
                "model_names JSON DEFAULT '[]',"
                "eval_names JSON DEFAULT '[]',"
                "engine VARCHAR(64) DEFAULT '',"
                "service_task_id VARCHAR(128),"
                "project_name VARCHAR(128) DEFAULT '',"
                "n_threads INTEGER DEFAULT 1,"
                "grader_model VARCHAR(128) DEFAULT '',"
                "mode VARCHAR(32) DEFAULT 'default',"
                "created_by VARCHAR(64) DEFAULT '',"
                "started_at DATETIME,"
                "finished_at DATETIME,"
                "elapsed_seconds FLOAT DEFAULT 0.0,"
                "output_path VARCHAR(512) DEFAULT '',"
                "error_message TEXT DEFAULT '',"
                "options JSON DEFAULT '{}',"
                "created_at DATETIME DEFAULT (CURRENT_TIMESTAMP),"
                "updated_at DATETIME DEFAULT (CURRENT_TIMESTAMP)"
                ")"
            )
            conn.exec_driver_sql(
                "INSERT INTO eval_tasks SELECT * FROM eval_tasks_old"
            )
            conn.exec_driver_sql("DROP TABLE eval_tasks_old")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 建表 + 轻量迁移 + seed
    Base.metadata.create_all(bind=engine)
    _migrate_sqlite(engine)
    db = SessionLocal()
    try:
        seed(db)
        # 服务重启时恢复 running 任务
        task_manager.recover_running_tasks(db)
    finally:
        db.close()
    yield


app = FastAPI(title="EvalHub 模型评测平台", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for r in (auth.router, dashboard.router, tasks.router, results.router, models_api.router, evals.router, settings_api.router):
    app.include_router(r, prefix=API_PREFIX)


@app.get(f"{API_PREFIX}/health")
def health():
    return {"code": 200, "message": "ok", "data": {"status": "healthy"}}