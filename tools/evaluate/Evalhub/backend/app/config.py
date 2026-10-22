"""应用配置。"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # 数据库
    database_url: str = "sqlite:///./evalhub.db"

    # JWT
    secret_key: str = "change-me-in-production-please-use-a-long-random-string"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24

    # 默认管理员（首次启动 seed）
    default_admin_username: str = "admin"
    default_admin_password: str = "admin123"

    # 引擎微服务地址（EvalScope adapter），可通过环境变量覆盖
    engine_base_url: str = "http://127.0.0.1:8002"

    # 任务轮询与并发上限
    poll_interval_seconds: float = 3.0
    max_concurrent_tasks: int = 4

    class Config:
        env_file = ".env"
        env_prefix = "EVALHUB_"


settings = Settings()