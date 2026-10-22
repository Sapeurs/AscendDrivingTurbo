"""启动初始化：默认管理员 + 内置两级分类 seed。"""
from sqlalchemy.orm import Session

from .core.security import hash_password
from .config import settings
from .models import EvalCategory, User

# 内置分类：name 与引擎 adapter 数据集目录中的 category 值对齐
BUILTIN_CATEGORIES = [
    # (name, name_zh, modality, sort_order)
    ("reasoning", "推理", "llm", 10),
    ("knowledge", "知识", "llm", 20),
    ("code", "代码", "llm", 30),
    ("math", "数学", "llm", 40),
    ("instruction-following", "指令遵循", "llm", 50),
    ("hallucination", "幻觉", "llm", 60),
    ("function-calling", "函数调用", "agent", 70),
    ("multi-turn", "多轮对话", "agent", 80),
    ("image-understanding", "图像理解", "vlm", 100),
    ("visual-reasoning", "视觉推理", "vlm", 110),
    ("ocr-and-document", "OCR与文档", "vlm", 120),
    ("speech-recognition", "语音识别", "asr", 200),
]


def seed(db: Session) -> None:
    # 管理员
    if not db.query(User).filter(User.username == settings.default_admin_username).first():
        db.add(User(
            username=settings.default_admin_username,
            password_hash=hash_password(settings.default_admin_password),
            role="admin",
            is_active=True,
        ))

    # 分类 upsert
    for name, name_zh, modality, sort_order in BUILTIN_CATEGORIES:
        cat = db.query(EvalCategory).filter(EvalCategory.name == name).first()
        if cat is None:
            cat = EvalCategory(name=name, name_zh=name_zh, modality=modality,
                               sort_order=sort_order, is_builtin=True)
            db.add(cat)
        else:
            cat.name_zh = name_zh
            cat.modality = modality
            cat.sort_order = sort_order
            cat.is_builtin = True
    db.commit()