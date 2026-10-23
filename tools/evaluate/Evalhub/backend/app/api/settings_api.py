"""系统设置 API：裁判模型等系统级配置（管理员管理，全员只读）。"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..core.response import ApiCode, fail, ok
from ..database import get_db
from ..models import ModelConfig, SystemSetting
from ..schemas import JudgeSettingOut, JudgeSettingUpdate
from .deps import get_current_user, require_admin

router = APIRouter(prefix="/settings", tags=["settings"])

JUDGE_KEY = "judge"


def _to_out(setting: SystemSetting | None) -> JudgeSettingOut:
    if setting is None:
        return JudgeSettingOut()
    return JudgeSettingOut(
        grader_model=setting.value.get("grader_model", ""),
        params=setting.value.get("params", {}),
        updated_by=setting.updated_by,
        updated_at=setting.updated_at,
    )


@router.get("/judge")
def get_judge_setting(db: Session = Depends(get_db), _=Depends(get_current_user)):
    setting = db.query(SystemSetting).filter(SystemSetting.key == JUDGE_KEY).first()
    return ok(_to_out(setting).model_dump())


@router.put("/judge")
def update_judge_setting(req: JudgeSettingUpdate, db: Session = Depends(get_db), user=Depends(require_admin)):
    mc = db.query(ModelConfig).filter(ModelConfig.model_tag == req.grader_model).first()
    if mc is None:
        return fail(ApiCode.NOT_FOUND, f"模型不存在: {req.grader_model}")
    if mc.model_type != "llm":
        return fail(ApiCode.BAD_REQUEST, f"裁判模型必须是 llm 类型: {req.grader_model}")
    if not mc.is_active:
        return fail(ApiCode.BAD_REQUEST, f"模型已停用: {req.grader_model}")

    setting = db.query(SystemSetting).filter(SystemSetting.key == JUDGE_KEY).first()
    value = {"grader_model": req.grader_model, "params": req.params}
    if setting is None:
        setting = SystemSetting(key=JUDGE_KEY, value=value, updated_by=user.username)
        db.add(setting)
    else:
        setting.value = value
        setting.updated_by = user.username
    db.commit()
    return ok(_to_out(setting).model_dump(), "已保存")
