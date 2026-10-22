"""鉴权路由。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..core.response import ApiCode, fail, ok
from ..core.security import create_access_token, verify_password
from ..database import get_db
from ..models import User
from ..schemas import LoginRequest, TokenResponse, UserOut
from .deps import get_current_user

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == req.username).first()
    if user is None or not verify_password(req.password, user.password_hash):
        return fail(ApiCode.UNAUTHORIZED, "用户名或密码错误")
    if not user.is_active:
        return fail(ApiCode.FORBIDDEN, "用户已被禁用")
    token = create_access_token(user.username)
    return ok(TokenResponse(
        access_token=token, username=user.username, role=user.role,
    ).model_dump())


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return ok(UserOut.model_validate(user).model_dump())