"""JWT 端点（B3 Day3）：/register、/login、/token/refresh、/me。

与 B1 X-API-Key 的关系：API Key 是"共享秘密"模型（服务间/脚本调用），
JWT 是"签名自证"模型（用户登录）——两套并存，JWT 端点走 Bearer，
不影响既有 API-Key 端点。

401 形状与 W12 契约对齐：WWW-Authenticate: Bearer + 统一错误体
（AppError → errors.py 的四字段形状），过期/无效/类型错三种失败
同形状不同 message。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header
from pymysql import Connection

from app.biz import auth
from app.biz.auth import TokenError
from app.biz.redis_client import get_redis_sync
from app.core.errors import AppError

router = APIRouter(prefix="/api/v2/auth", tags=["auth"])


def _conn() -> Connection:
    from scripts.seed_contracts import _connect  # 同一套连接参数解析

    return _connect()


def _redis():
    return get_redis_sync()


@router.post("/register", status_code=201)
def register(payload: dict[str, Any]) -> dict[str, Any]:
    """注册（bcrypt cost=12 可配）。用户名重复 409。"""
    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""
    if not username or len(password) < 8:
        raise AppError(
            code="INVALID_INPUT",
            message="username 必填、password 至少 8 位",
            status_code=422,
        )
    try:
        conn = _conn()
        try:
            uid = auth.register_user(conn, username, password)
        finally:
            conn.close()
    except ValueError as exc:
        raise AppError(code="DUPLICATE_USERNAME", message=str(exc), status_code=409) from exc
    return {"id": uid, "username": username}


@router.post("/login")
def login(payload: dict[str, Any]) -> dict[str, Any]:
    """登录：验密 + 签发双 token。失败 401（同 message 防爆破 oracle）。"""
    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""
    if not username or not password:
        raise AppError(code="INVALID_INPUT", message="username 与 password 必填", status_code=422)
    try:
        conn = _conn()
        try:
            return auth.login_user(conn, _redis(), username, password)
        finally:
            conn.close()
    except PermissionError as exc:
        # 账号锁定：429（同限流语义——重试无意义，给 Retry-After）
        raise AppError(
            code="ACCOUNT_LOCKED",
            message=str(exc),
            status_code=429,
            headers={"Retry-After": str(auth.LOGIN_LOCK_S)},
        ) from exc
    except ValueError as exc:
        # 凭据错误：401 + WWW-Authenticate（与过期同形状）
        raise AppError(
            code="UNAUTHORIZED",
            message=str(exc),
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.post("/token/refresh")
def refresh(authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    """刷新流：refresh token 换新 access。type 门禁在 decode 层。"""
    if not authorization or not authorization.startswith("Bearer "):
        raise AppError(
            code="UNAUTHORIZED",
            message="缺少 Bearer refresh token",
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    try:
        payload = auth.decode_token(token, expected_type="refresh")
    except TokenError as exc:
        raise AppError(
            code="UNAUTHORIZED",
            message=str(exc),
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return auth.issue_tokens(sub=payload["sub"], role=payload.get("role", "user"))


@router.get("/me")
def me(authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    """业务端点示例：只收 access token。过期/无效 → 401 + WWW-Authenticate。"""
    if not authorization or not authorization.startswith("Bearer "):
        raise AppError(
            code="UNAUTHORIZED",
            message="缺少 Bearer access token",
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    try:
        payload = auth.decode_token(token, expected_type="access")
    except TokenError as exc:
        raise AppError(
            code="UNAUTHORIZED",
            message=str(exc),
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return {"sub": payload["sub"], "role": payload["role"], "jti": payload["jti"]}
