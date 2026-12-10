"""JWT 认证（B3 Day3）：bcrypt 注册/登录 + 双 token + 登录限流。

## 双 token 取舍（清单 21:10 的明写项）

- **access 短效（30min）**：泄露窗口被 TTL 限死——这是"不做 revoke"的
  理由：JWT 签发后无法撤销（签名自证，服务端无状态），泄露的 token
  只能等它过期。把 access TTL 压短 = 把损失窗口压短。
- **refresh 长效（7 天）**：只用来换新 access，不直接访问业务接口——
  它被偷的代价是一个"可续期窗口"，所以它必须只对 /token/refresh 生效
  （本实现用 token_type 字段区分，业务端点只收 access）。
- **revoke/黑名单不做**：黑名单是"规模后方案"——需要每次请求查一次
  Redis（把无状态最大的好处丢掉一半），单实例双实例量级不值得。
  升级触发器：出现"必须立刻踢人"的业务（封号、权限紧急回收）。

## 与 B2 的复用关系

登录限流复用 B2 的 Redis INCR 固定窗口（redis_limiter 的同款思路，
键前缀 b2:login:v1）：同 username 5 次失败锁 15 分钟——防爆破。
首次跨界复用：Redis 已在，没有新组件。

## 今日必答的落点

JWT vs session：JWT 无状态——双实例部署（B2 周六）下任何实例都能验签，
不需要共享 session 存储；代价是签发后无法撤销，只能等过期。
session 需要 sticky 或集中存储（Redis），换来的是服务端可随时踢人。
本项目双实例 + 短 access TTL = 取 JWT 的"无状态"舍"可撤销"。
"""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt as pyjwt

from app.biz.db import load_biz_env

load_biz_env()

# ---------------------------------------------------------------- 配置
JWT_SECRET_ENV = "BIZ_JWT_SECRET"
JWT_ACCESS_TTL_ENV = "BIZ_JWT_ACCESS_TTL_S"
JWT_REFRESH_TTL_ENV = "BIZ_JWT_REFRESH_TTL_S"
BCRYPT_COST_ENV = "BIZ_BCRYPT_COST"

JWT_SECRET: str = os.environ.get(JWT_SECRET_ENV, "") or "dev-secret-change-me"  # noqa: S105
ACCESS_TTL_S: int = int(os.environ.get(JWT_ACCESS_TTL_ENV, "1800"))  # 30min
REFRESH_TTL_S: int = int(os.environ.get(JWT_REFRESH_TTL_ENV, str(7 * 24 * 3600)))  # 7d
BCRYPT_COST: int = int(os.environ.get(BCRYPT_COST_ENV, "12"))

LOGIN_MAX_FAILS: int = 5
LOGIN_LOCK_S: int = 15 * 60
LOGIN_PREFIX = "b2:login:v1"

ALGORITHM = "HS256"


# ---------------------------------------------------------------- 密码
def hash_password(plain: str) -> str:
    """bcrypt（自带盐）。cost 可配（默认 12）——12 约 250ms/次，
    服务端注册/登录各付一次，换取离线暴力破解的成本上台阶。"""
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt(rounds=BCRYPT_COST)).decode()


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode(), hashed.encode())
    except ValueError:
        return False


# ---------------------------------------------------------------- 签发/校验
def _issue(sub: str, role: str, ttl_s: int, token_type: str) -> tuple[str, str]:
    """签发一枚 token。返回 (token, jti)。jti 供未来黑名单方案的锚点。"""
    now = datetime.now(UTC)
    jti = uuid.uuid4().hex
    payload = {
        "sub": sub,
        "role": role,
        "type": token_type,  # access / refresh
        "jti": jti,
        "iat": now,
        "exp": now + timedelta(seconds=ttl_s),
    }
    return pyjwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM), jti


def issue_tokens(sub: str, role: str) -> dict[str, Any]:
    """登录成功后签发双 token：access 短效（业务端点用），refresh 长效（换发用）。"""
    access, access_jti = _issue(sub, role, ACCESS_TTL_S, "access")
    refresh, refresh_jti = _issue(sub, role, REFRESH_TTL_S, "refresh")
    return {
        "access_token": access,
        "refresh_token": refresh,
        "token_type": "bearer",
        "expires_in": ACCESS_TTL_S,
        "jti": access_jti,
    }


def decode_token(token: str, *, expected_type: str = "access") -> dict[str, Any]:
    """校验 + 解码。三种失败统一抛 TokenError（子类区分语义，路由转 401）。

    - 过期 → jwt.ExpiredSignatureError → 401 + WWW-Authenticate: Bearer
    - 类型不符（拿 refresh 打业务端点）→ TokenError
    - 签名/格式错 → TokenError
    """
    try:
        payload = pyjwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])
    except pyjwt.ExpiredSignatureError as exc:
        raise TokenError("token 已过期") from exc
    except pyjwt.InvalidTokenError as exc:
        raise TokenError("token 无效") from exc
    if payload.get("type") != expected_type:
        raise TokenError(f"需要 {expected_type} 类型的 token")
    return payload


class TokenError(Exception):
    """token 校验失败的统一出口（路由层转 401 + WWW-Authenticate）。"""


# ---------------------------------------------------------------- 登录限流（复用 B2 Redis INCR）
def _login_fail_key(username: str) -> str:
    """失败计数键（计数达 LOGIN_MAX_FAILS 才构成锁定）。"""
    digest = hashlib.sha256(username.encode()).hexdigest()[:16]
    return f"{LOGIN_PREFIX}:fail:{digest}"


def login_locked_remaining(redis_client, username: str) -> int:
    """该 username 剩余锁定秒数（0 = 未锁）。

    锁定 = 失败计数键存在**且计数 ≥ LOGIN_MAX_FAILS**。
    坑（实测）：只看键是否存在会把"失败过 1 次"的用户判成锁定——
    计数与锁定是两个状态，前者累积、后者跨界才成立。
    """
    key = _login_fail_key(username)
    count = redis_client.get(key)
    if count is None or int(count) < LOGIN_MAX_FAILS:
        return 0
    ttl = redis_client.pttl(key)
    return max(0, int(ttl / 1000)) if ttl and ttl > 0 else 0


def record_login_fail(redis_client, username: str) -> bool:
    """记一次失败。返回 True = 跨界（本次失败触发锁定）。

    复用 B2 的竞态修法：INCR 与 EXPIRE 在同一段逻辑里——首次失败立即
    挂 TTL（Lua 级原子性这里用不了同步客户端脚本，改用「计数 + 首次
    PEXPIRE」的次优实现：窗口起点=第一次失败，竞态窗口仅存在于
    首次 INCR 与 PEXPIRE 之间的毫秒级间隙，且自愈逻辑与 B2 同款）。
    """
    key = _login_fail_key(username)
    count = int(redis_client.incr(key))
    ttl = redis_client.pttl(key)
    if ttl == -1:  # 永生键自愈（B2 Day1 实验的 -1 场景）
        redis_client.pexpire(key, LOGIN_LOCK_S * 1000)
    return count >= LOGIN_MAX_FAILS


def reset_login_fails(redis_client, username: str) -> None:
    """登录成功清零（防爆破的正确语义：失败计数只惩罚失败）。"""
    redis_client.delete(_login_fail_key(username))


# ---------------------------------------------------------------- 注册/登录（service 层）
def register_user(conn, username: str, password: str, *, role: str = "user") -> int:
    """注册。用户名重复抛 ValueError（路由转 409）。"""
    cur = conn.cursor()
    cur.execute("SELECT id FROM users WHERE username = %s", (username,))
    if cur.fetchone():
        raise ValueError(f"用户名已存在：{username}")
    cur.execute(
        "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s)",
        (username, hash_password(password), role),
    )
    conn.commit()
    return int(cur.lastrowid)


def login_user(conn, redis_client, username: str, password: str) -> dict[str, Any]:
    """登录全链路：锁定检查 → 验密 → 签发双 token。失败统一同 message
    （与 B1 的 401 一致性同款：不给爆破者"用户名存在与否"的 oracle）。"""
    locked = login_locked_remaining(redis_client, username)
    if locked > 0:
        raise PermissionError(f"账号已锁定，请 {max(1, locked // 60 + 1)} 分钟后重试")

    cur = conn.cursor()
    cur.execute("SELECT id, password_hash, role FROM users WHERE username = %s", (username,))
    row = cur.fetchone()
    if row is None or not verify_password(password, row[1]):
        crossed = record_login_fail(redis_client, username)
        msg = "用户名或密码错误"
        if crossed:
            msg += f"；失败次数达 {LOGIN_MAX_FAILS} 次，账号锁定 {LOGIN_LOCK_S // 60} 分钟"
        raise ValueError(msg)
    reset_login_fails(redis_client, username)
    return issue_tokens(sub=username, role=row[2])


__all__ = [
    "ACCESS_TTL_S",
    "BCRYPT_COST",
    "JWT_SECRET",
    "LOGIN_MAX_FAILS",
    "REFRESH_TTL_S",
    "TokenError",
    "decode_token",
    "hash_password",
    "issue_tokens",
    "login_locked_remaining",
    "login_user",
    "record_login_fail",
    "register_user",
    "reset_login_fails",
    "verify_password",
]
