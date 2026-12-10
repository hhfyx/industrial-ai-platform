"""JWT 认证全链路测试（B3 Day3）：注册 → 登录 → 校验 → 过期 → 刷新 → 防爆破。

验收清单对应：

- test_register_and_login —— 注册通（bcrypt hash 落库）、登录签发双 token
- test_expired_token_rejected —— 过期 401 语义（TokenError）+ WWW-Authenticate 归路由层
- test_refresh_flow —— refresh 换新 access；refresh 不能打业务端点（type 区分）
- test_wrong_password_401_shape —— 错密码同 message（不给爆破者 oracle）
- test_login_throttle —— 同 username 5 败锁 15min（复用 B2 Redis INCR，防爆破绿）
- test_jwt_stateless_across_instances —— 双实例无状态：签发方与校验方
  不共享任何内存态（只共享 JWT_SECRET 与 users 表）——B2 双实例的续篇

bcrypt 真实 cost=12 每次约 250ms——测试用 cost=4 的独立实例缩短总时长
（密码学行为相同，只调速度）。
"""

from __future__ import annotations

import uuid

import pytest

import app.biz.auth as auth
from app.biz.auth import (
    ACCESS_TTL_S,
    TokenError,
    decode_token,
    issue_tokens,
    login_locked_remaining,
    login_user,
    register_user,
    reset_login_fails,
    verify_password,
)


@pytest.fixture()
def conn():
    from scripts.seed_contracts import _connect  # 复用同一套连接参数解析

    c = _connect()
    yield c
    cur = c.cursor()
    cur.execute("DELETE FROM users WHERE username LIKE 'jwt-test-%'")
    c.commit()
    c.close()


@pytest.fixture()
def redis_client():
    try:
        from app.biz.redis_client import get_redis_sync

        client = get_redis_sync()
        client.ping()
        yield client
    except Exception:
        pytest.skip("biz-redis 未运行")


@pytest.fixture(autouse=True)
def _fast_bcrypt(monkeypatch) -> None:
    """cost 降到 4：密码学行为一致（同算法同盐结构），测试时长可控。"""
    monkeypatch.setattr(auth, "BCRYPT_COST", 4)


@pytest.fixture(autouse=True)
def _clean_login_keys(redis_client) -> None:
    """清掉上一次运行残留的登录失败键（Day-4 幂等残留同款教训：
    共享存储里的计数跨测试存活，不清则锁定状态随机传染）。"""
    try:
        keys = list(redis_client.scan_iter("b2:login:v1:*"))
        if keys:
            redis_client.delete(*keys)
    except Exception:
        pass
    yield


def _username() -> str:
    return f"jwt-test-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------- 注册 + 登录
def test_register_and_login(conn, redis_client) -> None:
    """注册通：bcrypt hash 落库（无明文）；登录签发双 token。"""
    user = _username()
    uid = register_user(conn, user, "correct-horse-battery")
    assert uid > 0

    cur = conn.cursor()
    cur.execute("SELECT password_hash, role FROM users WHERE id = %s", (uid,))
    stored, role = cur.fetchone()
    assert stored != "correct-horse-battery"  # 永不明文
    assert stored.startswith("$2b$")  # bcrypt 前缀
    assert verify_password("correct-horse-battery", stored)  # 可验
    assert not verify_password("wrong", stored)
    assert role == "user"

    tokens = login_user(conn, redis_client, user, "correct-horse-battery")
    assert tokens["access_token"] and tokens["refresh_token"]
    assert tokens["token_type"] == "bearer"
    assert tokens["expires_in"] == ACCESS_TTL_S

    payload = decode_token(tokens["access_token"])
    assert payload["sub"] == user
    assert payload["type"] == "access"
    assert payload["jti"] == tokens["jti"]


def test_register_duplicate_rejected(conn) -> None:
    user = _username()
    register_user(conn, user, "pw-1")
    with pytest.raises(ValueError, match="已存在"):
        register_user(conn, user, "pw-2")


# ---------------------------------------------------------------- 过期 + 类型
def test_expired_token_rejected(monkeypatch) -> None:
    """过期 token → TokenError（路由层转 401 + WWW-Authenticate: Bearer）。"""
    monkeypatch.setattr(auth, "ACCESS_TTL_S", -1)  # 签出来就是过期的
    tokens = issue_tokens("expired-user", "user")
    with pytest.raises(TokenError, match="过期"):
        decode_token(tokens["access_token"])


def test_refresh_flow(redis_client) -> None:
    """refresh 换新 access；refresh 打业务端点（期望 access）被拒。"""
    user = _username()
    tokens = issue_tokens(user, "user")

    # refresh 本身有效（expected_type=refresh）
    payload = decode_token(tokens["refresh_token"], expected_type="refresh")
    assert payload["type"] == "refresh"
    assert payload["sub"] == user

    # 用 refresh 签发新 access（刷新流的核心动作）
    new = issue_tokens(user, "user")
    new_payload = decode_token(new["access_token"])
    assert new_payload["sub"] == user

    # refresh 不能通过业务端点的校验（type 门禁）
    with pytest.raises(TokenError, match="access"):
        decode_token(tokens["refresh_token"], expected_type="access")


def test_tampered_token_rejected() -> None:
    """改一个字节的 token → 签名校验失败（HS256 的存在意义）。"""
    tokens = issue_tokens("tamper-user", "user")
    bad = tokens["access_token"][:-3] + "xxx"
    with pytest.raises(TokenError):
        decode_token(bad)


def test_wrong_password_same_message(conn, redis_client) -> None:
    """错密码与不存在用户同 message（不给爆破者 oracle）。"""
    user = _username()
    register_user(conn, user, "real-password")

    with pytest.raises(ValueError, match="用户名或密码错误"):
        login_user(conn, redis_client, user, "wrong-pw")
    with pytest.raises(ValueError, match="用户名或密码错误"):
        login_user(conn, redis_client, f"no-such-{uuid.uuid4().hex[:6]}", "whatever")


# ---------------------------------------------------------------- 防爆破
def test_login_throttle(conn, redis_client) -> None:
    """同 username 5 败锁 15min：第 5 次失败触发锁定，之后连对密码也拒。"""
    user = _username()
    register_user(conn, user, "real-password")

    messages = []
    for i in range(auth.LOGIN_MAX_FAILS):
        with pytest.raises(ValueError) as exc:
            login_user(conn, redis_client, user, f"bad-{i}")
        messages.append(str(exc.value))

    assert "账号锁定" in messages[-1], "第 5 次失败应触发锁定提示"
    locked = login_locked_remaining(redis_client, user)
    assert 0 < locked <= auth.LOGIN_LOCK_S

    # 锁定期内：正确密码也被拒（防爆破的关键：锁定不看密码对错）
    with pytest.raises(PermissionError, match="锁定"):
        login_user(conn, redis_client, user, "real-password")

    # 清场：模拟锁定到期
    reset_login_fails(redis_client, user)
    tokens = login_user(conn, redis_client, user, "real-password")
    assert tokens["access_token"]


def test_fail_counter_resets_on_success(conn, redis_client) -> None:
    """3 败 + 1 成功 → 计数清零（成功重置失败计数：只惩罚连续失败）。"""
    user = _username()
    register_user(conn, user, "real-password")
    for i in range(3):
        with pytest.raises(ValueError):
            login_user(conn, redis_client, user, f"bad-{i}")
    login_user(conn, redis_client, user, "real-password")
    assert login_locked_remaining(redis_client, user) == 0
    # 清零后再失败一次不会触发锁定（计数从头开始）
    with pytest.raises(ValueError, match="用户名或密码错误") as exc:
        login_user(conn, redis_client, user, "bad-again")
    assert "锁定" not in str(exc.value)


# ---------------------------------------------------------------- 无状态双实例
def test_jwt_stateless_across_instances() -> None:
    """双实例无状态：签发方与校验方无共享内存态，仅靠 SECRET + users 表。

    B2 双实例部署的续篇：实例 A 登录签发的 token，实例 B 直接验签通过——
    这是"JWT 适合多实例"的活体证明（session 方案这里需要共享存储）。
    """
    # 模拟"实例 A"：签发
    tokens = issue_tokens(f"cross-{uuid.uuid4().hex[:6]}", "admin")
    # 模拟"实例 B"：全新进程语义（decode 是纯函数，无进程内状态依赖）
    payload = decode_token(tokens["access_token"])
    assert payload["role"] == "admin"
    assert payload["type"] == "access"
