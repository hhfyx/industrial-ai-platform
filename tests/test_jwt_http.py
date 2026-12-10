"""JWT 端点 HTTP 层测试（B3 Day3）：全链路 + 401 形状（TestClient，无真网络）。"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _user() -> tuple[str, str]:
    return f"jwt-http-{uuid.uuid4().hex[:8]}", "p@ssw0rd-12chars"


def test_full_chain_register_login_me(client: TestClient) -> None:
    """注册 → 登录 → /me（Bearer）→ 刷新 → 新 /me，全链路 201/200/200/200/200。"""
    user, pw = _user()
    r = client.post("/api/v2/auth/register", json={"username": user, "password": pw})
    assert r.status_code == 201, r.text

    r = client.post("/api/v2/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200
    tokens = r.json()
    assert tokens["access_token"] and tokens["refresh_token"]

    r = client.get("/api/v2/auth/me", headers={"Authorization": f"Bearer {tokens['access_token']}"})
    assert r.status_code == 200
    assert r.json()["sub"] == user

    # 刷新：refresh 换新 access
    r2 = client.post(
        "/api/v2/auth/token/refresh",
        headers={"Authorization": f"Bearer {tokens['refresh_token']}"},
    )
    assert r2.status_code == 200
    new_access = r2.json()["access_token"]
    r3 = client.get("/api/v2/auth/me", headers={"Authorization": f"Bearer {new_access}"})
    assert r3.status_code == 200


def test_expired_or_invalid_returns_401_with_www_authenticate(client: TestClient) -> None:
    """无效 token → 401 + WWW-Authenticate: Bearer + 统一错误体（W12 契约形状）。"""
    r = client.get("/api/v2/auth/me", headers={"Authorization": "Bearer garbage.token.here"})
    assert r.status_code == 401
    assert r.headers.get("WWW-Authenticate") == "Bearer"
    body = r.json()
    assert set(body.keys()) == {"code", "message", "request_id", "details"}
    assert body["code"] == "UNAUTHORIZED"

    # 缺头也是 401 同形状
    r2 = client.get("/api/v2/auth/me")
    assert r2.status_code == 401
    assert r2.headers.get("WWW-Authenticate") == "Bearer"


def test_refresh_token_cannot_hit_me(client: TestClient) -> None:
    """refresh 打业务端点（/me 要求 access）→ 401——type 门禁在 HTTP 层也生效。"""
    user, pw = _user()
    client.post("/api/v2/auth/register", json={"username": user, "password": pw})
    tokens = client.post("/api/v2/auth/login", json={"username": user, "password": pw}).json()

    r = client.get(
        "/api/v2/auth/me", headers={"Authorization": f"Bearer {tokens['refresh_token']}"}
    )
    assert r.status_code == 401


def test_wrong_password_401_same_shape(client: TestClient) -> None:
    """错密码 401，形状统一；连错 5 次触发 429 锁定（防爆破的 HTTP 语义）。"""
    user, pw = _user()
    client.post("/api/v2/auth/register", json={"username": user, "password": pw})

    last = None
    for i in range(5):
        last = client.post("/api/v2/auth/login", json={"username": user, "password": f"bad-{i}"})
        assert last.status_code == 401
        assert set(last.json().keys()) == {"code", "message", "request_id", "details"}

    # 第 6 次（密码正确）→ 429 ACCOUNT_LOCKED + Retry-After
    r = client.post("/api/v2/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 429
    assert r.json()["code"] == "ACCOUNT_LOCKED"
    assert r.headers.get("Retry-After")
