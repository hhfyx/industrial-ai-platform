"""所有权越权矩阵测试（B3 Day4，招牌四）——红测试先行的 TDD 验证。

矩阵与 403/404 取舍见 backend-month.md 6.4；核心断言：

- Bob 的 token 操作 Alice 的合同：五个写动作全部 403 FORBIDDEN
- Alice 自己的合同：动作照常 2xx（校验不误伤合法路径）
- 不存在的合同 id：404（先判存在后判权）
- 旧 API-Key 通道（无 Bearer）：owner=None 信任域内，零回归
- 带坏 Bearer：401（绝不静默降级为 API-Key 通道）

架构教训（实测两次撞墙）：本文件**只用 HTTP 驱动**——不混 pymysql 同步
连接（/auth/register 就是注册端点）也不混 service 层 asyncio.run。
原因：aiomysql 连接绑定创建它的循环（Day-1 教训），而 pytest 进程里
TestClient 的 portal 循环与任何裸 asyncio.run 交替会让连接悬空
（'NoneType' object has no attribute 'send'）。同测试内所有请求
共用模块级 client（一个 portal = 一个循环 = 一个引擎池）。

SQL 注入复训的落点：owner（JWT sub）全部走 SQLAlchemy 参数化路径，
无 f-string 拼接——越权防线与注入防线正交。
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app

API_KEY = {"X-API-Key": "demo-key-12345678"}

_CLIENT: TestClient | None = None


def _shared_client() -> TestClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = TestClient(app)
    return _CLIENT


@pytest.fixture()
def cleanup_users() -> None:
    """清 authz 前缀的用户与合同（HTTP 建的数据，靠唯一前缀识别）。"""
    from scripts.seed_contracts import _connect

    c = _connect()
    yield
    cur = c.cursor()
    # 子表在前父表在后；先删"引用本测试合同"的子行（含前次失败留下的孤儿），
    # 再删本测试的合同与父表。1093 教训：DELETE 目标表不能出现在自己的子查询里，
    # 所以子行清理用 JOIN 形态（MySQL 的多表 DELETE 语法）。
    cur.execute(
        "DELETE logs FROM approval_logs AS logs "
        "JOIN contracts AS c ON c.id = logs.contract_id "
        "WHERE c.created_by LIKE 'authz-%' OR c.contract_no LIKE 'HT-AUTHZ-%'"
    )
    cur.execute(
        "DELETE nodes FROM approval_nodes AS nodes "
        "JOIN contracts AS c ON c.id = nodes.contract_id "
        "WHERE c.created_by LIKE 'authz-%' OR c.contract_no LIKE 'HT-AUTHZ-%'"
    )
    cur.execute(
        "DELETE FROM contracts WHERE created_by LIKE 'authz-%' OR contract_no LIKE 'HT-AUTHZ-%'"
    )
    cur.execute("DELETE FROM customers WHERE name LIKE 'authz-%'")
    cur.execute("DELETE FROM users WHERE username LIKE 'authz-%'")
    c.commit()
    c.close()


def _register_and_login(tag: str) -> tuple[str, str]:
    """HTTP 注册 + 登录，返回 (username, access_token)。"""
    client = _shared_client()
    username = f"authz-{tag}-{uuid.uuid4().hex[:6]}"
    pw = "pw-owner-123"
    r = client.post("/api/v2/auth/register", json={"username": username, "password": pw})
    assert r.status_code == 201, r.text[:200]
    r = client.post("/api/v2/auth/login", json={"username": username, "password": pw})
    assert r.status_code == 200, r.text[:200]
    return username, r.json()["access_token"]


def _mk_owner_with_contract(tag: str, *, amount: int) -> tuple[str, str, int, int]:
    """造 owner（HTTP 注册）和其名下合同（created_by=username）。
    返回 (username, token, contract_id, version_after_submit)。"""
    client = _shared_client()
    username, token = _register_and_login(tag)
    headers = {**API_KEY, "Authorization": f"Bearer {token}"}

    r = client.post(
        "/api/v2/customers",
        json={"name": f"authz-cust-{tag}-{uuid.uuid4().hex[:6]}"},
        headers=headers,
    )
    assert r.status_code == 201, r.text[:200]
    cust = r.json()

    r = client.post(
        "/api/v2/contracts",
        json={
            "contract_no": f"HT-AUTHZ-{tag}-{uuid.uuid4().hex[:8].upper()}",
            "customer_id": cust["id"],
            "title": f"authz matrix {tag}",
            "amount_cents": amount,
        },
        headers=headers,
    )
    assert r.status_code == 201, r.text[:200]
    contract = r.json()

    r = client.post(f"/api/v2/contracts/{contract['id']}/submit", json={}, headers=headers)
    assert r.status_code == 200, r.text[:200]
    return username, token, contract["id"], contract["version"] + 1


def test_non_owner_write_is_403(cleanup_users) -> None:
    """Bob 的 token 操作 Alice 的合同：五个动作全部 403 FORBIDDEN。"""
    alice_user, alice_token, cid, ver = _mk_owner_with_contract("alice", amount=5_000_000)

    bob_user, bob_token = _register_and_login("bob")

    attempts = [
        # 全部用"对 pending 合同非法/合法混合"的动作——但断言只看 403 在 409 之前：
        # 所有权校验必须先于状态机（否则 Bob 的探测能区分"合同状态"= 信息泄露）。
        ("/submit", {}),  # pending 不能 submit → 若先到状态机会 409；owner 校验先抛则 403
        ("/approve", {"expected_version": ver, "actor": "bob"}),
        ("/reject", {"expected_version": ver, "actor": "bob"}),
        ("/cancel", {"expected_version": ver, "actor": "bob"}),
        ("/revise", {"actor": "bob"}),
    ]
    client = _shared_client()
    bob_headers = {**API_KEY, "Authorization": f"Bearer {bob_token}"}
    for suffix, body in attempts:
        r = client.post(f"/api/v2/contracts/{cid}{suffix}", json=body, headers=bob_headers)
        assert r.status_code == 403, f"{suffix} should be 403, got {r.status_code}: {r.text[:150]}"
        assert r.json()["code"] == "FORBIDDEN"
    # 状态未被任何尝试改动（403 在写之前）
    r = client.get(
        f"/api/v2/contracts/{cid}", headers={**API_KEY, "Authorization": f"Bearer {alice_token}"}
    )
    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_owner_write_still_works(cleanup_users) -> None:
    """Alice 对自己的合同：动作照常 2xx（越权校验不误伤合法路径）。"""
    alice_user, alice_token, cid, ver = _mk_owner_with_contract("own", amount=5_000_000)
    alice_headers = {**API_KEY, "Authorization": f"Bearer {alice_token}"}
    client = _shared_client()

    r = client.post(
        f"/api/v2/contracts/{cid}/approve",
        json={"expected_version": ver, "actor": alice_user},
        headers=alice_headers,
    )
    assert r.status_code == 200, r.text[:200]
    assert r.json()["status"] == "approved"  # 一级合同（5 万）一次通过即终态（迁移 3）


def test_missing_contract_is_404_before_forbidden(cleanup_users) -> None:
    """不存在的合同 id → 404（先判存在后判权——403 语义留给"存在但无权"）。"""
    bob_user, bob_token = _register_and_login("no404")
    client = _shared_client()
    r = client.post(
        "/api/v2/contracts/999999999/submit",
        json={},
        headers={**API_KEY, "Authorization": f"Bearer {bob_token}"},
    )
    assert r.status_code == 404
    assert r.json()["code"] == "CONTRACT_NOT_FOUND"


def test_old_api_key_channel_unaffected(cleanup_users) -> None:
    """旧 API-Key 通道（无 Bearer）：owner=None 信任域内——既有测试零回归的语义保证。"""
    alice_user, alice_token, cid, ver = _mk_owner_with_contract("legacy", amount=5_000_000)
    client = _shared_client()
    r = client.post(
        f"/api/v2/contracts/{cid}/approve",
        json={"expected_version": ver, "actor": "legacy"},
        headers=API_KEY,
    )
    assert r.status_code == 200, "API-Key channel does not check owner"


def test_bad_bearer_does_not_fall_through(cleanup_users) -> None:
    """带 Bearer 头但 token 无效 → 401（绝不静默降级为 API-Key 通道——
    降级 = 攻击者扔掉坏 token 就绕过所有权校验）。"""
    client = _shared_client()
    r = client.post(
        "/api/v2/contracts/1/submit",
        json={},
        headers={**API_KEY, "Authorization": "Bearer bad.token"},
    )
    assert r.status_code == 401
    assert r.headers.get("WWW-Authenticate") == "Bearer"
