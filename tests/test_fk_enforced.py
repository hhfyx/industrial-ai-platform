"""外键与唯一约束的"真在 MySQL 上跑"证明（docs/module-contract-approval.md §二）。

为什么要有这条测试：SQLite 默认不开启 FK 强制（PRAGMA foreign_keys=OFF），
"外键约束"在很多项目里只是 DDL 里的一行装饰。本模块的价值主张是
"MySQL 的真实约束行为"，就要拿真实数据库来证——插孤儿合同必须当场报
IntegrityError 1452（Cannot add or update a child row）。

三个约束各测一条，覆盖三种业务口径：

- test_fk_enforced：customer_id 指向不存在的客户 → FK 拒绝（1452）
- test_unique_contract_no：重复 contract_no → 唯一键拒绝（1062）
- test_fk_delete_blocked：父行被子行引用时 DELETE 客户 → FK 拒绝（1451）

运行前提（见 tests/biz_fixture.py）：

    docker compose -f docker-compose.biz.yml up -d mysql
    （BIZ_DB_URL 未设置时默认连 127.0.0.1:3307，连不上则 skip —— 离线套件永远绿）
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from tests.biz_fixture import db_available, run_biz

pytestmark = pytest.mark.skipif(not db_available(), reason="MySQL 容器未运行（biz-mysql 不可达）")

# MySQL 真实错误码：1452 子行引用不存在的父行 / 1451 删除被引用的父行 / 1062 唯一键冲突
FK_INSERT_ERR = 1452
FK_DELETE_ERR = 1451
UNIQUE_ERR = 1062

_CONTRACT_COLS = "contract_no, customer_id, title, amount_cents, status, version, created_by"


def _orig_error_code(exc: IntegrityError) -> int | None:
    """从 SQLAlchemy 异常链里取 MySQL 原生错误码（pymysql 封装的 .args[0]）。"""
    code = getattr(exc.orig, "args", [None])[0]
    return code if isinstance(code, int) else None


async def _insert_contract(conn, *, no: str, cid: int, title: str, amount: int, actor: str) -> None:
    await conn.execute(
        text(
            f"INSERT INTO contracts ({_CONTRACT_COLS}) "
            "VALUES (:no, :cid, :title, :amount, 'draft', 0, :actor)"
        ),
        {"no": no, "cid": cid, "title": title, "amount": amount, "actor": actor},
    )


def test_fk_enforced() -> None:
    """插孤儿合同（customer_id 指向不存在的客户）必须当场报 FK 1452。

    这是"我确实在 MySQL 上跑"的直接证据：SQLite 不开 FK 时这条 INSERT 会
    悄悄成功，测试在 SQLite 上必挂 —— 反过来证明容器与驱动链路是真的。
    """

    async def _orphan_insert(engine: AsyncEngine) -> None:
        async with engine.begin() as conn:
            await _insert_contract(
                conn,
                no="HT-FK-ORPHAN-001",
                cid=999999999,  # 不存在的客户
                title="孤儿合同（FK 测试）",
                amount=100000,
                actor="test-fk",
            )

    with pytest.raises(IntegrityError) as exc_info:
        run_biz(_orphan_insert, pool_size=2)
    assert _orig_error_code(exc_info.value) == FK_INSERT_ERR, (
        f"期望 MySQL FK 错误 1452，实际 {_orig_error_code(exc_info.value)!r} —— "
        "如果这里不是 1452，说明约束可能没生效或连的不是 MySQL"
    )


def test_unique_contract_no() -> None:
    """重复 contract_no 报唯一键 1062 —— 业务单号防重的数据库侧兜底。"""
    tag = os.urandom(4).hex()
    no = f"HT-UNIQ-{tag}"

    async def _double_insert(engine: AsyncEngine) -> None:
        async with engine.begin() as conn:
            result = await conn.execute(
                text("INSERT INTO customers (name) VALUES (:name)"),
                {"name": f"uniq-cust-{tag}"},
            )
            cid = int(result.lastrowid)
            await _insert_contract(
                conn, no=no, cid=cid, title="唯一键测试-首插", amount=100000, actor="test-uniq"
            )
            await _insert_contract(
                conn, no=no, cid=cid, title="唯一键测试-重插", amount=100000, actor="test-uniq"
            )

    with pytest.raises(IntegrityError) as exc_info:
        run_biz(_double_insert, pool_size=2)
    assert _orig_error_code(exc_info.value) == UNIQUE_ERR, (
        f"期望 MySQL 唯一键错误 1062，实际 {_orig_error_code(exc_info.value)!r}"
    )


def test_fk_delete_blocked() -> None:
    """删除仍被合同引用的客户必须报 FK 1451 —— 删除保护的数据库侧证明。"""

    async def _seed_and_delete(engine: AsyncEngine) -> None:
        async with engine.begin() as conn:
            result = await conn.execute(
                text("INSERT INTO customers (name) VALUES (:name)"),
                {"name": f"del-block-{os.urandom(4).hex()}"},
            )
            cid = int(result.lastrowid)
            await _insert_contract(
                conn,
                no=f"HT-DELBLOCK-{cid}",
                cid=cid,
                title="删除保护测试",
                amount=100000,
                actor="test-delblock",
            )
            # 父行被子行引用，DELETE 必须被 FK 拦下
            await conn.execute(text("DELETE FROM customers WHERE id = :cid"), {"cid": cid})

    with pytest.raises(IntegrityError) as exc_info:
        run_biz(_seed_and_delete, pool_size=2)
    assert _orig_error_code(exc_info.value) == FK_DELETE_ERR, (
        f"期望 MySQL FK 错误 1451，实际 {_orig_error_code(exc_info.value)!r}"
    )
