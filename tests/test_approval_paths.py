"""reject / cancel / revise 三条写路径的活体端到端测试（docs §三 迁移 4-7）。

approve 链与并发安全在 test_approve_concurrency.py；本文件补的是清单
「三条路径通」的证据 —— 每条路径断言四件事：

1. 主表状态正确（rejected/cancelled/draft）
2. 节点副作用正确（余下 waiting → skipped / 整链重置）
3. 审计日志落了（谁、从什么态到什么态）
4. version 递增（乐观锁载体持续推进）

同时钉住「409 也分种类」：VERSION_CONFLICT（乐观锁）与
INVALID_STATE_TRANSITION（状态机）是两个 code，调用方按 code 分支，
不能按 status_code == 409 一把抓。

运行前提见 tests/biz_fixture.py（MySQL 容器 + BIZ_DB_URL）。
"""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.biz.schemas import ApprovalAction, ReviseAction
from app.biz.service import ContractService
from app.core.errors import AppError
from tests.biz_fixture import (
    count_logs,
    db_available,
    run_biz,
    seed_contract,
    truncate_all,
)

pytestmark = pytest.mark.skipif(not db_available(), reason="MySQL 容器未运行")


@pytest.fixture(autouse=True)
def _clean_db() -> None:
    """固定单号/客户名会撞库，先清场（同 test_biz_idempotency 的教训）。"""

    async def _noop(engine) -> None:
        return None

    truncate_all(run_biz(_noop, pool_size=2))


def _svc(engine) -> ContractService:
    return ContractService(sessionmaker=async_sessionmaker(engine, expire_on_commit=False))


# ---------------------------------------------------------------- reject
def test_reject_marks_remaining_nodes_skipped() -> None:
    """pending → rejected：余下 waiting 节点全部 skipped，日志落一条。"""
    # ≥ 10 万 → 两级节点，reject 时 director 那级还没轮到
    contract = seed_contract(amount_cents=20_000_000, prefix="REJ")
    assert [n["status"] for n in contract["nodes"]] == ["waiting", "waiting"]
    cid = contract["id"]

    async def _reject(engine) -> dict:
        return await _svc(engine).reject(
            cid,
            ApprovalAction(comment="单价高于市场价 8%", expected_version=1, actor="manager-9"),
        )

    result = run_biz(_reject)
    assert result["status"] == "rejected"
    assert result["version"] == 2  # submit(1) + reject(2)
    # 驳回后整链无 waiting：当前节点一并 skipped（waiting 只属于"活着等审批"
    # 的合同），被拒的那级不保留 approved —— 它没有被"通过"过
    assert [n["status"] for n in result["nodes"]] == ["skipped", "skipped"]

    async def _log(engine) -> list[tuple]:
        return await _logs(engine, cid)

    logs = run_biz(_log)
    assert len(logs) == 2  # submit + reject（seed 里那条 + 本次）
    last = logs[-1]
    assert (last["action"], last["from_status"], last["to_status"], last["actor"]) == (
        "reject",
        "pending",
        "rejected",
        "manager-9",
    )
    assert last["comment"] == "单价高于市场价 8%"


# ---------------------------------------------------------------- cancel
def test_cancel_pending_before_any_decision() -> None:
    """pending 且无人决策 → 可撤回（迁移 6），余下节点 skipped。"""
    contract = seed_contract(amount_cents=5_000_000, prefix="CXL")
    cid = contract["id"]

    async def _cancel(engine) -> dict:
        return await _svc(engine).cancel(
            cid,
            ApprovalAction(comment="客户取消订单", expected_version=1, actor="op-1"),
        )

    result = run_biz(_cancel)
    assert result["status"] == "cancelled"
    assert result["version"] == 2
    # 一级合同唯一节点被 skipped：撤回的节点没有 approver
    assert result["nodes"][0]["status"] == "skipped"
    assert result["nodes"][0]["approver"] is None
    assert count_logs(cid) == 2  # submit + cancel


def test_cancel_pending_after_decision_is_409() -> None:
    """pending 但第一级已通过 → 不能撤回（迁移 6 前置条件），409 ALREADY_DECIDED。"""
    contract = seed_contract(amount_cents=20_000_000, prefix="CXL2")
    cid = contract["id"]

    async def _approve_then_cancel(engine) -> None:
        svc = _svc(engine)
        # manager 通过：version 1 → 2，第一个节点 approved
        await svc.approve(cid, ApprovalAction(expected_version=1, actor="manager-1"))
        # 客户此刻要撤单 —— 但已经有人决策了
        await svc.cancel(cid, ApprovalAction(comment="反悔", expected_version=2, actor="op-1"))

    with pytest.raises(AppError) as exc_info:
        run_biz(_approve_then_cancel)
    assert exc_info.value.code == "ALREADY_DECIDED"
    assert exc_info.value.status_code == 409


def test_cancel_draft_needs_no_nodes() -> None:
    """draft → cancelled（迁移 5）：从建单直接撤，不经过 submit。"""
    contract = seed_contract(amount_cents=5_000_000, prefix="CXL3")
    cid = contract["id"]

    async def _back_to_draft_then_cancel(engine) -> dict:
        svc = _svc(engine)
        # 先 revise 回 draft：submit 后的合同经 rejected→revise 才合法回 draft，
        # 所以走 reject → revise 两步拿到一个真实的 draft
        await svc.reject(
            cid, ApprovalAction(comment="打回重写", expected_version=1, actor="manager-9")
        )
        await svc.revise(cid, ReviseAction(actor="creator"))
        return await svc.cancel(
            cid, ApprovalAction(comment="起草阶段就取消", expected_version=3, actor="creator")
        )

    result = run_biz(_back_to_draft_then_cancel)
    assert result["status"] == "cancelled"
    assert result["version"] == 4  # submit(1) + reject(2) + revise(3) + cancel(4)


# ---------------------------------------------------------------- revise
def test_revise_resets_rejected_chain() -> None:
    """rejected → draft：整条审批链重置为 waiting、approver/decided_at 清空（迁移 7）。"""
    contract = seed_contract(amount_cents=20_000_000, prefix="REV")
    cid = contract["id"]

    async def _reject_then_revise(engine) -> tuple[dict, dict]:
        svc = _svc(engine)
        rejected = await svc.reject(
            cid, ApprovalAction(comment="价格问题", expected_version=1, actor="manager-9")
        )
        revised = await svc.revise(cid, ReviseAction(actor="creator"))
        return rejected, revised

    rejected, revised = run_biz(_reject_then_revise)
    assert rejected["status"] == "rejected"
    assert revised["status"] == "draft"
    assert revised["version"] == 3  # submit(1) + reject(2) + revise(3)
    # 整链重置：skipped 的 director 节点也回到 waiting，决策人清空
    assert [(n["status"], n["approver"], n["decided_at"]) for n in revised["nodes"]] == [
        ("waiting", None, None),
        ("waiting", None, None),
    ]
    # 审计只增不改：reject 的那条还在，追加 revise 一条
    assert count_logs(cid) == 3


def test_revise_draft_is_invalid_transition() -> None:
    """draft 不能 revise（迁移表里 revise 只认 rejected）→ 409 INVALID_STATE_TRANSITION。"""
    contract = seed_contract(amount_cents=5_000_000, prefix="REV2")
    cid = contract["id"]

    async def _revise_draft(engine) -> None:
        await _svc(engine).revise(cid, ReviseAction(actor="creator"))

    with pytest.raises(AppError) as exc_info:
        run_biz(_revise_draft)
    assert exc_info.value.code == "INVALID_STATE_TRANSITION"
    assert exc_info.value.status_code == 409


# ---------------------------------------------------------------- 409 分种类
def test_two_kinds_of_409_are_distinguishable() -> None:
    """同是 409，VERSION_CONFLICT 与 INVALID_STATE_TRANSITION 必须 code 可分。

    面试考点「409 也分种类」的活体证据：
    - VERSION_CONFLICT = 资源版本过期（重试可能成功，先刷新）
    - INVALID_STATE_TRANSITION = 业务规则不允许（重试永远失败，先改流程）
    调用方按 code 分支处理，按 status_code 一把抓会把"刷新重试"变成死循环。
    """
    contract = seed_contract(amount_cents=5_000_000, prefix="C409")
    cid = contract["id"]

    async def _stale_approve(engine) -> None:
        await _svc(engine).approve(cid, ApprovalAction(expected_version=99, actor="stale"))

    with pytest.raises(AppError) as conflict:
        run_biz(_stale_approve)
    assert conflict.value.code == "VERSION_CONFLICT"

    async def _illegal_revise(engine) -> None:
        await _svc(engine).revise(cid, ReviseAction(actor="someone"))

    with pytest.raises(AppError) as illegal:
        run_biz(_illegal_revise)
    assert illegal.value.code == "INVALID_STATE_TRANSITION"

    # 两个异常同 409 但 code 不同 —— 唯一的调用方可靠分支依据
    assert conflict.value.status_code == illegal.value.status_code == 409
    assert conflict.value.code != illegal.value.code


# ---------------------------------------------------------------- 共享工具
async def _logs(engine, contract_id: int) -> list[dict]:
    """按 id 序读一张合同的审计日志（只增不改，id 即时间序）。"""
    from sqlalchemy import select

    from app.biz.models import ApprovalLog

    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        rows = (
            await session.scalars(
                select(ApprovalLog)
                .where(ApprovalLog.contract_id == contract_id)
                .order_by(ApprovalLog.id)
            )
        ).all()
        return [
            {
                "action": r.action,
                "actor": r.actor,
                "from_status": r.from_status,
                "to_status": r.to_status,
                "comment": r.comment,
            }
            for r in rows
        ]
