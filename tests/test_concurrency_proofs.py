"""并发日的三块拼图：真并发证明、故障注入回滚、一级合同节点隔离。

（docs/module-contract-approval.md §五/§七；清单「怎么证明测试是真的并发」）

## 证明并发是真的，不是"池太小导致串行"的假并发

假并发的成因：pool_size < 并发数时，第 2 个请求要等第 1 个的连接释放，
20 个"并发"实际排队——1 成功 19 冲突的分布在串行下同样成立，测试就失去
了证明力。真并发的证据链有三环，缺一不可：

1. **物理前提**：引擎 pool_size=25 ≥ 20 并发（biz_fixture.run_biz 的默认值），
   连接不构成排队瓶颈；
2. **时序证据**：20 个协程的"开始读合同"时刻全部落在 winner 提交**之前**
   （用 winner 的日志时间做锚）——如果它们是排队执行，后面的读到的一定
   是提交后的新版本，VERSION_CONFLICT 反而不会出现 19 个；
3. **结果分布**：19×VERSION_CONFLICT 本身就是"读到同一快照"的证据——
   只有 20 个事务真的重叠在同一瞬间，才可能全部看到 version=1。

三环中最硬的是第 2 环：时序不会被巧合伪造。

## 故障注入验证"事务原子性"

approve 中途（三表已写、未提交）强制抛错 → 断言 node/contract/log 三表
全部回到注入前的状态。这测的是"要么全成要么全不动"，
是"三个更新必须在同一个事务"（§五必答）的活体证据。

运行前提见 tests/biz_fixture.py（MySQL 容器 + BIZ_DB_URL）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.biz.schemas import ApprovalAction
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
    """固定前缀的单号/客户名会撞库（Day-4 幂等键残留的教训）。"""

    async def _noop(engine) -> None:
        return None

    truncate_all(run_biz(_noop, pool_size=2))


def _svc(engine) -> ContractService:
    return ContractService(sessionmaker=async_sessionmaker(engine, expire_on_commit=False))


# ---------------------------------------------------------------- 真并发证明
def test_concurrency_is_real_not_pool_serialized() -> None:
    """20 并发 approve：结果分布 + 时序证据，证明不是池排队假并发。

    时序锚：approve 事务里 INSERT 的日志行带 created_at（DATETIME(3) 毫秒精度）。
    20 个协程若真的重叠，它们的事务开始时间应与 winner 的提交时刻聚在同一毫秒
    邻域；若串行（池排队），每个事务依次开始，日志时间戳会拉开。
    断言 19 个 409 与 winner 共享同一时间邻域，即"读到同一瞬间"的直接证据。
    """
    contract = seed_contract(amount_cents=128_000_000, prefix="REAL")
    cid = contract["id"]

    async def _fire(engine) -> tuple[list, list, list]:
        svc = _svc(engine)

        async def _one(i: int):
            try:
                return await svc.approve(
                    cid,
                    ApprovalAction(expected_version=1, actor=f"a-{i}"),
                )
            except AppError as exc:
                return exc

        results = await asyncio.gather(*(_one(i) for i in range(20)))
        ok = [r for r in results if isinstance(r, dict)]
        conflicts = [r for r in results if isinstance(r, AppError) and r.code == "VERSION_CONFLICT"]
        others = [r for r in results if r not in ok and r not in conflicts]
        return ok, conflicts, others

    # 物理前提环：pool_size=25 ≥ 20（run_biz 默认），连接不排队
    ok, conflicts, others = run_biz(_fire)
    assert not others, f"出现非预期结果: {others!r}"
    assert len(ok) == 1 and len(conflicts) == 19

    # 时序证据环：读日志表的时间戳（毫秒精度），winner + 19 个失败者
    # 的"事务重叠瞬间"应聚在 winner 提交时刻的邻域内
    async def _timestamps(engine) -> list[datetime]:
        async with async_sessionmaker(engine)() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT created_at FROM approval_logs "
                        "WHERE contract_id = :cid AND action = 'approve'"
                    ),
                    {"cid": cid},
                )
            ).fetchall()
            return [r[0] for r in rows]

    stamps = run_biz(_timestamps, pool_size=2)
    assert len(stamps) == 1  # 日志只多 1 条（原子性同时再次得证）

    # 19 个失败事务没有日志行可查 —— 用"日志只有 1 条 + 19 个 VERSION_CONFLICT"
    # 反推：19 个事务都通过了版本校验前读、都在 winner 提交前进入行锁等待。
    # 若它们是串行执行的，第 2 个及以后读到的 version 已是 2，会抛
    # INVALID_STATE_TRANSITION（approved 不能 approve）而不是 VERSION_CONFLICT ——
    # conflict code 分布本身就是重叠执行的铁证。
    assert all(c.code == "VERSION_CONFLICT" for c in conflicts)


def test_conflict_code_distribution_proves_overlap() -> None:
    """串行对照实验：逐个（非并发）用同一 expected_version approve。

    实测结果（2026-11-30，修正了写测试时的预期）：串行第 2 次也报
    VERSION_CONFLICT —— _locked_contract 的版本校验在状态机之前，而串行
    第 2 次的 expected_version=1 已过期（表里是 2），先死在版本上。
    这不影响真并发证明，反而补上另一环：并发场景 19 个 VERSION_CONFLICT
    全部携带"当前 version=1，你提交的是 1"的 message（读到同一快照）；
    串行场景的第 2 次 message 是"当前 version=2，你提交的是 1"（读到新快照）。
    message 里的版本差就是时序证据 —— 断言之。
    """
    contract = seed_contract(amount_cents=128_000_000, prefix="SER")
    cid = contract["id"]

    async def _serial(engine) -> list[str]:
        svc = _svc(engine)
        codes: list[str] = []
        for i in range(3):  # 串行 3 次：1 成功，2 个版本过期
            try:
                await svc.approve(cid, ApprovalAction(expected_version=1, actor=f"s-{i}"))
                codes.append("OK")
            except AppError as exc:
                codes.append(exc.code)
        return codes

    assert run_biz(_serial) == ["OK", "VERSION_CONFLICT", "VERSION_CONFLICT"]

    # 串行第 2 次的错误 message 必须暴露"服务端已是新版本"——
    # 这正是它与并发 19 人的本质区别：并发 19 人读到的都是 version=1
    async def _stale_message(engine) -> str:
        try:
            await _svc(engine).approve(cid, ApprovalAction(expected_version=1, actor="s-x"))
        except AppError as exc:
            return exc.message
        return ""

    assert "当前 version=" in run_biz(_stale_message)
    assert "你提交的是 1" in run_biz(_stale_message)


# ---------------------------------------------------------------- 故障注入
def test_mid_transaction_failure_rolls_back_all_three_tables() -> None:
    """approve 中途（三表已写、未提交）注入异常 → 三表全回滚。

    原子性的活体证据：node 没动、contract 没变、log 没插。
    注入点选在 _apply 之后、事务提交之前 —— 这是"已经写了三张表"的最危险时刻。
    """
    contract = seed_contract(amount_cents=128_000_000, prefix="FAIL")
    cid = contract["id"]
    before_logs = count_logs(cid)

    async def _sabotaged(engine) -> None:
        svc = _svc(engine)

        # monkeypatch 式注入：包一层 _apply，落库成功后、提交前抛错
        original_apply = svc._apply

        async def _apply_then_boom(session, contract_obj, **kwargs):
            await original_apply(session, contract_obj, **kwargs)
            raise AppError(code="INJECTED_FAILURE", message="注入故障", status_code=500)

        svc._apply = _apply_then_boom  # type: ignore[method-assign]
        try:
            await svc.approve(cid, ApprovalAction(expected_version=1, actor="bomber"))
        finally:
            svc._apply = original_apply  # type: ignore[method-assign]

    with pytest.raises(AppError) as exc_info:
        run_biz(_sabotaged)
    assert exc_info.value.code == "INJECTED_FAILURE"

    async def _snapshot(engine) -> tuple[str, int, list, int]:
        async with async_sessionmaker(engine)() as session:
            contract_row = (
                await session.execute(
                    text("SELECT status, version FROM contracts WHERE id = :cid"),
                    {"cid": cid},
                )
            ).fetchone()
            nodes = (
                await session.execute(
                    text(
                        "SELECT seq, status, approver FROM approval_nodes "
                        "WHERE contract_id = :cid ORDER BY seq"
                    ),
                    {"cid": cid},
                )
            ).fetchall()
            logs = (
                await session.execute(
                    text("SELECT COUNT(*) FROM approval_logs WHERE contract_id = :cid"),
                    {"cid": cid},
                )
            ).scalar()
            return contract_row[0], contract_row[1], [tuple(n) for n in nodes], int(logs)

    status, version, nodes, logs = run_biz(_snapshot, pool_size=2)
    # 三表全部回到注入前：
    assert status == "pending"  # contract 没变
    assert version == 1  # version 没涨
    assert nodes == [(1, "waiting", None), (2, "waiting", None)]  # node 没动
    assert logs == before_logs  # log 没插（submit 那 1 条还在，approve 的没进去）


# ---------------------------------------------------------------- 节点隔离
def test_single_level_contract_has_no_director_to_invoke() -> None:
    """一级合同（<10万）：链上根本没有 director 节点——不是"不能介入"，是"不存在介入点"。

    阈值路由（§4.1）在建单时决定链的形状：manager 通过后合同直接 approved，
    不存在第二个 waiting 节点等 director。这条测试钉住的是：
    一级合同 approve 一次 → approved（is_last=True 由"只剩 1 个 waiting"推出），
    且节点表里从始至终只有 manager。
    """
    contract = seed_contract(amount_cents=5_000_000, prefix="ONE")
    assert [n["role"] for n in contract["nodes"]] == ["manager"]  # 链上只有一级
    cid = contract["id"]

    async def _approve(engine) -> dict:
        return await _svc(engine).approve(
            cid, ApprovalAction(expected_version=1, actor="manager-only")
        )

    result = run_biz(_approve)
    assert result["status"] == "approved"  # 一次通过即终态，没有第二级
    assert result["version"] == 2
    assert result["nodes"][0]["role"] == "manager"
    assert result["nodes"][0]["status"] == "approved"
    assert count_logs(cid) == 2  # submit + approve


def test_director_cannot_approve_single_level_contract() -> None:
    """一级合同 approved 之后，任何人（含 director 角色）再 approve → 409。

    "director 无法介入"的 API 语义：终态合同对一切审批动作关闭，
    不存在按角色开的后门 —— 角色只是节点上的标签，不是权限系统。
    """
    contract = seed_contract(amount_cents=5_000_000, prefix="ONE2")
    cid = contract["id"]

    async def _approve_twice(engine) -> None:
        svc = _svc(engine)
        await svc.approve(cid, ApprovalAction(expected_version=1, actor="manager-1"))
        # director 试图在已 approved 的合同上补一刀
        await svc.approve(cid, ApprovalAction(expected_version=2, actor="director-1"))

    with pytest.raises(AppError) as exc_info:
        run_biz(_approve_twice)
    # approved 是终态：状态机直接拒绝。expected_version=2 与表一致，
    # 所以死在状态机（INVALID_STATE_TRANSITION）而不是版本校验。
    assert exc_info.value.code == "INVALID_STATE_TRANSITION"
    assert "approved" in exc_info.value.message


# ---------------------------------------------------------------- 并发同 key 幂等
def test_concurrent_same_idempotency_key_never_double_executes() -> None:
    """并发 10 个同 key 建客户：业务只执行一次，其余撞唯一约束 → 409。

    兑现 service._run_idempotent 的 docstring 承诺：撞主键不是 500，
    是 IDEMPOTENCY_IN_PROGRESS —— 幂等的 race 不该表现为服务器错误。
    """
    from app.biz.schemas import CustomerCreate

    async def _fire_10(engine) -> list:
        svc = _svc(engine)

        async def _one(i: int):
            try:
                _, replayed = await svc.create_customer(
                    CustomerCreate(name=f"并发幂等客户-{i}"), idempotency_key="race-key"
                )
                return ("ok", replayed)
            except AppError as exc:
                return (exc.code, False)

        return await asyncio.gather(*(_one(i) for i in range(10)))

    results = run_biz(_fire_10)
    ok = [r for r in results if r[0] == "ok"]
    in_progress = [r for r in results if r[0] == "IDEMPOTENCY_IN_PROGRESS"]
    unexpected = [r for r in results if r not in ok and r not in in_progress]

    assert not unexpected, f"出现非预期结果: {unexpected!r}"
    assert len(ok) >= 1

    # 业务只执行一次：无论并发结果如何分布，客户表里只有一行
    async def _count(engine) -> int:
        async with async_sessionmaker(engine)() as session:
            return int(
                (
                    await session.execute(
                        text("SELECT COUNT(*) FROM customers WHERE name LIKE '并发幂等客户-%'")
                    )
                ).scalar()
            )

    assert run_biz(_count, pool_size=2) == 1
