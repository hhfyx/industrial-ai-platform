"""任务领取锁的互斥测试（B2 Day5）：双实例防同一 Agent 任务被重跑。

验收（docs/backend-month.md §5.4 应用节）：

- test_task_lock_acquisition_mutex —— 双"实例"（两个 client 包装）领同一任务
  → 恰好一个拿到执行权，另一个立即返回 None（不忙等不阻塞）
- test_task_lock_full_lifecycle —— 领取 → 执行 → 释放 → 再领取（下一轮）
- test_task_lock_expires_while_worker_hangs —— worker 崩溃（不释放）→ TTL 到期
  → 另一实例能领走（死锁自愈，锁的第一道防线失守后靠 TTL 兜底）
- test_lock_and_idempotency_layering —— 锁失效后的第二道防线：
  幂等键挡"重复副作用"（B1 的幂等语义在这里与锁会师）
"""

from __future__ import annotations

import time

import pytest

from app.biz.distributed_lock import (
    PREFIX,
    TokenLock,
    acquire_task_lock,
    release_task_lock,
)


@pytest.fixture()
def redis_client():
    try:
        from app.biz.redis_client import get_redis_sync

        client = get_redis_sync()
        client.ping()
    except Exception:
        pytest.skip("biz-redis 未运行")
    yield client
    keys = list(client.scan_iter("b2:lock:*"))
    if keys:
        client.delete(*keys)


def _lock(client, name: str, ttl_s: float = 30.0) -> TokenLock:
    return TokenLock(client, name, ttl_s=ttl_s, prefix=PREFIX)


def test_task_lock_acquisition_mutex(redis_client) -> None:
    """两个"实例"领同一任务：恰好一个成功，另一个立即拿 None。

    模拟多实例：两个独立 TokenLock 对象（各自 uuid token），同一任务键。
    失败方 acquire 是单次 SET NX，无重试无自旋 —— 快速返回。
    """
    task_id = "task-mutex-1"
    worker_a = acquire_task_lock(redis_client, task_id)
    worker_b = acquire_task_lock(redis_client, task_id)

    assert worker_a is not None, "实例 A 领到执行权"
    assert worker_b is None, "实例 B 被互斥挡住（立即返回 None）"

    # A 释放后，下一个轮次的领取才能成功
    assert release_task_lock(redis_client, task_id, worker_a)
    worker_c = acquire_task_lock(redis_client, task_id)
    assert worker_c is not None


def test_task_lock_full_lifecycle(redis_client) -> None:
    """完整生命周期：领 → 释放 → 再领（token 每轮不同——uuid 唯一性）。"""
    task_id = "task-lifecycle"
    t1 = acquire_task_lock(redis_client, task_id)
    assert t1
    assert release_task_lock(redis_client, task_id, t1)
    t2 = acquire_task_lock(redis_client, task_id)
    assert t2 and t2 != t1, "新一轮领取成功且 token 唯一"


def test_task_lock_expires_while_worker_hangs(redis_client) -> None:
    """worker 崩溃（不释放）→ TTL 到期 → 另一实例领走（死锁自愈）。

    1s TTL 压缩时间轴：实例 A 领走后"崩溃"（永不 release），
    1.2s 后实例 B 能领走同一任务 —— 系统不会因一次崩溃永久卡死任务。
    """
    task_id = "task-hang"
    token_a = acquire_task_lock(redis_client, task_id, ttl_s=1)
    assert token_a
    # A 崩溃：不释放，直接消失
    time.sleep(1.2)
    token_b = acquire_task_lock(redis_client, task_id, ttl_s=1)
    assert token_b is not None, "TTL 到期后任务可被重新领取（自愈）"
    release_task_lock(redis_client, task_id, token_b)


def test_lock_and_idempotency_layering(redis_client) -> None:
    """锁是第一道防线，幂等是第二道：锁失效后幂等键仍挡住重复副作用。

    场景：worker A 领锁执行副作用（写幂等键），锁超时；worker B 领到锁
    重跑同一任务 → 幂等键命中 → 副作用不重复。两层各司其职：
    锁挡"重复开始"，幂等挡"重复副作用"。
    """
    task_id = "task-layering"
    executed: list[str] = []

    def _run_task(worker_token: str | None, *, idem_key: str) -> str:
        """任务执行体（简化模型）：锁内执行 + 幂等键表防重复副作用。"""
        if worker_token is None:
            return "locked-out"
        # 第一道防线（锁）通过了，进执行体
        # 第二道防线（幂等键）：与 B1 approval 模块同语义（键存在 = 已执行过）
        if redis_client.exists(f"b2:lock:idem:{idem_key}"):
            return "replayed"
        redis_client.set(f"b2:lock:idem:{idem_key}", "done")  # 简化：真实现走 MySQL 唯一约束
        executed.append(idem_key)
        return "executed"

    # A 领锁执行（副作用落账）
    token_a = acquire_task_lock(redis_client, task_id)
    r1 = _run_task(token_a, idem_key="side-effect-1")
    assert r1 == "executed"

    # 模拟锁失效场景：A 超时未释放（这里直接不释放），B 领到（TTL 后）——
    # 为了不等 30s，直接删键模拟 TTL 过期，测试焦点在第二道防线
    redis_client.delete(f"{PREFIX}:task:{task_id}")
    token_b = acquire_task_lock(redis_client, task_id)
    assert token_b is not None
    r2 = _run_task(token_b, idem_key="side-effect-1")
    assert r2 == "replayed", "幂等键挡住重复副作用"
    assert len(executed) == 1, "副作用只执行了一次"
    release_task_lock(redis_client, task_id, token_b)
