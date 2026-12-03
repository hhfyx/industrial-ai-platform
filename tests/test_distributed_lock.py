"""分布式锁（B2 Day4）：错误版、正确版（Lua 释放）、互斥与误删测试。

## 事故复现（错误版，§5.4 台账）

错误版 = `SET NX EX` 抢锁 + 释放直接 `DEL`。事故链：
A 持锁 → A 业务超过 TTL → 锁自动过期 → B 抢到锁 → A 执行完 DEL
→ **删掉的是 B 的锁** → C 又能抢进来 → 互斥彻底失效。

test_broken_lock_deletes_someone_elses_lock 用可控时钟复现全链，
每一帧都能停下来看——这是"录进文档"的可复现形态。

## 正确版

锁值 = 唯一 token（uuid4）；释放 = Lua「GET 比对 == ARGV[1] 才 DEL」，
校验+删除原子化（Redis 单线程保证脚本不穿插），删的只会是自己的锁。

## 细节三件（清单 21:00–21:25，全部落在本文件 + backend-month.md §5.4）

1. **TTL 防死锁**：持锁进程崩溃 → 无人 DEL → 锁靠 TTL 自动过期，系统自愈。
   没有 TTL 的锁 = 一次崩溃永久锁死（周一 INCR 实验的同款教训）。
2. **watchdog 续期**：业务比 TTL 长时需要后台续命（Redisson 的方案，
   独立线程每 TTL/3 续一次，业务结束才停）。本项目选**简单版**：
   「业务上限 < TTL」的纪律约束（task exec 上限 10s，锁 TTL 30s），
   理由：watchdog 引入后台线程与「续期失败算谁的」的新竞态面，
   单任务单持锁者场景下复杂度不划算——取舍写进 §5.4。
3. **可重入不做**：可重入需要「锁值记录持有者 + 计数」，本模块的锁
   保护"同一个定时任务不被两个实例同时跑"，持锁者天然唯一、
   不存在递归再抢锁的路径——为不存在的需求上计数结构是负资产。

## 今日必答

为什么释放必须 Lua？GET 和 DEL 是两条命令，两步之间锁可能恰好过期
且被别人抢走——你 GET 到的是自己的 token，DEL 删掉的已经是别人的锁。
两步在 Redis 单线程里不是原子的（中间可以穿插任何别的客户端的命令）；
Lua 脚本把「校验+删除」变成一个原子命令，穿插不可能发生。
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from app.biz.redis_client import get_redis_sync

PREFIX = "t:lock"


# ============================================================ 错误版（事故教材）
class BrokenLock:
    """错误示范：SET NX EX 抢锁，释放直接 DEL——留给测试复现事故。

    **不许在生产代码使用**：它在这里的唯一价值是让误删事故可复现。
    """

    def __init__(self, client, name: str, ttl_s: float = 30.0) -> None:
        self._client = client
        self._key = f"{PREFIX}:broken:{name}"
        self._ttl = ttl_s

    def acquire(self) -> bool:
        # SET NX EX：不存在才设置——抢锁本身没毛病，毛病在释放
        return bool(self._client.set(self._key, "holder", nx=True, ex=int(self._ttl)))

    def release(self) -> None:
        self._client.delete(self._key)  # ← 事故根因：不看锁是谁的，直接删


# ============================================================ 正确版
class TokenLock:
    """正确版：uuid token + Lua 校验释放。

    acquire 返回 token（None = 没抢到）；release(token) 只在「锁值 == 自己的
    token」时删除——A 的 token 与 B 不同，A 释放时 Lua 比对失败，B 的锁安然无恙。
    """

    RELEASE_LUA = (
        'if redis.call("get", KEYS[1]) == ARGV[1] then '
        'return redis.call("del", KEYS[1]) '
        "else return 0 end"
    )

    def __init__(self, client, name: str, ttl_s: float = 30.0) -> None:
        self._client = client
        self._key = f"{PREFIX}:ok:{name}"
        self._ttl = int(ttl_s)
        self._release_script = client.register_script(self.RELEASE_LUA)

    def acquire(self) -> str | None:
        token = uuid.uuid4().hex
        if self._client.set(self._key, token, nx=True, ex=self._ttl):
            return token
        return None

    def release(self, token: str | None) -> bool:
        """原子释放：比对通过才删。返回是否真的删掉了（测试与监控用）。"""
        if not token:
            return False
        return bool(self._release_script(keys=[self._key], args=[token]))


@pytest.fixture()
def redis_client():
    try:
        client = get_redis_sync()
        client.ping()
    except Exception:
        pytest.skip("biz-redis 未运行")
    yield client
    keys = list(client.scan_iter(f"{PREFIX}:*"))
    if keys:
        client.delete(*keys)


# ============================================================ 事故复现
def test_broken_lock_deletes_someone_elses_lock(redis_client) -> None:
    """错误版事故链复现：A 超时 → B 抢到 → A 的 DEL 删掉 B 的锁。

    可控时钟用 TTL 短 + sleep 实现（1s TTL，A 业务 1.2s）——
    真实时间轴压缩到秒级，事故每一帧都真实发生。
    """
    lock_a = BrokenLock(redis_client, "incident", ttl_s=1)
    lock_b = BrokenLock(redis_client, "incident", ttl_s=1)

    assert lock_a.acquire(), "A 正常抢到"
    # A 的业务超过 TTL（睡 1.2s）：锁自动过期——TTL 防死锁在"帮"我们，
    # 但错误版没有 token 校验，帮倒忙了
    import time

    time.sleep(1.2)
    assert redis_client.get(f"{PREFIX}:broken:incident") is None, "锁已过期"
    assert lock_b.acquire(), "B 抢到（此时锁空闲，合法）"
    # A 业务做完了，回来释放——DEL 无差别删除
    lock_a.release()
    assert redis_client.get(f"{PREFIX}:broken:incident") is None, (
        "事故实锤：B 还持着锁，A 的 release 把 B 的锁删了"
    )
    # 事故后果：第三个协程现在能抢进来 —— 互斥失效
    lock_c = BrokenLock(redis_client, "incident", ttl_s=1)
    assert lock_c.acquire(), "C 进来了：同一时刻 B 和 C 都'持锁'"


# ============================================================ 正确版验收
def test_correct_lock_survives_timeout_release(redis_client) -> None:
    """同一事故时序换正确版：A 超时后释放，B 的锁安然无恙。"""
    lock_a = TokenLock(redis_client, "survive", ttl_s=1)
    lock_b = TokenLock(redis_client, "survive", ttl_s=1)
    import time

    token_a = lock_a.acquire()
    assert token_a
    time.sleep(1.2)  # A 超时
    token_b = lock_b.acquire()
    assert token_b, "B 抢到"
    lock_a.release(token_a)  # A 释放自己的（已过期的）锁
    assert redis_client.get(f"{PREFIX}:ok:survive") == token_b, (
        "B 的锁还在：Lua 比对发现锁值 != A 的 token，拒绝删除"
    )
    # B 自己的释放才生效
    assert lock_b.release(token_b) is True
    assert redis_client.get(f"{PREFIX}:ok:survive") is None


def test_release_wrong_token_is_noop(redis_client) -> None:
    """释放时 token 不对 → 什么都不发生（不抛错、不删锁）。"""
    lock = TokenLock(redis_client, "wrongtok", ttl_s=5)
    token = lock.acquire()
    assert lock.release("not-my-token") is False
    assert redis_client.get(f"{PREFIX}:ok:wrongtok") is not None, "锁还在"
    assert lock.release(token) is True  # 正确 token 才删得掉


# ============================================================ 互斥测试
def test_mutex_exactly_one_winner(redis_client) -> None:
    """两协程抢锁 → 恰好 1 成功 1 失败；失败方立即返回（不忙等）。"""
    results: list[str | None] = []
    started: list[float] = []

    async def _try(name: str, delay: float) -> None:
        await asyncio.sleep(delay)  # 错开起跑：制造真实竞争
        started.append(asyncio.get_running_loop().time())
        lock = TokenLock(redis_client, "mutex", ttl_s=5)
        results.append(lock.acquire())

    async def _run() -> None:
        await asyncio.gather(_try("a", 0.0), _try("b", 0.05))

    asyncio.run(_run())
    got = [r for r in results if r]
    assert len(got) == 1, f"恰好 1 个成功，实际 {len(got)}"
    # 失败方没有忙等：acquire 内无循环无重试，两次起跑时间差 = 人为 delay
    assert len(started) == 2


def test_hundred_coroutines_single_winner(redis_client) -> None:
    """100 协程抢同一把锁 → 恰好 1 成功（互斥的强度验证）。"""
    lock = TokenLock(redis_client, "hundred", ttl_s=5)

    async def _try() -> str | None:
        await asyncio.sleep(0)  # 让出循环，制造交错
        return lock.acquire()

    async def _run() -> list[str | None]:
        return await asyncio.gather(*(_try() for _ in range(100)))

    results = asyncio.run(_run())
    winners = [r for r in results if r]
    assert len(winners) == 1, f"100 抢 1：赢家应恰好 1 个，实际 {len(winners)}"
    # 失败方拿到 None 快速返回——没有重试循环、没有自旋
