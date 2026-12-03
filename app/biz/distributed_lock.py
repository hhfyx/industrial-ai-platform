"""Redis 分布式锁（B2 Day4 提升 + Day5 应用）。

## 设计（细节三件的取舍见 docs/backend-month.md §5.4）

1. **TTL 防死锁**：持锁进程崩溃 → 无人 DEL → 锁靠 TTL 自动过期自愈。
   没有 TTL 的锁 = 一次崩溃永久锁死（INCR 无 TTL 永生的同款教训）。
2. **watchdog 续期**：业务比 TTL 长时需要后台续命（Redisson 思路：独立线程
   每 TTL/3 续一次）。本项目选**简单版**：「业务上限 < TTL」纪律
   （定时任务执行上限 10s，锁 TTL 30s）。取舍理由：watchdog 引入后台线程
   与「续期失败算谁的」新竞态面，单任务单持锁者场景下复杂度不划算。
3. **可重入不做**：可重入需要「锁值记持有者 + 计数」。本模块的锁保护
   "同一个任务不被两个实例同时跑"，持锁者天然唯一、无递归抢锁路径——
   为不存在的需求上计数结构是负资产。

## 与幂等账本 / 乐观锁的分工（Day5 关系表，面试高频）

三者防三种不同的病，两层都要（锁防"重复开始"，幂等防"重复副作用"）：

| 机制 | 防的病 | 时间尺度 | 载体 |
| --- | --- | --- | --- |
| 分布式锁 | **重复开始**（两个 worker 同时领同一个任务） | 秒级 TTL（执行权是短暂的） | Redis SET NX EX |
| 幂等键 | **重复副作用**（同一个副作用被执行两次） | 永久（幂等键表，DB 唯一约束） | MySQL idempotency_keys |
| 乐观锁 | **提交点冲突**（两个写并发提交，后写覆盖先写） | 事务瞬间（version 校验） | contracts.version |

Day5 应用（`acquire_task_lock`）：任务领取时抢 `lock:task:{id}`，
抢到的 worker 才执行。锁的互斥挡住"重复开始"；就算锁失效（超时/崩溃），
任务执行体内的幂等键 + 乐观锁仍然挡住"重复副作用"——**锁不是唯一的防线，
是第一道**。
"""

from __future__ import annotations

import uuid
from typing import Any

PREFIX = "b2:lock:v1"

RELEASE_LUA = (
    'if redis.call("get", KEYS[1]) == ARGV[1] then '
    'return redis.call("del", KEYS[1]) '
    "else return 0 end"
)


class TokenLock:
    """Redis 分布式锁：uuid token 锁值 + Lua 原子释放。

    acquire() 返回 token（None = 没抢到，调用方快速返回不忙等）；
    release(token) 只在「锁值 == 自己的 token」时删除——持有者超时后
    释放不会误删别人的锁（事故链见 §5.4 与测试的事故复现）。
    """

    def __init__(
        self, client: Any, name: str, ttl_s: float = 30.0, *, prefix: str = PREFIX
    ) -> None:
        self._client = client
        self._key = f"{prefix}:{name}"
        self._ttl = int(ttl_s)
        self._release_script = client.register_script(RELEASE_LUA)

    def acquire(self) -> str | None:
        token = uuid.uuid4().hex
        if self._client.set(self._key, token, nx=True, ex=self._ttl):
            return token
        return None

    def release(self, token: str | None) -> bool:
        """原子释放：比对通过才删。返回是否真的删掉了。"""
        if not token:
            return False
        return bool(self._release_script(keys=[self._key], args=[token]))


def acquire_task_lock(client: Any, task_id: str, *, ttl_s: float = 30.0) -> str | None:
    """任务领取锁（Day5 应用）：双实例防同一任务被两个 worker 重跑。

    锁名 `lock:task:{id}`——task_id 是全局唯一的任务标识，
    锁的粒度就是"这个任务的一次执行权"。
    返回 token（执行完在 finally 里 release），None = 别的 worker 在跑。
    """
    return TokenLock(client, f"task:{task_id}", ttl_s=ttl_s).acquire()


def release_task_lock(client: Any, task_id: str, token: str | None, *, ttl_s: float = 30.0) -> bool:
    """与 acquire_task_lock 配对释放（同键构造规则）。"""
    return TokenLock(client, f"task:{task_id}", ttl_s=ttl_s).release(token)


__all__ = ["PREFIX", "RELEASE_LUA", "TokenLock", "acquire_task_lock", "release_task_lock"]
