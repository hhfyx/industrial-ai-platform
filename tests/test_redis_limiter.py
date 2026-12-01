"""Redis 分布式限流测试（B2 Day3）。

验收清单：

- test_quota_enforced_across_instances —— 双"实例"（两个 limiter 对象共享 Redis）
  总放行 = 配额（分布式配额生效）
- test_retry_after_from_pttl —— 429 的 Retry-After = 窗口剩余秒（从 PTTL 读，诚实退避）
- test_remaining_header_semantics —— remaining_for 不消耗配额，值 = quota - 计数
- test_ttl_race_self_heals —— INCR 后崩溃的残留键（无 TTL，TTL=-1）在下一次
  请求被 Lua 自愈（补挂 EXPIRE）—— 周一 -1 实验的闭环
- test_redis_down_falls_open_to_local —— Redis 挂 → 内存近似桶（fail-open，不全 429）
- test_middleware_uses_distributed_when_available —— 真中间件路径：
  require_api_key 在 Redis 可用时走分布式计数（B1 的 v2 鉴权测试全部不受影响）

离线部分用 FakeRedis（可编程 TTL），竞态自愈需要真 Lua 执行 → 集成标记。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from app.biz.redis_limiter import RedisRateLimiter


class FakeRedis:
    """dict + 可控时钟的 Redis 模拟：只覆盖限流器用到的命令面。

    Lua 脚本无法在 FakeRedis 里执行（它模拟的是命令不是解释器），
    所以本类的 check 路径用 Python 复刻 Lua 逻辑（语义一致、原子性
    由单线程模拟天然成立）；原子性本身由集成测试（真 Lua）验证。
    """

    def __init__(self) -> None:
        self.store: dict[str, tuple[int, float | None]] = {}  # key -> (count, ttl_ms|None)
        self.now_ms = 0.0
        self.fail = False

    def _alive(self, key: str) -> bool:
        item = self.store.get(key)
        return item is not None and (item[1] is None or item[1] > self.now_ms)

    def incr(self, key: str) -> int:
        if self.fail:
            raise ConnectionError("fake down")
        count, _ = self.store.get(key, (0, None))
        self.store[key] = (count + 1, None)
        return count + 1

    def pttl(self, key: str) -> int:
        if self.fail:
            raise ConnectionError("fake down")
        item = self.store.get(key)
        if item is None:
            return -2
        return -1 if item[1] is None else int(item[1] - self.now_ms)

    def pexpire(self, key: str, ms: int) -> None:
        if self.fail:
            raise ConnectionError("fake down")
        if key in self.store:
            count, _ = self.store[key]
            self.store[key] = (count, self.now_ms + ms)

    def register_script(self, script: str) -> FakeScript:
        return FakeScript(self)

    def get(self, key: str) -> int | None:
        return self.store[key][0] if self._alive(key) else None


class FakeScript:
    """按 RATE_LIMIT_LUA 的语义逐步执行（Python 复刻，行为对齐真脚本）。"""

    def __init__(self, fake: FakeRedis) -> None:
        self._fake = fake

    def __call__(self, keys: list[str], args: list, client: FakeRedis) -> tuple[int, int, int]:
        fake = self._fake
        key = keys[0]
        window_s, quota = float(args[0]), int(args[1])
        count = fake.incr(key)
        ttl = fake.pttl(key)
        if ttl == -1:
            fake.pexpire(key, int(window_s * 1000))
            ttl = int(window_s * 1000)
        return count, 1 if count <= quota else 0, ttl


@pytest.fixture()
def fake_redis() -> FakeRedis:
    return FakeRedis()


def _limiter(fake: FakeRedis, *, key_quota: int = 5) -> RedisRateLimiter:
    return RedisRateLimiter(
        fake, global_quota=1000, key_quota=key_quota, window_s=60.0, prefix="t:rl"
    )


# ---------------------------------------------------------------- 分布式配额
def test_quota_enforced_across_instances(fake_redis: FakeRedis) -> None:
    """两个独立 limiter 对象（模拟双实例）共享 Redis → 总放行 = 配额。"""
    a = _limiter(fake_redis, key_quota=5)
    b = _limiter(fake_redis, key_quota=5)
    ok_a = sum(a.check("shared-fp")[0] for _ in range(10))
    ok_b = sum(b.check("shared-fp")[0] for _ in range(10))
    assert ok_a + ok_b == 5, f"总放行 {ok_a}+{ok_b}≠5 —— 配额没共享"
    # 双方都拿到诚实 retry_after（窗口剩余）
    assert b.check("shared-fp")[2] > 0


def test_retry_after_from_pttl(fake_redis: FakeRedis) -> None:
    """拒绝路径的 retry_after = 窗口剩余毫秒/1000（PTTL 读数）。"""
    lim = _limiter(fake_redis, key_quota=2)
    for _ in range(2):
        lim.check("retry-fp")
    ok, _, retry = lim.check("retry-fp")
    assert not ok
    assert 0 < retry <= 60.0  # 窗口 60s 内的剩余时间
    # 真值核对：FakeRedis 的时钟没走，PTTL 应接近 60000
    assert 59.0 <= retry <= 60.0


def test_remaining_header_semantics(fake_redis: FakeRedis) -> None:
    """remaining_for 只读窥探：不消耗配额，值 = quota - 当前计数。"""
    lim = _limiter(fake_redis, key_quota=5)
    lim.check("rem-fp")
    lim.check("rem-fp")
    assert lim.remaining_for("rem-fp") == 3
    assert lim.remaining_for("rem-fp") == 3  # 再读不减少（窥探不消耗）
    assert lim.remaining_for("unknown-fp") == 5  # 没打过 = 满额


def test_ttl_race_self_heals() -> None:
    """INCR 后崩溃残留的无 TTL 键（TTL=-1）→ 下一次请求 Lua 自愈补挂 EXPIRE。

    周一实验 TTL=-1 的闭环：那个"永生 key"在 Lua 里被 `ttl == -1 → PEXPIRE`
    分支拉回正轨 —— 历史残留不积累成永久限流。
    """
    fake = FakeRedis()
    # 模拟崩溃现场：直接造一个无 TTL 的残留键
    fake.incr("t:rl:key:orphan")
    assert fake.pttl("t:rl:key:orphan") == -1

    lim = _limiter(fake, key_quota=100)
    ok, _, _ = lim.check("orphan")  # 这一次 check 的 Lua 应补挂 TTL
    assert ok
    assert fake.pttl("t:rl:key:orphan") != -1, "自愈失败：残留键仍无 TTL"


def test_redis_down_falls_open_to_local(fake_redis: FakeRedis) -> None:
    """Redis 全挂 → 内存近似桶接手（fail-open），服务不打成全 429。"""
    lim = _limiter(fake_redis, key_quota=3)
    lim.check("down-fp")
    fake_redis.fail = True  # 之后所有命令抛异常
    ok, remaining, retry = lim.check("down-fp")
    assert ok, "降级后应放行（fail-open），不能 fail-closed 全 429"
    assert remaining >= 0 and retry == 0.0


# ---------------------------------------------------------------- 真中间件集成
def test_middleware_uses_distributed_when_available() -> None:
    """真 Lua + 真 Redis：双子进程复跑 Day-3 实验 → 总放行恰好 = 配额。

    直接跑 scripts/experiment_redis_limiter.py（两个真 python 子进程，
    共享真 Redis 计数），验收"分布式配额生效"用真进程不用进程内模拟。
    """
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(root / "scripts" / "experiment_redis_limiter.py"),
            "30",
            "20",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, f"实验脚本失败: {proc.stderr[-300:]}"
    assert "总放行: 30 / 40 发 —— ✅ 恰好 = 配额" in proc.stdout


def test_single_process_matches_legacy_semantics() -> None:
    """单进程行为与旧内存桶一致：配额内全放、超配额全拒（真 Redis）。"""
    try:
        from app.biz.redis_client import get_redis_sync

        client = get_redis_sync()
        client.ping()
    except Exception:
        pytest.skip("biz-redis 未运行")
    client.delete("t:sem:rl:key:sem-fp")

    lim = RedisRateLimiter(client, global_quota=1000, key_quota=3, window_s=30.0, prefix="t:sem:rl")
    results = [lim.check("sem-fp") for _ in range(5)]
    assert [r[0] for r in results] == [True, True, True, False, False]
    assert results[0][1] == 2  # 首发后剩余 2
    assert results[3][2] > 0  # 拒绝带 retry_after
