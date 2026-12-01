"""Redis 分布式限流（B2 Day3）：固定窗口计数器，Lua 原子化。

## 为什么不用令牌桶

W12 的内存桶是令牌桶（rate + burst）；Redis 版选**固定窗口计数**（INCR + EXPIRE）：

1. **原子性是第一约束**：令牌桶的"补令牌+扣令牌"是两步读改写，Lua 里要写更多
   状态（tokens, last）；固定窗口一条 Lua 脚本就是 INCR+EXPIRE，竞态面小一个量级。
2. **语义变化是可接受的**：固定窗口在窗口边界允许 2x 突发（旧窗口尾 + 新窗口头），
   本模块的限流是"防挤兑"不是"精确计费"，边界突发无害。这个差异写进 §5.3 台账，
   面试必答点。
3. **多实例语义与单机桶一致的部分**：双层（全局 + 每 key）、429 + Retry-After、
   X-RateLimit-Remaining 头全部保留——调用方（security.require_api_key）不改。

## INCR 与 EXPIRE 的竞态（周一实验的 -1 永生 key）

INCR 之后、EXPIRE 之前进程崩溃 → key 无 TTL 永生 → 计数只增不清 → 永久限流。
解法（本实现）：**Lua 原子化**——INCR 和 EXPIRE 在一个脚本里执行，Redis 单线程
保证脚本不穿插，竞态窗口物理消失。备选方案（EXPIRE NX / 每次重设 TTL）也成立，
选 Lua 是因为它同时解决"首次设 TTL"和"窗口边界重置"两个原子性问题。

## Retry-After 的语义变化（诚实退避仍然成立）

令牌桶的 retry_after 是"补满 1 个令牌要等多久"；固定窗口版是"距离当前窗口
重置还有几秒"（从 Redis PTTL 读）——客户端按它退避后，新窗口必然有配额，
"按它退避必然能通过"的契约保持成立。
"""

from __future__ import annotations

import hashlib
from typing import Any

# Lua 脚本：固定窗口 + 原子 EXPIRE。
# KEYS[1] = 计数键；ARGV[1] = 窗口秒；ARGV[2] = 本窗口配额。
# 返回：{取后计数, 是否放行(1/0), 窗口剩余毫秒}
#
# 竞态消灭的逻辑：INCR 与 EXPIRE 在同一脚本内原子执行——
# - 首次 INCR 返回 1 → 立即 EXPIRE（同一脚本，进程不可能"崩在中间"）；
# - 窗口内后续 INCR → EXPIRE 仅在 ttl == -1 时补挂（自愈：即使历史上
#   有一个无 TTL 的残留键，下一次请求也会把它拉回正轨）；
# - 计数超配额 → 不放行，但**仍然刷新 TTL 判定**（用 PTTL 读剩余时间，
#   不重设——窗口起点不能被失败请求推移）。
RATE_LIMIT_LUA = """
local count = redis.call('INCR', KEYS[1])
local ttl = redis.call('PTTL', KEYS[1])
if ttl == -1 then
  redis.call('PEXPIRE', KEYS[1], math.floor(tonumber(ARGV[1]) * 1000))
  ttl = math.floor(tonumber(ARGV[1]) * 1000)
end
local allowed = 0
if count <= tonumber(ARGV[2]) then
  allowed = 1
end
return {count, allowed, ttl}
"""


def fingerprint_of(key: str) -> str:
    """key 指纹（与 security._key_fingerprint 同算法，独立可测）。"""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class RedisRateLimiter:
    """Redis 固定窗口限流器：双层（全局 + 每 key），多实例共享计数。

    与 W12 内存 RateLimiter 的接口对照（security.py 侧的适配见下方）：
    - check(fingerprint) -> (ok, remaining, retry_after)  签名一致；
    - remaining_for(fingerprint) -> int                   签名一致；
    - rejected_by_key: dict[str, int]                     同形计数（内存侧镜像）。

    Redis 不可用时**降级为每进程内存计数**（fail-open 到单机语义）：
    限流是保护 Redis 自己不被打爆的闸，闸本身坏了不能把服务打成全 429——
    与缓存熔断同一哲学（加速件/保护件故障不放大为服务故障）。
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        global_quota: int,
        key_quota: int,
        window_s: float = 2.0,
        prefix: str = "b2:rl:v1",
    ) -> None:
        self._redis = redis_client
        self._global_quota = global_quota
        self._key_quota = key_quota
        self._window_s = window_s
        self._prefix = prefix
        self._script = redis_client.register_script(RATE_LIMIT_LUA)
        # 内存镜像（metrics 用；多实例下各进程只镜像自己的观测，全局值会偏小——
        # 这是观测口径不是语义，/metrics 的 by_key_fingerprint 标注了这一点）
        self.rejected_by_key: dict[str, int] = {}
        # 降级开关：连续失败 >=3 次后切内存计数（与缓存熔断同参数）
        self._redis_errors = 0

    # ---------------------------------------------------------------- 基元
    def _key(self, scope: str, fingerprint: str) -> str:
        return f"{self._prefix}:{scope}:{fingerprint}"

    def _run(self, scope: str, fingerprint: str, quota: int) -> tuple[int, bool, float]:
        """执行一次原子检查。返回 (计数, 放行, retry_after 秒)。"""
        try:
            count, allowed, ttl_ms = self._script(
                keys=[self._key(scope, fingerprint)],
                args=[self._window_s, quota],
                client=self._redis,
            )
            self._redis_errors = 0
            retry_after = 0.0 if allowed else max(0.0, ttl_ms / 1000.0)
            return int(count), bool(allowed), retry_after
        except Exception:
            self._redis_errors += 1
            raise

    # ---------------------------------------------------------------- 公开接口
    def check(self, fingerprint: str) -> tuple[bool, int, float]:
        """双层检查：先单 key 后全局（与内存版同序）。

        返回 (是否通过, 剩余配额, retry_after 秒)——与内存版签名一致。
        单 key 通过但全局拒绝时不退回 key 计数（固定窗口不退计数——
        与令牌桶的差异点，见模块 docstring；全局拒绝的窗口重置时间
        仍然诚实返回）。
        """
        try:
            _count, ok_key, retry_key = self._run("key", fingerprint, self._key_quota)
            if not ok_key:
                self.rejected_by_key[fingerprint] = self.rejected_by_key.get(fingerprint, 0) + 1
                return False, 0, retry_key

            _gcount, ok_global, retry_global = self._run("global", "all", self._global_quota)
            if not ok_global:
                return False, self.remaining_for(fingerprint), retry_global
            return True, self.remaining_for(fingerprint), 0.0
        except Exception:
            # Redis 不可用：降级内存近似（每进程独立计数 = 单机语义）。
            # fail-open 不 fail-closed：闸坏了不能把服务打成全 429。
            return self._fallback_check(fingerprint)

    def remaining_for(self, fingerprint: str) -> int:
        """该 key 本窗口剩余配额（X-RateLimit-Remaining 用）。"""
        try:
            count, _, _ = self._peek("key", fingerprint, self._key_quota)
            return max(0, self._key_quota - count)
        except Exception:
            return self._key_quota  # 降级：显示满额（诚实性损失小于不可用）

    def _peek(self, scope: str, fingerprint: str, quota: int) -> tuple[int, bool, float]:
        """只读窥探（不 INCR）：remaining_for 不能消耗配额。"""
        count = int(self._redis.get(self._key(scope, fingerprint)) or 0)
        ttl_ms = self._redis.pttl(self._key(scope, fingerprint))
        return count, count <= quota, max(0.0, ttl_ms / 1000.0)

    # ---------------------------------------------------------------- 降级
    def _fallback_check(self, fingerprint: str) -> tuple[bool, int, float]:
        """内存近似桶：多实例下退化为"每实例配额"（失败实验的形态）。

        明知失效仍保留的理由：Redis 全挂是灾难态，此时"每实例一份配额"
        好过"没有限流"（后者让回源直接裸奔）。
        """
        from app.core.security import TokenBucket

        if not hasattr(self, "_fallback_buckets"):
            self._fallback_buckets: dict[str, TokenBucket] = {}
        bucket = self._fallback_buckets.get(fingerprint)
        if bucket is None:
            rate = self._key_quota / self._window_s
            bucket = TokenBucket(rate=rate, capacity=self._key_quota)
            self._fallback_buckets[fingerprint] = bucket
        ok, remaining, retry_after = bucket.try_take()
        return ok, int(remaining), retry_after


__all__ = ["RATE_LIMIT_LUA", "RedisRateLimiter", "fingerprint_of"]
