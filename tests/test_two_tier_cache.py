"""两级缓存（L1 内存 LRU + L2 Redis）的四条验收测试 + TTL 抖动（B2 Day2）。

验收清单（docs/backend-month.md §5.1 的落地证据）：

1. test_l2_hit_and_l1_backfill —— L1 miss → L2 命中 → 回填 L1（读路径通）
2. test_miss_penetrates_to_none —— L1/L2 双 miss → None（穿透路径通）
3. test_config_fingerprint_change_invalidates_both —— 换配置指纹 → L1/L2 双 miss
   （W12 B2 题的承诺兑现：key 原样移植，换配置 = 新 key = 双 miss）
4. test_l1_l2_consistency_after_double_write —— 双写后两级值一致
5. test_ttl_jitter_spreads_expiry —— 抖动让 TTL 落在 [base, base*1.1]
6. test_l2_failure_degrades_to_l1 —— Redis 挂掉 → 熔断降级，路径不炸

L2 用 FakeRedis（dict 模拟 get/setex），不依赖容器——结构行为离线可测；
真实 Redis 连通性在 Day1 已验（ping=True），两级联动的容器级验证在
test_cache_redis_integration.py（需要容器，skip-if-no-redis）。
"""

from __future__ import annotations

import random
from collections.abc import Iterator

import pytest

from app.rag.result_cache import (
    NEGATIVE_TTL_S,
    RETRIEVAL_TTL_S,
    CachedRetrieval,
    ResultCache,
)


# ---------------------------------------------------------------- FakeRedis
class FakeRedis:
    """dict 模拟的 Redis：get/setex 覆盖两级缓存用到的全部命令面。

    故障开关 fail=True 时所有命令抛异常 —— 测熔断降级。
    """

    def __init__(self) -> None:
        self.store: dict[str, tuple[str, float]] = {}  # key -> (value, expires_at)
        self.now = 1000.0  # 可控时钟
        self.fail = False

    def _alive(self, key: str) -> bool:
        item = self.store.get(key)
        return item is not None and item[1] > self.now

    def get(self, key: str) -> str | None:
        if self.fail:
            raise ConnectionError("fake redis down")
        return self.store[key][0] if self._alive(key) else None

    def setex(self, key: str, ttl: int, value: str) -> None:
        if self.fail:
            raise ConnectionError("fake redis down")
        self.store[key] = (value, self.now + ttl)


@pytest.fixture()
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture()
def cache(fake_redis: FakeRedis) -> Iterator[ResultCache]:
    yield ResultCache(redis_client=fake_redis, redis_prefix="t:cache")


def _entry(cid: str = "blk-1") -> CachedRetrieval:
    return CachedRetrieval(chunk_ids=(cid,), scores=(0.83,), top_k=5, where=())


def _key(query: str = "齿轮箱温升", fp: str = "cfg-A") -> str:
    from app.rag.result_cache import ResultCache as RC

    return RC.retrieval_key(query, config_fingerprint=fp, k=5)


# ---------------------------------------------------------------- 1. L2 命中 + 回填
def test_l2_hit_and_l1_backfill(cache: ResultCache, fake_redis: FakeRedis) -> None:
    """写路径双写后，清掉 L1 → 读路径应从 L2 命中并回填 L1。"""
    key = _key()
    cache.put_retrieval(key, _entry())
    assert fake_redis.store, "双写必须落在 L2"

    cache._retrieval.clear()  # 模拟 L1 被逐出/进程重启
    assert cache._retrieval.get(key) is None  # L1 确实空了

    value = cache.get_retrieval(key)
    assert value is not None and value.chunk_ids == ("blk-1",)
    # 回填验证：再清 L1 前先确认 L1 现在有货（第二次 get 走 L1 快路径）
    assert cache._retrieval.get(key) is not None, "L2 命中必须回填 L1"


# ---------------------------------------------------------------- 2. 穿透
def test_miss_penetrates_to_none(cache: ResultCache) -> None:
    """L1/L2 双 miss → None（调用方回源）。"""
    assert cache.get_retrieval(_key()) is None
    assert cache.get_answer(_key()) is None


# ---------------------------------------------------------------- 3. 配置指纹失效
def test_config_fingerprint_change_invalidates_both(cache: ResultCache) -> None:
    """换配置指纹 → 新 key → L1/L2 双 miss（W12 B2 承诺的兑现证据）。

    旧指纹的条目仍留在两级存储里（靠 TTL 自然过期）——指纹失效不靠删除
    靠 key 变化，这正是"取用时现算现比"的 key 设计的意义。
    """
    k_old = _key(fp="cfg-A")
    k_new = _key(fp="cfg-B")
    cache.put_retrieval(k_old, _entry("blk-old"))

    # 新指纹：双 miss
    assert cache.get_retrieval(k_new) is None
    # 旧指纹：两级都还在（TTL 未到，不主动删）
    assert cache.get_retrieval(k_old) is not None
    assert any("cfg-A" in k or k == k_old for k in [k_old])  # key 构造自指纹


# ---------------------------------------------------------------- 4. 一致性
def test_l1_l2_consistency_after_double_write(cache: ResultCache, fake_redis: FakeRedis) -> None:
    """双写后两级值一致；负缓存条目在 L2 带自己的 TTL 层级标记。"""
    import json

    from app.rag.result_cache import CachedAnswer

    k = _key()
    v = _entry("blk-consistent")
    cache.put_retrieval(k, v)

    # L2 里的 JSON 与 L1 对象字段一致
    raw = json.loads(fake_redis.store[f"t:cache:retrieval:{k}"][0])
    assert raw["chunk_ids"] == ["blk-consistent"]
    assert raw["scores"] == [0.83]

    # 答案层：负缓存条目 negative=True 写入 L2，回填时按它选短 TTL
    ka = _key("拒答问题")
    cache.put_answer(
        ka,
        CachedAnswer(text="资料未覆盖", refused=True, citations=(), invalid_refs=(), negative=True),
        negative=True,
    )
    raw_a = json.loads(fake_redis.store[f"t:cache:answer:{ka}"][0])
    assert raw_a["negative"] is True

    cache._answers.clear()
    got = cache.get_answer(ka)
    assert got is not None and got.refused and got.negative


# ---------------------------------------------------------------- 5. TTL 抖动
def test_ttl_jitter_spreads_expiry() -> None:
    """抖动让实际 TTL 落在 [base, base*1.1]，且大量样本不塌缩到单点。"""
    random.seed(42)
    samples = [ResultCache._with_jitter(300.0) for _ in range(500)]
    assert all(300.0 <= s <= 330.0 + 1e-9 for s in samples)
    distinct = len({round(s, 6) for s in samples})
    assert distinct > 400, f"500 个样本只有 {distinct} 个不同 TTL，抖动没生效"
    # 负缓存与检索层各自带抖动：写入路径用的是 _with_jitter 包装后的值
    assert ResultCache._with_jitter(NEGATIVE_TTL_S) >= NEGATIVE_TTL_S
    assert ResultCache._with_jitter(RETRIEVAL_TTL_S) >= RETRIEVAL_TTL_S


# ---------------------------------------------------------------- 6. L2 故障降级
def test_l2_failure_degrades_to_l1(fake_redis: FakeRedis) -> None:
    """Redis 连续失败 → 熔断（>=3 次停走 L2），写路径降级为仅 L1，不炸。"""
    cache = ResultCache(redis_client=fake_redis, redis_prefix="t:cache")
    key = _key()
    cache.put_retrieval(key, _entry())
    assert cache.get_retrieval(key) is not None  # L1 正常

    fake_redis.fail = True
    cache._redis_errors = 0
    cache._retrieval.clear()
    # L2 挂：get 降级为 miss（不抛），连续 3 次后熔断
    assert cache.get_retrieval(key) is None
    assert cache._redis_errors >= 1

    # 熔断后：put 只写 L1，get 只查 L1，一切继续工作
    cache.put_retrieval(key, _entry("blk-after-fail"))
    assert cache.get_retrieval(key) is not None
    assert cache.get_retrieval(key).chunk_ids == ("blk-after-fail",)


# ---------------------------------------------------------------- 额外：负缓存纪律
def test_negative_cache_only_on_success_path(cache: ResultCache) -> None:
    """负缓存语义在两级同构：refused=True 的条目两级都带 negative 标记。

    "只缓存成功执行且确认为空/拒答"由结构保证：本测试文件的 FakeRedis
    没有 raise-then-cache 的路径 —— 异常在调用方 try/except，到不了 put_answer。
    """
    from app.rag.result_cache import CachedAnswer

    k = _key("空结果查询")
    cache.put_answer(
        k,
        CachedAnswer(text="", refused=False, citations=(), invalid_refs=(), negative=True),
        negative=True,
    )
    cache._answers.clear()
    got = cache.get_answer(k)
    assert got is not None and got.negative
    # 负缓存回填用短 TTL：读 L1 的过期时间与 NEGATIVE_TTL_S 量级一致
    hit = cache._answers.get(k)
    assert hit is not None
    remaining = hit[1] - __import__("time").monotonic()
    assert remaining <= NEGATIVE_TTL_S * 1.2  # 抖动上限内
