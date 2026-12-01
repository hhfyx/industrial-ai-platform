"""两级缓存的容器级集成测试（真实 biz-redis，skip-if-not-running）。

离线的 test_two_tier_cache.py 用 FakeRedis 验证结构行为；本文件用真 Redis
验证 FakeRedis 模拟不到的部分：

1. TTL 真的会过期（FakeRedis 的可控时钟不会自己走）
2. 跨"进程"（两个独立 ResultCache 实例共享同一个真 Redis）的 L2 一致性 ——
   这是"双实例部署"的最小复现，也是必答问题「跨实例 L1 各自为政靠 TTL 收敛」
   的正面证据：L2 是共享真相，L1 是各自的影子。

用 get_redis_sync（同步客户端）：ResultCache 的 L2 包装是同步方法，
redis.asyncio 的命令返回 coroutine（实测踩坑，见 redis_client.get_redis_sync docstring）。
"""

from __future__ import annotations

import asyncio
import time

import pytest

from app.biz.redis_client import get_redis_sync
from app.rag.result_cache import CachedAnswer, CachedRetrieval, ResultCache

_redis_ready: bool | None = None


def _redis_available() -> bool:
    global _redis_ready
    if _redis_ready is None:
        try:
            get_redis_sync().ping()
            _redis_ready = True
        except Exception:
            _redis_ready = False
    return _redis_ready


pytestmark = pytest.mark.skipif(not _redis_available(), reason="biz-redis 容器未运行")

PREFIX = "t:integ"


def _fresh_cache() -> ResultCache:
    return ResultCache(redis_client=get_redis_sync(), redis_prefix=PREFIX)


def _key(query: str = "集成测试查询") -> str:
    return ResultCache.retrieval_key(query, config_fingerprint="integ-cfg", k=5)


@pytest.fixture(autouse=True)
def _cleanup() -> None:
    """测试前清掉本前缀的 L2 键（真实 Redis 不会自己消失）。"""
    try:
        client = get_redis_sync()
        keys = list(client.scan_iter(f"{PREFIX}:*"))
        if keys:
            client.delete(*keys)
    except Exception:
        pass
    yield


def test_real_redis_ttl_expires() -> None:
    """真 TTL：短 TTL 覆盖写入，等 1.3s 后键真消失（FakeRedis 时钟不会自己走）。"""
    cache = _fresh_cache()
    key = ResultCache.answer_key("过期实验", context_fp="fp", prompt_fp="fp", model="m")
    cache.put_answer(
        key,
        CachedAnswer(text="x", refused=True, citations=(), invalid_refs=(), negative=True),
        negative=True,
    )
    client = get_redis_sync()
    l2_key = f"{PREFIX}:answer:{key}"
    assert client.exists(l2_key), "双写必须落在真 Redis"
    # 用 1 秒 TTL 覆盖（NEGATIVE_TTL_S=120 太长等不起；此处验证的是 Redis 的 TTL 语义）
    client.setex(
        l2_key, 1, '{"text":"x","refused":true,"citations":[],"invalid_refs":[],"negative":true}'
    )
    time.sleep(1.3)
    assert not client.exists(l2_key), "真 Redis 的 TTL 必须真的过期"
    # 过期后读路径 = 双 miss（L1 已清）
    cache._answers.clear()
    assert cache.get_answer(key) is None


def test_cross_instance_l2_consistency() -> None:
    """两个独立 ResultCache 实例（模拟双实例部署）：A 写，B 经 L2 命中。

    必答问题的正面证据：A/B 的 L1 互不可见（各自为政），但 L2 是共享真相 ——
    B 在 L1 miss 后从 L2 拿到 A 写的值并回填自己的 L1。
    """
    cache_a = _fresh_cache()
    cache_b = _fresh_cache()

    key = _key()
    value = CachedRetrieval(chunk_ids=("blk-shared",), scores=(0.9,), top_k=5, where=())
    cache_a.put_retrieval(key, value)

    # B 的 L1 从未见过这条
    assert cache_b._retrieval.get(key) is None
    # B 从共享 L2 命中
    got = cache_b.get_retrieval(key)
    assert got is not None and got.chunk_ids == ("blk-shared",)
    # B 的 L1 现在有了自己的影子
    assert cache_b._retrieval.get(key) is not None


def test_async_context_usable_from_event_loop() -> None:
    """接入点（cached_qa）跑在事件循环里——同步 L2 包装在 async 函数内可用。

    同步 Redis 命令在异步路径里会短暂阻塞事件循环，但命令是本机微秒级，
    且保持同步包装不改接入点签名（B2 约束：替换实现不改调用方）。
    """

    async def _roundtrip() -> str | None:
        cache = _fresh_cache()
        key = _key("async 往返")
        cache.put_retrieval(
            key,
            CachedRetrieval(chunk_ids=("blk-async",), scores=(1.0,), top_k=5, where=()),
        )
        cache._retrieval.clear()
        got = cache.get_retrieval(key)
        await asyncio.sleep(0)  # 让出循环：证明同步调用没有吞掉循环调度
        return got.chunk_ids[0] if got else None

    assert asyncio.run(_roundtrip()) == "blk-async"
