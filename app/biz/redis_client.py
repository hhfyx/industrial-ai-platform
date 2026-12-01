"""Redis 异步客户端装配（B2 Day1，docs/backend-month.md §五）。

装配纪律与 `app/biz/db.py` 同款（三条都一样）：

- 客户端是 `lru_cache` 进程级单例 —— 连接池绝不能每请求新建；
- 配置从环境变量读（.env 经 load_biz_env 注入），**未设置时用默认值**
  （与 MySQL 的"缺 URL 拒绝构造"不同：Redis 在本模块是加速件不是真相源，
  连不上可以降级——这个差异在 Wednesday 限流 TTL 时再展开）；
- `decode_responses=True`：本模块只用字符串结构（计数器/缓存/锁值），
  让 redis-py 直接返回 str 而不是 bytes，省掉每个调用点的 decode 噪音。

连接池 `max_connections` 必须显式设置的理由：redis-py 默认池上限很大
（实质是不限），而限流场景每请求至少 2-3 条命令（读桶+写桶+TTL），
不限连接会在突发时把 Redis 的单线程事件循环压出排队延迟——
显式 64 与 MySQL 池(20)+并发测试(25) 的量级对齐，且是"想扩先改配置"的显式决策。

为什么端口默认 6380：docker-compose.biz.yml 把容器 6379 映射到宿主机 6380，
避开本机可能已装的 Redis（同 MySQL 用 3307 的理由）。
"""

from __future__ import annotations

import os
from functools import lru_cache

from redis.asyncio import ConnectionPool, Redis

from app.biz.db import load_biz_env

REDIS_URL_ENV = "BIZ_REDIS_URL"
REDIS_POOL_ENV = "BIZ_REDIS_POOL_SIZE"

DEFAULT_POOL_SIZE = 64

load_biz_env()


def _redis_conn_kwargs() -> dict:
    """从环境变量组装连接参数。BIZ_REDIS_URL 完整形态优先，散变量兜底。

    URL 形态（推荐，一条变量说清所有连接参数）：
        redis://:密码@127.0.0.1:6380/0
    """
    url = os.environ.get(REDIS_URL_ENV, "").strip()
    if url:
        return {"url": url}
    # 散变量兜底：compose 默认映射 6380，密码默认与 compose 的 requirepass 一致
    password = os.environ.get("BIZ_REDIS_PASSWORD", "biz_redis_dev")
    return {
        "host": os.environ.get("BIZ_REDIS_HOST", "127.0.0.1"),
        "port": int(os.environ.get("BIZ_REDIS_PORT", "6380")),
        "password": password,
        "db": int(os.environ.get("BIZ_REDIS_DB", "0")),
    }


@lru_cache(maxsize=1)
def get_redis_pool() -> ConnectionPool:
    """进程级唯一的连接池。max_connections 显式设置 —— 见模块 docstring。"""
    size = os.environ.get(REDIS_POOL_ENV, "").strip()
    max_connections = int(size) if size.isdigit() and int(size) > 0 else DEFAULT_POOL_SIZE
    return ConnectionPool(
        **_redis_conn_kwargs(),
        decode_responses=True,
        max_connections=max_connections,
    )


@lru_cache(maxsize=1)
def get_redis() -> Redis:
    """进程级唯一的异步 Redis 客户端（基于共享连接池）。"""
    return Redis(connection_pool=get_redis_pool())


async def ping() -> bool:
    """连通性探针（验收锚点：脚本返回 True）。"""
    return bool(await get_redis().ping())


async def dispose_redis() -> None:
    """优雅关闭（应用 shutdown / 测试兜底）。

    ⚠ 必须在**创建连接的同一个事件循环**里调用：redis-py 的连接绑定在
    创建它的 loop 上（与 aiomysql 引擎同款，见 tests/biz_fixture.py
    「引擎随事件循环生灭」）。跨 asyncio.run() 调用 = 上个循环的连接悬空，
    析构时 RuntimeError: Event loop is closed —— 实测踩到（B2 Day1）。
    """
    client = get_redis()
    await client.aclose()
    await get_redis_pool().disconnect()
    get_redis.cache_clear()
    get_redis_pool.cache_clear()


def reset_redis_cache() -> None:
    """清掉客户端/池单例（测试切换 BIZ_REDIS_URL 后必须调用）。"""
    get_redis.cache_clear()
    get_redis_pool.cache_clear()


__all__ = [
    "REDIS_POOL_ENV",
    "REDIS_URL_ENV",
    "dispose_redis",
    "get_redis",
    "get_redis_pool",
    "ping",
    "reset_redis_cache",
]
