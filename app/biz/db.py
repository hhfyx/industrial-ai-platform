"""MySQL 引擎与 Session 装配（docs/module-contract-approval.md §八 Day1 上午）。

装配纪律与 `app/core/deps.py` 同款：

- 引擎与 sessionmaker 都是 `lru_cache` 进程级单例 —— 连接池绝不能每请求新建；
- 配置从环境变量 `BIZ_DB_URL` 读，**未设置时引擎拒绝构造**（显式失败优于
  悄悄退化成 SQLite —— 本模块的价值全在 MySQL 的真实并发行为上，
  见方案文档「提醒 1」）。测试用 `reset_db_cache()` 换实现。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

DB_URL_ENV = "BIZ_DB_URL"
POOL_SIZE_ENV = "BIZ_DB_POOL_SIZE"

_BIZ_ENV_PREFIX = "BIZ_"


def load_biz_env() -> None:
    """从项目根目录 .env 只注入 `BIZ_*` 前缀的变量（不存在的不覆盖）。

    为什么不用 `dotenv.load_dotenv` 一把梭：它会把 .env 里**所有**变量
    （包括 LLM_API_KEY）灌进 os.environ —— tests/test_wiring.py 的
    「缺 key 必须启动炸」用 `_env_file=None` 排除 .env 文件，但拦不住
    已经被灌进进程环境的 key，测试就失去了意义。只认 BIZ_ 前缀，
    是"按需加载"和"不污染他人配置"的边界。
    """
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key.startswith(_BIZ_ENV_PREFIX):
            continue
        if key not in os.environ:  # 真实环境变量 > .env，与 pydantic-settings 优先级一致
            os.environ[key] = value.strip().strip('"').strip("'")


# 默认连接池 20：并发测试要同时开 20 个事务（方案文档 §5.1），
# 池小于并发数时请求会排队等连接 —— 不是死锁，但会让 409 变成慢响应。
DEFAULT_POOL_SIZE = 20


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _create_engine_kwargs() -> dict:
    """引擎构造参数。测试环境（BIZ_DB_POOL_NULLPOOL=1）用 NullPool。

    为什么：aiomysql 的池化连接绑定创建它的 asyncio 循环——pytest 里
    TestClient 的 portal 循环每测试新建，而引擎是进程级单例（lru_cache），
    第二个测试的循环 checkout 到第一个循环的连接时 pre_ping 当场崩
    （self._loop._proactor.send，'NoneType' object has no attribute
    'send'）。NullPool 每次 checkout 新建、归还即弃，无跨循环状态——
    测试正确性优先于连接复用；生产不用它（池收益是真实的）。
    """
    if os.environ.get("BIZ_DB_POOL_NULLPOOL", "").strip() == "1":
        from sqlalchemy import pool as sa_pool

        return {"poolclass": sa_pool.NullPool}
    return {
        "pool_size": _int_env(POOL_SIZE_ENV, DEFAULT_POOL_SIZE),
        "pool_pre_ping": True,
        "pool_recycle": 3600,
    }


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """进程级唯一的 async 引擎。url 缺失时抛错 —— 配置错误挡在启动时。"""
    load_biz_env()
    url = os.environ.get(DB_URL_ENV, "").strip()
    if not url:
        raise RuntimeError(
            f"环境变量 {DB_URL_ENV} 未设置。"
            "本模块只支持 MySQL（并发/ENUM/外键行为必须在 MySQL 上验证），"
            "不要用 SQLite 替代 —— 见 docs/module-contract-approval.md 提醒 1。"
        )
    return create_async_engine(url, **_create_engine_kwargs())


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """进程级唯一的 sessionmaker。事务边界由调用方 `async with session.begin()` 控制。"""
    return async_sessionmaker(get_engine(), expire_on_commit=False)


def reset_db_cache() -> None:
    """清掉引擎/sessionmaker 单例。测试切换 BIZ_DB_URL 后必须调用。"""
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()


async def dispose_engine() -> None:
    """优雅关闭连接池（应用 shutdown 时调用；测试兜底也用它）。"""
    engine = get_engine()
    await engine.dispose()
    reset_db_cache()


__all__ = [
    "DB_URL_ENV",
    "POOL_SIZE_ENV",
    "dispose_engine",
    "get_engine",
    "get_sessionmaker",
    "load_biz_env",
    "reset_db_cache",
]
