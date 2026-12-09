"""10 万行合同造数（B3 前哨，docs/backend-month.md §七）。

## 分布设计（数据不真实 = 索引选择性失真 = EXPLAIN 实验失效）

- **状态分布**（贴近真实审批业务的形状，不是均匀撒）：
  draft 20% / pending 30% / approved 40% / rejected 8% / cancelled 2%
  —— approved 最多（大多数合同最终会批），cancelled 最少（撤单是少数）。
  这个比例直接影响 idx_contracts_status_created 的选择性：status='cancelled'
  的 2% 是高选择性查询，status='approved' 的 40% 接近全表——B3 的 EXPLAIN
  实验要用这两端对比。
- **金额对数分布**：10 万上下最密（小额合同占多数，大额稀有）。
  实现：lognormal(mu=ln(10_000_000 分)=16.118, sigma=1.0)，截断到
  [1_00, 500_000_00] 分。阈值路由（≥10 万两级）在 10 万附近密度最高——
  正好把"两级审批节点"的样本做厚，B3 查这个边界最有料。
- **时间跨 12 个月**：created_at 均匀撒在过去 365 天——报表按月聚合
  才有 12 个桶可看，idx_contracts_status_created 的第二列（created_at）
  才有范围扫描的意义。

## 三种灌数方式（对比实验）

| 方式 | 事务数 | 实测（2000 行） |
| --- | --- | --- |
| 逐条 INSERT + 每条 commit | 2000 | 5.28s |
| executemany 批量（每 500 行一事务） | 4 | 0.20s（27x） |
| LOAD DATA LOCAL INFILE | 1 | 不可用：服务端 local_infile=OFF（默认安全配置） |

今日必答：逐条慢在**事务数**——每条一个事务 = 一次 fsync（单客户端
group commit 救不了）；批量把 5000 条合并成一个事务，redo log 一次刷。

## 踩过的坑（都在代码里留了痕）

1. **FK 1452 整批静默回滚**：customers 空时 executemany 每批 5000 行
   一起死，except/rollback 吞掉后脚本误报"1.65s 完成 10 万行"（表里 8 行）。
   修：先灌客户 + 失败上抛不吞 + 行数复核。
2. **自增空洞**：customers id 1..508 有 501 行（2-8 是空洞），customer_id
   不能假设连续——从表里 SELECT id 再生成。
3. **LIKE 的下划线**：'HT-SEED-%' 里的 _ 是单字符通配符，统计要
   ESCAPE '\\_'。
4. **LOAD DATA 的真实代价**：local_infile=OFF 是 MySQL 默认安全配置，
   开它=扩大攻击面；造数脚本不值得，executemany 秒级完成。

用法：
    python -X utf8 scripts/seed_contracts.py --rows 100000          # 全量
    python -X utf8 scripts/seed_contracts.py --rows 2000 --compare  # 三方式对比
    python -X utf8 scripts/seed_contracts.py --report               # 只看分布报告
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.biz.db import load_biz_env  # noqa: E402 — sys.path 先行

load_biz_env()

# ---------------------------------------------------------------- 分布参数
STATUS_WEIGHTS = {
    "draft": 20,
    "pending": 30,
    "approved": 40,
    "rejected": 8,
    "cancelled": 2,
}
STATUS_SEQUENCE = ["draft", "pending", "approved", "rejected", "cancelled"]

# 金额（分）：对数正态，中位数 10 万整，σ=1.0
# ln(10_000_000 分) ≈ 16.118 —— 单位是「分」，10 万元 = 10_000_000 分
AMOUNT_MU = 16.118
AMOUNT_SIGMA = 1.0
AMOUNT_MIN_CENTS = 1_00  # 1 元
AMOUNT_MAX_CENTS = 500_000_00  # 500 万

CUSTOMER_COUNT = 500  # 500 个客户承接 10 万合同（外键选择性真实）
BATCH_SIZE = 5000  # executemany 批大小 = 事务粒度
SEED_LIKE = "HT-SEED\\_%"


def pick_status(rng: random.Random) -> str:
    x = rng.random() * 100
    acc = 0.0
    for status in STATUS_SEQUENCE:
        acc += STATUS_WEIGHTS[status]
        if x < acc:
            return status
    return STATUS_SEQUENCE[-1]


def pick_amount_cents(rng: random.Random) -> int:
    amt = int(random.lognormvariate(AMOUNT_MU, AMOUNT_SIGMA))
    return max(AMOUNT_MIN_CENTS, min(AMOUNT_MAX_CENTS, amt))


def pick_created_at(rng: random.Random) -> datetime:
    days = rng.random() * 365
    seconds = rng.random() * 86400
    base = datetime(2025, 12, 9, 0, 0, 0)
    return base - timedelta(days=days, seconds=seconds)


def generate_rows(total: int, customer_ids: list[int], seed: int = 42) -> list[tuple]:
    """生成合同行元组。customer_ids 必须来自表里真实存在的 id——
    自增空洞（1..508 只有 501 行）会让 FK 1452 整批回滚。"""
    rng = random.Random(seed)
    rows = []
    for i in range(total):
        status = pick_status(rng)
        rows.append(
            (
                f"HT-SEED-{i:06d}",
                rng.choice(customer_ids),
                f"造数合同 #{i}",
                pick_amount_cents(rng),
                status,
                rng.randint(0, 4),
                "seed-script",
                pick_created_at(rng),
            )
        )
    return rows


def _sync_url() -> str:
    """Alembic 同款换驱动：aiomysql URL → pymysql（造数用同步更快）。"""
    from app.biz.db import DB_URL_ENV

    return os.environ.get(DB_URL_ENV, "").replace("+aiomysql", "+pymysql")


def _connect():
    from urllib.parse import unquote, urlparse

    import pymysql

    parsed = urlparse(_sync_url())
    return pymysql.connect(
        host=parsed.hostname or "127.0.0.1",
        port=parsed.port or 3306,
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        database=parsed.path.lstrip("/"),
        charset="utf8mb4",
        local_infile=True,
    )


def seed_customers(conn, count: int = CUSTOMER_COUNT) -> None:
    """先灌客户（FK 父表）。重跑时 name 唯一冲突逐个跳过。"""
    cur = conn.cursor()
    rng = random.Random(7)
    names = [f"造数客户-{i:04d}-{rng.randint(1000, 9999)}" for i in range(count)]
    try:
        cur.executemany(
            "INSERT INTO customers (name, tax_no, contact) VALUES (%s, %s, %s)",
            [
                (
                    n,
                    f"9133{rng.randint(10**10, 10**11 - 1)}",
                    f"张工 139{rng.randint(10**7, 10**8 - 1)}",
                )
                for n in names
            ],
        )
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM customers")
        print(f"  客户表: {cur.fetchone()[0]} 行（本脚本新增 {count}）")
    except Exception:
        conn.rollback()
        added = 0
        for n in names:
            try:
                cur.execute(
                    "INSERT INTO customers (name, tax_no, contact) VALUES (%s, %s, %s)",
                    (n, f"9133{rng.randint(10**10, 10**11 - 1)}", None),
                )
                conn.commit()
                added += 1
            except Exception:
                conn.rollback()
        cur.execute("SELECT COUNT(*) FROM customers")
        print(f"  客户表已存在（本次补 {added}，现共 {cur.fetchone()[0]} 行）")


def insert_row_by_row(rows: list[tuple], conn) -> float:
    """方式一：逐条 INSERT + 每条 commit（事务数 = 行数）。"""
    import time

    cur = conn.cursor()
    sql = (
        "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, "
        "status, version, created_by, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    start = time.perf_counter()
    for row in rows:
        try:
            cur.execute(sql, row)
            conn.commit()
        except Exception:
            conn.rollback()  # 单号重复（重跑）跳过
    return time.perf_counter() - start


def insert_executemany(rows: list[tuple], conn, *, batch: int = BATCH_SIZE) -> float:
    """方式二：executemany 批量 + 每 batch 行一个事务。

    失败必须上抛（不静默吞）：整批回滚时调用方要知道——实测教训：
    FK 1452 让每批 5000 行静默消失，脚本误报"1.65s 完成 10 万行"。
    """
    import time

    cur = conn.cursor()
    sql = (
        "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, "
        "status, version, created_by, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    start = time.perf_counter()
    for i in range(0, len(rows), batch):
        cur.executemany(sql, rows[i : i + batch])
        conn.commit()
    return time.perf_counter() - start


def insert_load_data(rows: list[tuple], conn) -> float:
    """方式三：LOAD DATA LOCAL INFILE。返回 -1 = 服务端拒绝
    （local_infile=OFF 是 MySQL 默认安全配置——这就是它的真实运维代价）。"""
    import csv
    import tempfile
    import time

    tmp = Path(tempfile.gettempdir()) / f"seed_contracts_{os.getpid()}.csv"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    cur = conn.cursor()
    start = time.perf_counter()
    try:
        cur.execute(
            "LOAD DATA LOCAL INFILE %s INTO TABLE contracts "
            "CHARACTER SET utf8mb4 FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '\"' "
            "LINES TERMINATED BY '\\r\\n' "
            "(contract_no, customer_id, title, amount_cents, status, version, "
            "created_by, @created_at) SET created_at = STR_TO_DATE(@created_at, '%Y-%m-%d %H:%i:%s.%f')",
            (str(tmp),),
        )
        conn.commit()
        elapsed = time.perf_counter() - start
        tmp.unlink(missing_ok=True)
        return elapsed
    except Exception as exc:
        conn.rollback()
        tmp.unlink(missing_ok=True)
        print(f"    LOAD DATA 失败: {str(exc)[:120]}")
        return -1.0


def report(conn) -> None:
    """分布自检：状态计数 / 金额直方图 / 时间跨度 / 选择性预览。"""
    cur = conn.cursor()
    # 前缀匹配不用 LIKE（下划线的 ESCAPE 在 f-string 里层级太乱），
    # 用范围比较：'HT-SEED-' <= no < 'HT-SEED.'（'.' 是 '-' 的后继）
    lo, hi = "HT-SEED-", "HT-SEED."

    print("== 状态分布（目标 20/30/40/8/2%）==")
    cur.execute(
        "SELECT status, COUNT(*) FROM contracts WHERE contract_no >= %s AND contract_no < %s GROUP BY status",
        (lo, hi),
    )
    total = 0
    got: dict[str, int] = {}
    for status, n in cur.fetchall():
        got[status] = n
        total += n
    for status in STATUS_SEQUENCE:
        n = got.get(status, 0)
        pct = n / total * 100 if total else 0
        print(f"  {status:<10} {n:>7}  {pct:5.1f}%")

    print("\n== 金额直方图（对数桶，单位元）==")
    cur.execute(
        "SELECT FLOOR(LOG10(amount_cents/100.0)) AS bucket, COUNT(*) "
        "FROM contracts WHERE contract_no >= %s AND contract_no < %s GROUP BY bucket ORDER BY bucket",
        (lo, hi),
    )
    for bucket, n in cur.fetchall():
        lo_y = 10**bucket
        bar = "█" * max(1, int(n / max(1, total) * 60))
        print(f"  {lo_y:>9,}~{lo_y * 10:>9,} 元  {n:>7}  {bar}")

    print("\n== 时间跨度 ==")
    cur.execute(
        "SELECT MIN(created_at), MAX(created_at), "
        "COUNT(DISTINCT DATE_FORMAT(created_at, %s)) "
        "FROM contracts WHERE contract_no >= %s AND contract_no < %s",
        ("%Y-%m", lo, hi),
    )
    mn, mx, months = cur.fetchone()
    print(f"  {mn} ~ {mx}（{months} 个月）")

    print("\n== 选择性预览（B3 EXPLAIN 的素材）==")
    cur.execute(
        "SELECT status, COUNT(*) FROM contracts WHERE contract_no >= %s AND contract_no < %s "
        "AND status IN ('cancelled','approved') GROUP BY status",
        (lo, hi),
    )
    for status, n in cur.fetchall():
        sel = n / total * 100 if total else 0
        tag = "高选择性" if sel < 5 else "接近全表，索引价值低"
        print(f"  status='{status}' → {sel:.1f}% 行（{tag}）")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--compare", action="store_true", help="三种方式小样本对比")
    parser.add_argument("--report", action="store_true", help="只打印分布报告")
    args = parser.parse_args()

    conn = _connect()
    try:
        if args.report:
            report(conn)
            return

        # 父表先灌：FK 1452 教训（客户空 → 每批 5000 行整批回滚静默消失）
        seed_customers(conn)

        # customer_id 用表里真实存在的 id（自增空洞不能假设连续）
        cur = conn.cursor()
        cur.execute("SELECT id FROM customers ORDER BY id")
        customer_ids = [int(r[0]) for r in cur.fetchall()]
        print(f"  客户 id 列表: {len(customer_ids)} 个（{customer_ids[0]}..{customer_ids[-1]}）")

        rows = generate_rows(args.rows, customer_ids)
        print(f"生成 {len(rows)} 行（seed=42 可复现）")

        if args.compare:
            sample = rows[:2000]
            print("\n== 三种灌数方式对比（各 2000 行）==")
            t1 = insert_row_by_row(sample, conn)
            print(f"  逐条 commit        : {t1:8.2f}s  （事务数 2000）")
            t2 = insert_executemany(sample, conn, batch=500)
            print(f"  executemany 批量   : {t2:8.2f}s  （事务数 4）")
            t3 = insert_load_data(sample, conn)
            if t3 < 0:
                print("  LOAD DATA INFILE   : 不可用 —— 服务端 local_infile=OFF（默认安全配置）")
            else:
                print(f"  LOAD DATA INFILE   : {t3:8.2f}s  （事务数 1）")
            print(f"\n  实测倍率: 批量比逐条快 {t1 / max(t2, 0.001):.0f}x")
            print("  选型：executemany——比逐条少 3 个数量级的事务数（2000→4）；")
            print("  LOAD DATA 要动服务端安全配置（local_infile=1），10 万行批量秒级完成，")
            print("  不值得为一个造数脚本改服务端。")
            return

        print(
            f"\n灌入 {len(rows)} 行（executemany, batch={BATCH_SIZE}，事务数 {len(rows) // BATCH_SIZE + 1}）..."
        )
        elapsed = insert_executemany(rows, conn)
        rate = len(rows) / elapsed if elapsed else 0
        print(f"完成: {elapsed:.2f}s（{rate:,.0f} 行/秒）")
        report(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
