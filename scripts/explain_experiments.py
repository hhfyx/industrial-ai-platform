"""EXPLAIN 实战实验（B3 Day1，招牌一）——10 万行上的索引演化全记录。

三阶段（每阶段一次运行，stdout 留档）：

  --phase baseline   三条慢查询基线（无新索引时的 type/rows/耗时）
  --phase after      加索引后同样三条（type/rows/key 的变化）
  --phase leftmost   最左前缀三条实证：status 单独走 / created_at 单独不走 / 组合走

三条查询（对应清单）：
  Q1  title LIKE '%关键词%'      —— B+树救不了前置通配（结论节的素材）
  Q2  ORDER BY created_at LIMIT 10 —— 排序无索引 = filesort
  Q3  按客户+月份聚合             —— GROUP BY + JOIN，联合索引的主场

今日必答的落点在 Q1：LIKE '%x%' 用不上 B+树，是因为 B+树按**前缀有序**组织
——'%x%' 的起点在字典序上无处定位，只能全扫。"有序组织"这四个字是答案的核心。

注意：SQL 里的 DATE_FORMAT('%Y-%m') 必须参数化传格式串——pymysql 把裸 %s
之外的字面 % 当格式符，"not enough arguments for format string"（实测踩过）。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.biz.db import load_biz_env  # noqa: E402

load_biz_env()

# B2 收官日建的（周六双实例镜像 v2.2 里已含）；B1 时代只有前四个。
NEW_INDEXES: list[tuple[str, str]] = [
    (
        "idx_contracts_title_prefix",
        "CREATE INDEX idx_contracts_title_prefix ON contracts (title(20))",
    ),
    ("idx_contracts_created_at", "CREATE INDEX idx_contracts_created_at ON contracts (created_at)"),
    (
        "idx_contracts_customer_created",
        "CREATE INDEX idx_contracts_customer_created ON contracts (customer_id, created_at)",
    ),
]

QUERIES: dict[str, tuple[str, tuple]] = {
    "Q1 title LIKE '%合同%'": (
        "SELECT id, title FROM contracts WHERE title LIKE %s LIMIT 100",
        ("%合同%",),
    ),
    "Q2 ORDER BY created_at LIMIT 10": (
        "SELECT id, contract_no, created_at FROM contracts ORDER BY created_at DESC LIMIT 10",
        (),
    ),
    "Q3 客户+月份聚合": (
        "SELECT c.customer_id, cu.name, DATE_FORMAT(c.created_at, %s) AS month, "
        "COUNT(*) AS cnt, SUM(c.amount_cents)/100 AS amount_yuan "
        "FROM contracts c JOIN customers cu ON cu.id = c.customer_id "
        "WHERE c.created_at >= %s GROUP BY c.customer_id, cu.name, month LIMIT 50",
        ("%Y-%m", "2025-01-01"),
    ),
}


def _connect():
    from urllib.parse import unquote, urlparse

    import pymysql

    from app.biz.db import DB_URL_ENV

    parsed = urlparse(os.environ.get(DB_URL_ENV, "").replace("+aiomysql", "+pymysql"))
    return pymysql.connect(
        host=parsed.hostname or "127.0.0.1",
        port=parsed.port or 3306,
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        database=parsed.path.lstrip("/"),
        charset="utf8mb4",
    )


def run_one(conn, label: str, sql: str, params: tuple = ()) -> None:
    """跑一条查询：EXPLAIN 解读 + 真实耗时（重复 3 次取最好）。"""
    cur = conn.cursor()
    cur.execute(f"EXPLAIN {sql}", params)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    print(f"\n--- {label} ---")
    for row in rows:
        info = dict(zip(cols, row, strict=False))
        key_fields = ["select_type", "table", "type", "possible_keys", "key", "rows", "Extra"]
        parts = [f"{k}={info.get(k)}" for k in key_fields if info.get(k) is not None]
        print(f"    {' | '.join(str(p) for p in parts)}")

    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        cur.execute(sql, params)
        cur.fetchall()
        dt = (time.perf_counter() - t0) * 1000
        best = dt if best is None else min(best, dt)
    print(f"    耗时: {best:.1f} ms（3 次取最好）")


def show_indexes(conn) -> None:
    cur = conn.cursor()
    cur.execute("SHOW INDEX FROM contracts")
    seen: dict[str, list[str]] = {}
    for row in cur.fetchall():
        # SHOW INDEX 列序: Table, Non_unique, Key_name, Seq_in_index, Column_name...
        seen.setdefault(row[2], []).append(row[4])
    print("当前索引:")
    for name, cols in sorted(seen.items()):
        print(f"  {name}: ({', '.join(cols)})")


def phase_baseline(conn) -> None:
    print("=" * 70)
    print("阶段 1：基线（无新索引）")
    print("=" * 70)
    show_indexes(conn)
    for label, (sql, params) in QUERIES.items():
        run_one(conn, label, sql, params)


def phase_after(conn) -> None:
    print("=" * 70)
    print("阶段 2：加索引后")
    print("=" * 70)
    cur = conn.cursor()
    for name, ddl in NEW_INDEXES:
        try:
            cur.execute(ddl)
            conn.commit()
            print(f"  [OK] {name}")
        except Exception as exc:
            conn.rollback()
            print(f"  [skip] {name}: {str(exc)[:80]}（可能已存在）")
    show_indexes(conn)
    for label, (sql, params) in QUERIES.items():
        run_one(conn, label, sql, params)

    # Q3 变体：单客户时间线（联合索引 idx_contracts_customer_created 的主场）。
    # 全聚合（Q3 原形）要扫大范围行数，优化器判定全扫便宜——「索引没用上」
    # 不是索引错了，是查询形态和索引不匹配；收窄到单客户才见真章。
    run_one(
        conn,
        "Q3b 单客户时间线（联合索引主场）",
        "SELECT DATE_FORMAT(created_at, %s) AS month, COUNT(*) AS cnt "
        "FROM contracts WHERE customer_id = %s GROUP BY month ORDER BY month",
        ("%Y-%m", 42),
    )

    print("\n—— Q1 结论节 ——")
    print("LIKE '%合同%' 用不上任何 B+树索引（即使建了 title 前缀索引）：")
    print("B+树按前缀有序组织，'%合同%' 的起点在字典序上无处定位，只能全扫。")
    print("前缀索引只救 '合同%'（右无通配）形态。10 万行全扫 ~50ms 可接受；")
    print("FULLTEXT ngram 或搜索引擎（ES）是百万行/复杂检索才值得的运维增量")
    print("——只写不实现（规模不到）。")


def phase_leftmost(conn) -> None:
    """最左前缀三条实证（idx_contracts_status_created 已存在于 B1）。"""
    print("=" * 70)
    print("阶段 3：最左前缀实证（idx_contracts_status_created = (status, created_at)）")
    print("=" * 70)
    show_indexes(conn)
    run_one(
        conn,
        "L1 status 单独（最左列）→ 应走索引 ref/range",
        "SELECT COUNT(*) FROM contracts WHERE status = %s",
        ("cancelled",),
    )
    run_one(
        conn,
        "L2 created_at 单独（第二列，跳过最左）→ type=ALL 全扫",
        "SELECT COUNT(*) FROM contracts WHERE created_at >= %s",
        ("2025-06-01",),
    )
    run_one(
        conn,
        "L3 status + created_at 组合 → 索引全覆盖（ref + 范围）",
        "SELECT COUNT(*) FROM contracts WHERE status = %s AND created_at >= %s",
        ("pending", "2025-06-01"),
    )
    print("\n—— 结论 ——")
    print("联合索引 (a, b)：a 单独走、a+b 走、b 单独不走。B+树按 a 有序，")
    print("b 的有序性只在 a 相同的段内成立——跳过 a 就无法定位。")
    print("「最左前缀」不是规则，是数据结构的必然。")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["baseline", "after", "leftmost", "all"], default="all")
    args = parser.parse_args()
    conn = _connect()
    try:
        if args.phase in ("baseline", "all"):
            phase_baseline(conn)
        if args.phase in ("after", "all"):
            phase_after(conn)
        if args.phase in ("leftmost", "all"):
            phase_leftmost(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
