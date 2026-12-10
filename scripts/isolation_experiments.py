"""隔离级别实验（B3 Day2，招牌二）——双 session 实测，stdout 留档。

四个实验，全部用**两个独立的物理连接**（不是单连接多事务——
单连接上"另一个事务"根本不存在，快照读无从谈起）：

  实验 0  SELECT @@transaction_isolation —— 四级别一句话记录
  实验 1  RR 快照读：A 开事务读 → B 更新提交 → A 再读 = 旧值
  实验 2  当前读：A 用 FOR UPDATE 再读 = 新值（A 看见了 B 的提交）
  实验 3  间隙锁：A 范围锁（FOR UPDATE）→ B 插入该范围被阻塞
          （锁等待超时 1213 / 阻塞 until A commit）

今日必答的落点在实验 1/2 的对照：RR 的"可重复读"只在快照读下成立，
FOR UPDATE 是当前读——同一个事务里两种读看到的可以是不同的世界。
RC vs RR 的取舍没有标准答案，只有场景匹配（见 --phase tradeoff）。

用法：python -X utf8 scripts/isolation_experiments.py
"""

from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.biz.db import load_biz_env  # noqa: E402 — sys.path 先行

load_biz_env()

ISOLATION_NOTES = {
    "READ-UNCOMMITTED": "能读到别人未提交的变更（脏读）——几乎无人用，只在一致性无所谓时",
    "READ-COMMITTED": "只读已提交（每次读都是新快照）——不可重复读，但锁少并发好；Oracle/PG 默认",
    "REPEATABLE-READ": "事务内重复读一致（事务开始时的快照）——MySQL 默认，binlog 语句序安全的历史包袱也是它留存的原因",
    "SERIALIZABLE": "所有读都隐式加锁——最安全最慢，单行强一致场景才值得",
}


def _connect():
    import os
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
        autocommit=False,  # 手动控制事务边界——隔离实验的前提
    )


def _fetch_title(conn, contract_no: str, *, for_update: bool = False) -> str | None:
    cur = conn.cursor()
    sql = "SELECT title FROM contracts WHERE contract_no = %s" + (
        " FOR UPDATE" if for_update else ""
    )
    cur.execute(sql, (contract_no,))
    row = cur.fetchone()
    return row[0] if row else None


def exp0_isolation_level() -> None:
    print("=" * 70)
    print("实验 0：当前隔离级别 + 四级别一句话")
    print("=" * 70)
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT @@transaction_isolation, @@global.transaction_isolation")
    sess, glob = cur.fetchone()
    print(f"  session 级: {sess}   global 级: {glob}")
    for level, note in ISOLATION_NOTES.items():
        marker = " ← 当前" if level == sess else ""
        print(f"  {level:<18} {note}{marker}")
    conn.close()


def exp1_snapshot_read() -> None:
    """RR 快照读：A 读 → B 改提交 → A 再读 = 旧值。"""
    print("\n" + "=" * 70)
    print("实验 1：RR 快照读（可重复读的成立条件 = 普通SELECT是快照读）")
    print("=" * 70)
    a, b = _connect(), _connect()
    contract_no = f"HT-ISO-{uuid.uuid4().hex[:8]}"
    cur_a, cur_b = a.cursor(), b.cursor()

    # 造一条干净的实验行
    cur_a.execute(
        "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, status, version, created_by) "
        "VALUES (%s, (SELECT id FROM customers LIMIT 1), %s, 100, 'draft', 0, 'iso-exp')",
        (contract_no, "标题-v0"),
    )
    a.commit()

    # A 开事务（第一条 SELECT 建立快照）
    cur_a.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
    v1 = _fetch_title(a, contract_no)
    print(f"  A 开事务读: {v1!r}")

    # B 更新并提交
    cur_b.execute("START TRANSACTION")
    cur_b.execute(
        "UPDATE contracts SET title = %s WHERE contract_no = %s",
        ("标题-v1（B 已提交）", contract_no),
    )
    b.commit()
    v_check = _fetch_title(b, contract_no)
    print(f"  B 更新提交后读: {v_check!r}")

    # A 再读（普通 SELECT = 快照读）
    v2 = _fetch_title(a, contract_no)
    print(f"  A 同事务再读: {v2!r}  ← {'✅ 快照读成立（旧值）' if v2 == v1 else '❌ 快照失效'}")
    assert v2 == v1, "RR 下 A 应读到旧值"

    # A commit 后新开事务才看到新值
    a.commit()
    cur_a.execute("START TRANSACTION")
    v3 = _fetch_title(a, contract_no)
    print(f"  A commit 新开事务读: {v3!r}  ← 新事务新快照")

    # 清理
    cur_a.execute("DELETE FROM contracts WHERE contract_no = %s", (contract_no,))
    a.commit()
    a.close()
    b.close()


def exp2_current_read() -> None:
    """当前读：A 用 FOR UPDATE 再读 = 新值。"""
    print("\n" + "=" * 70)
    print("实验 2：当前读（FOR UPDATE 绕过快照，读到最新已提交值）")
    print("=" * 70)
    a, b = _connect(), _connect()
    contract_no = f"HT-ISO-{uuid.uuid4().hex[:8]}"
    cur_a, cur_b = a.cursor(), b.cursor()

    cur_a.execute(
        "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, status, version, created_by) "
        "VALUES (%s, (SELECT id FROM customers LIMIT 1), %s, 100, 'draft', 0, 'iso-exp')",
        (contract_no, "标题-v0"),
    )
    a.commit()

    cur_a.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
    v1 = _fetch_title(a, contract_no)
    print(f"  A 开事务快照读: {v1!r}")

    cur_b.execute(
        "UPDATE contracts SET title = %s WHERE contract_no = %s",
        ("标题-v1（B 已提交）", contract_no),
    )
    b.commit()

    # A 用 FOR UPDATE：当前读，绕过自己的快照
    v2 = _fetch_title(a, contract_no, for_update=True)
    ok2 = v2 is not None and "v1" in v2
    print(f"  A FOR UPDATE 再读: {v2!r}  ← {'✅ 当前读看到新值' if ok2 else '❌ 仍读旧值'}")
    assert ok2, "FOR UPDATE 应读到 B 提交的新值"
    print("  → 同一事务里：普通 SELECT 看旧世界，FOR UPDATE 看新世界。")
    print("    乐观锁的 version 校验必须用当前读（for_update）正是这个原因——")
    print("    拿快照里的旧 version 去比对会漏判别人的提交。")
    a.commit()
    cur_a.execute("DELETE FROM contracts WHERE contract_no = %s", (contract_no,))
    a.commit()
    a.close()
    b.close()


def exp3_gap_lock() -> None:
    """间隙锁：A 范围锁 → B 插入该范围被阻塞（锁等待超时）。"""
    print("\n" + "=" * 70)
    print("实验 3：间隙锁（RR 防幻读的机制——锁住的不只是行，是行之间的'缝'）")
    print("=" * 70)
    a, b = _connect(), _connect()
    tag = uuid.uuid4().hex[:6]
    cur_a, cur_b = a.cursor(), b.cursor()

    # 造锚点行（范围 100~200 分的 draft 合同两条）
    anchor1, anchor2 = f"HT-ISO-GAP-{tag}-A", f"HT-ISO-GAP-{tag}-B"
    for no in (anchor1, anchor2):
        cur_a.execute(
            "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, status, version, created_by) "
            "VALUES (%s, (SELECT id FROM customers LIMIT 1), %s, 150, 'draft', 0, 'iso-exp')",
            (no, "gap-anchor"),
        )
    a.commit()

    # A 范围锁：amount_cents 在 (100, 200) 区间 FOR UPDATE
    cur_a.execute("START TRANSACTION")
    cur_a.execute(
        "SELECT COUNT(*) FROM contracts WHERE amount_cents > 100 AND amount_cents < 200 FOR UPDATE"
    )
    print("  A: SELECT COUNT(*) WHERE amount_cents IN (100,200) FOR UPDATE → 范围锁建立（含间隙）")

    # B 尝试插入该范围内的新行 → 应被间隙锁阻塞
    blocked_result: dict = {}
    t_start = time.monotonic()
    still_blocked_at_check = False

    def _b_insert() -> None:
        cur_b.execute("SET innodb_lock_wait_timeout = 8")  # 8 秒放弃（实验窗口内足够）
        try:
            cur_b.execute(
                "INSERT INTO contracts (contract_no, customer_id, title, amount_cents, status, version, created_by) "
                "VALUES (%s, (SELECT id FROM customers LIMIT 1), %s, 150, 'draft', 0, 'iso-exp')",
                (f"HT-ISO-GAP-{tag}-C", "gap-victim"),
            )
            b.commit()
            blocked_result["outcome"] = "inserted"
        except Exception as exc:
            b.rollback()
            blocked_result["outcome"] = str(exc)[:120]

    t = threading.Thread(target=_b_insert)
    t.start()
    time.sleep(2.0)  # 给 B 时间进入锁等待（A 此刻尚未提交）
    still_blocked_at_check = t.is_alive()
    blocked_at = time.monotonic() - t_start
    # A 提交 → B 放行
    a.commit()
    t.join(timeout=20)
    total = time.monotonic() - t_start
    outcome = blocked_result.get("outcome")
    if still_blocked_at_check:
        print(f"  B 插入该范围: {blocked_at:.1f}s 时仍在阻塞（A 未提交）= True")
        print(f"  A commit 后: B 在 {total:.1f}s 完成 → {outcome}")
        if "Lock wait timeout" in outcome:
            print("  ✅ 间隙锁成立：B 被范围锁挡到超时（防幻读的执行机制）")
        else:
            print("  ✅ 间隙锁成立：B 的插入被挡住直到 A 提交才放行（防幻读的执行机制）")
    else:
        print("  ❌ 未观察到阻塞（检查隔离级别是否 RR——RC 没有间隙锁）")

    # 清理
    cur_a.execute("DELETE FROM contracts WHERE contract_no LIKE %s", (f"HT-ISO-GAP-{tag}-%",))
    a.commit()
    a.close()
    b.close()


def phase_tradeoff() -> None:
    print("=" * 70)
    print("选型复训：审批为什么乐观锁？何时必须悲观锁？")
    print("=" * 70)
    print("""
乐观锁（version 比对，本项目审批的选型）：
  - 前提：冲突率低。审批是低频操作，20 个并发审批只有一个真正冲突。
  - 收益：事务内只持行锁几毫秒（校验+三表写），用户思考时间在事务外——
    不会让 DB 连接池被"等用户点确认"占满。
  - 代价：冲突时 409 + 客户端重试。冲突率 = 重试率的场景会放大这个代价。

悲观锁（FOR UPDATE，何时必须）：
  - 冲突率高：20 个并发 15 个都改同一行时，乐观锁的 409 重试风暴
    比直接排队更糟——重试本身也在烧 CPU/连接。
  - 重试代价 > 等待代价：重试要重算的（比如整个审批链路重新走一遍）
    不如排队等行锁。
  - 必须先占住再操作：库存扣减（超卖不可逆）、票据分配这类
    "检查通过后资源可能已被别人拿走"的场景——间隙锁 + FOR UPDATE
    把"检查与占用"原子化，乐观锁做不到（它的检查是快照读）。

实验 1/2 的对照是选型的物理基础：乐观锁的 version 校验用当前读
（with_for_update），因为快照读里的 version 是事务开始时的旧值，
拿旧值比对别人的提交必漏判——B1 service._locked_contract 的注释
就是这个原理的落点。

RR vs RC（今日必答）：没有标准答案，答取舍——
  - RC：锁更少（没有间隙锁，只有行锁）、并发好；代价是不可重复读、
    语句级 binlog 有不一致风险（历史上 MySQL 默认 RR 的原因之一）。
  - RR：快照稳定（一个事务里报表口径一致）、间隙锁防幻读；
    代价是间隙锁带来死锁面、锁范围更大。
  - 本项目选 RR（默认）：审批事务的"读校验+写"在同一个事务里，
    RR 的快照一致性让校验语义更直白；并发审批频率低，间隙锁代价可控。
  - 面试话术：先问业务冲突率与一致性口径，再给取舍——直接背"MySQL
    默认 RR 所以用 RR"是反面答案。
""")


def main() -> None:
    exp0_isolation_level()
    exp1_snapshot_read()
    exp2_current_read()
    exp3_gap_lock()
    phase_tradeoff()


if __name__ == "__main__":
    main()
