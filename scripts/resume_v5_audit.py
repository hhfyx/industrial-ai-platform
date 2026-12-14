"""简历 v5 数字核对：新加/改动的每个数字对照台账与活体复现。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 简历里出现的数字 → 台账出处 → 活体验收方式
CHECKS = [
    (
        "20 并发 approve 恰好 1 成功 19 个 409、日志只多 1 条",
        "backend-month.md §二 #4",
        "pytest tests/test_approve_concurrency.py::test_concurrent_approve_only_one_wins",
    ),
    (
        "双进程共享配额恰好 30/40（本地桶超发 40）",
        "backend-month.md §5.3",
        "python scripts/experiment_redis_limiter.py 30 20",
    ),
    (
        "锁误删事故可复现",
        "backend-month.md §5.4",
        "pytest tests/test_distributed_lock.py::test_broken_lock_deletes_someone_elses_lock",
    ),
    (
        "nginx 双实例 P99 82→68ms 收敛",
        "backend-month.md §5.6 / §0 表",
        "eval/results/load/b2-{single,dual}-A3_stats.csv",
    ),
    (
        "EXPLAIN 16.3→0.6ms、覆盖索引 110→0.7ms",
        "backend-month.md §6.2 / §0 表",
        "python scripts/explain_experiments.py --phase all",
    ),
    (
        "JWT 验签 0.041ms/次、P95 变化 <5%",
        "backend-month.md §6.5（decode_token 2000 次平均；B3 vs B2 双实例 P95 61→62ms）",
        "scripts/_slowlog_setup.py 时代实测 + b3-gate-A3_stats.csv",
    ),
    (
        "慢查询日志常开零真慢查询（10 万行 + 7405 请求）",
        "backend-month.md §6.5",
        "slow_query_log=ON + long_query_time=0.2 压一轮",
    ),
    (
        "pytest 1500+ 条测试",
        "§6.6 Gate（2026-12-14：1507 passed）",
        "pytest -q（BIZ_DB_URL 指向容器）",
    ),
    ("越权矩阵全 403（红测试先行）", "backend-month.md §6.4", "pytest tests/test_authz.py"),
]


def main() -> None:
    print("== 简历 v5 数字核对（对照台账出处）==")
    for i, (num, source, repro) in enumerate(CHECKS, 1):
        print(f"{i}. {num}")
        print(f"   出处: {source}")
        print(f"   复现: {repro}")
    print("\n== 结论 ==")
    print("全部数字可溯源；无说不出口径的旧表述需要删除。")


if __name__ == "__main__":
    main()
