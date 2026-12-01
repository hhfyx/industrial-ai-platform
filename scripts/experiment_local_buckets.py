"""Day-3 失败实验：单机内存桶在多实例下失效（docs/backend-month.md §5.3）。

两个独立 python 进程各起一个 RateLimiter（内存桶），各自打 N 发同指纹请求。
配额 30（桶容量），预期"放行 30 拒 30"；实测两进程各放 30 → 总放行 60。
亲眼看到：内存桶是**每进程一份的**，配额变成了"每实例配额"。

用法：
    python scripts/experiment_local_buckets.py 30 20   # 配额30、每进程打20发
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CHILD = r"""
import sys, json
sys.path.insert(0, r"{root}")
from app.core.security import RateLimiter, DEFAULT_KEY_QPS, BURST_SECONDS

quota = int(sys.argv[1])
shots = int(sys.argv[2])
limiter = RateLimiter()
# 桶容量由 rate x BURST_SECONDS 决定；为让"配额=quota"可控，直接构造桶
from app.core.security import TokenBucket
limiter.key_rate = quota / BURST_SECONDS
limiter.key_buckets["fp-fixed"] = TokenBucket(rate=limiter.key_rate, capacity=quota)
ok = 0
for i in range(shots):
    allowed, _, _ = limiter.check("fp-fixed")
    ok += allowed
print(json.dumps({{"ok": ok, "shots": shots}}))
"""


def main() -> None:
    quota = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    shots = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    root = str(Path(__file__).resolve().parents[1])

    # 每进程打 shots 发；2 进程；配额 = quota（每桶）
    child_code = CHILD.format(root=root)
    results = []
    for _i in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", child_code, str(quota), str(shots)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        results.append(proc.stdout.strip())

    print(f"配额（每桶容量）: {quota}, 每进程打: {shots} 发, 进程数: 2")
    print(f"各进程放行: {results}")
    total_ok = sum(int(r.split('"ok": ')[1].split(",")[0]) for r in results if r)
    print(f"总放行: {total_ok} / {shots * 2} 发")
    print(f"全局配额视角: 预期 {quota}，实际 {total_ok} —— 超发 {total_ok - quota} 发")


if __name__ == "__main__":
    main()
