"""Day-3 验收实验：Redis 分布式限流——两进程总放行恰好 = 配额。

与 experiment_local_buckets.py（失败实验）同构：每进程打 shots 发同指纹请求，
但计数在共享 Redis（Lua 原子固定窗口）。验收：总放行 == 配额，不多不少。

用法：
    python scripts/experiment_redis_limiter.py 30 20
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CHILD = r"""
import sys, json
sys.path.insert(0, r"{root}")
from app.biz.redis_client import get_redis_sync
from app.biz.redis_limiter import RedisRateLimiter

quota = int(sys.argv[1])
shots = int(sys.argv[2])
client = get_redis_sync()
client.ping()
fp = "exp-fixed"

limiter = RedisRateLimiter(
    client,
    global_quota=quota * 4,   # 全局放大：本实验只看单 key 配额
    key_quota=quota,
    window_s=60.0,            # 窗口长到实验期间不会重置
    prefix="b2:exp:rl",
)
ok = 0
retry_samples = []
for i in range(shots):
    allowed, remaining, retry = limiter.check(fp)
    ok += allowed
    if not allowed and len(retry_samples) < 1:
        retry_samples.append(round(retry, 1))
print(json.dumps({{"ok": ok, "shots": shots, "first_retry_after": retry_samples}}))
"""


def main() -> None:
    quota = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    shots = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    root = str(Path(__file__).resolve().parents[1])

    # 清键必须在**父进程**做一次：子进程串行启动，若各自清键，
    # 第二个进程会把第一个进程刚写满的计数删掉（实测踩坑：
    # 两进程各放 20 = 计数被第二个进程的 DELETE 重置）。
    setup = (
        f"import sys; sys.path.insert(0, r'{root}')\n"
        "from app.biz.redis_client import get_redis_sync\n"
        "c = get_redis_sync(); c.ping()\n"
        "c.delete('b2:exp:rl:key:exp-fixed')\n"
        "c.delete('b2:exp:rl:global:all')\n"
        "print('cleaned')\n"
    )
    setup_proc = subprocess.run(
        [sys.executable, "-c", setup],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if setup_proc.returncode != 0:
        print(f"清键失败: {setup_proc.stderr[-300:]}")
        sys.exit(1)

    child_code = CHILD.format(root=root)
    results = []
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", child_code, str(quota), str(shots)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(f"子进程失败: {proc.stderr[-300:]}")
            sys.exit(1)
        results.append(proc.stdout.strip())

    print(f"配额（共享）: {quota}, 每进程打: {shots} 发, 进程数: 2, 计数: 共享 Redis")
    print(f"各进程放行: {results}")
    total_ok = sum(int(r.split('"ok": ')[1].split(",")[0]) for r in results if r)
    verdict = "✅ 恰好 = 配额" if total_ok == quota else "❌ 偏离配额"
    print(f"总放行: {total_ok} / {shots * 2} 发 —— {verdict}（对照失败实验：本地桶放 40）")


if __name__ == "__main__":
    main()
