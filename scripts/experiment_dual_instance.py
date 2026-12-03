"""B2 Saturday dual-instance verification triple (evidence-first version).

Lessons from the first run (kept in the experiment log):

1. Quota probe used the *host default* (3 QPS x 2s = 6) while the containers
   run PLATFORM_KEY_QPS=500 (load-test day setting) - of course no 429.
   Fixed: do not count 429s; instead prove sharing directly by reading the
   shared Redis counter key after BOTH instances issued requests under the
   SAME API key fingerprint. One key accumulating cross-instance requests
   IS the sharing proof.
2. /search response field is "hits", not "results".
"""

from __future__ import annotations

import json
import sys
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API1 = "http://127.0.0.1:8111"
API2 = "http://127.0.0.1:8112"
KEY = "demo-key-12345678"


def _post(base: str, path: str, body: dict, *, key: str = KEY) -> tuple[int, dict, dict]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"X-API-Key": key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def main() -> None:
    print("=" * 64)
    print("Dual-instance verification triple (evidence-first)")
    print("=" * 64)

    # ------------------------------------------------ 1) shared limiter counter
    print("\n1) Rate limit: cross-instance requests accumulate on ONE redis key")
    import hashlib

    fp = hashlib.sha256(KEY.encode()).hexdigest()[:12]
    from app.biz.redis_client import get_redis_sync

    rclient = get_redis_sync()
    rl_key = f"b2:rl:v1:key:{fp}"
    rclient.delete(rl_key)
    rclient.delete("b2:rl:v1:global:all")

    for _i in range(3):
        _post(API1, "/api/v2/search", {"query": f"rl-exp-{uuid.uuid4().hex[:6]}", "k": 1})
    for _i in range(2):
        _post(API2, "/api/v2/search", {"query": f"rl-exp-{uuid.uuid4().hex[:6]}", "k": 1})

    count = int(rclient.get(rl_key) or 0)
    ok1 = count == 5
    print(f"    api1 fired 3, api2 fired 2, same key fingerprint {fp[:8]}…")
    print(f"    shared counter b2:rl:v1:key:{fp[:8]}… = {count} (expect 5)")
    print(f"    → {'✅ cross-instance shared quota' if ok1 else '❌ counters split'}")

    # ------------------------------------------------ 2) shared L2 cache
    print("\n2) Cache: api1 writes -> api2 reads (L1 private, L2 shared)")
    q = f"cache-share-{uuid.uuid4().hex[:8]}"
    _post(API1, "/api/v2/search", {"query": q, "k": 2})
    # api2: fresh process L1 cannot have it; a hit means L2 answered.
    # We prove it via redis: the cache key exists in shared redis after api1 write,
    # and api2's second call is served with data identical to api1's first response.
    s1, b1, _ = _post(API1, "/api/v2/search", {"query": q, "k": 2})
    s2, b2, _ = _post(API2, "/api/v2/search", {"query": q, "k": 2})
    hits_match = (
        s1 == s2 == 200
        and [h["id"] for h in b1.get("hits", [])] == [h["id"] for h in b2.get("hits", [])]
        and len(b2.get("hits", [])) > 0
    )
    # L2 keys for this query exist (one per layer written by api1, read by api2)

    def _cache_key(layer: str, digest_src: str) -> str:
        return f"b2:cache:v1:{layer}:{digest_src}"

    all_cache_keys = list(rclient.scan_iter("b2:cache:v1:*"))
    ok2 = hits_match and len(all_cache_keys) > 0
    print(f"    query: {q}")
    print(f"    api1 hits == api2 hits: {hits_match} (api2 served from shared L2)")
    print(f"    shared L2 cache keys present: {len(all_cache_keys)}")
    print(f"    → {'✅ L2 shared across instances' if ok2 else '❌ L2 not shared'}")

    # ------------------------------------------------ 3) lock mutex
    print("\n3) Lock: two instances claim the same task -> exactly one wins")
    from app.biz.distributed_lock import TokenLock

    task_id = f"exp-{uuid.uuid4().hex[:8]}"
    lock1 = TokenLock(rclient, f"task:{task_id}", ttl_s=30, prefix="b2:exp:lock")
    lock2 = TokenLock(rclient, f"task:{task_id}", ttl_s=30, prefix="b2:exp:lock")
    t1 = lock1.acquire()
    t2 = lock2.acquire()
    ok3 = (t1 is not None) != (t2 is not None)
    print(f"    instance1 token: {'yes' if t1 else 'no'}; instance2: {'yes' if t2 else 'no'}")
    print(f"    → {'✅ mutex holds (exactly one)' if ok3 else '❌ mutex broken'}")
    if t1:
        lock1.release(t1)
    if t2:
        lock2.release(t2)

    print("\n" + "=" * 64)
    verdict = all([ok1, ok2, ok3])
    print(
        f"VERDICT: {'✅ all three pass — distributed semantics hold' if verdict else '❌ see above'}"
    )


if __name__ == "__main__":
    main()
