"""演示动线排练（周三 12/16）：固定动线走一遍，卡壳点即面试官追问点。

动线（演示剧本）：
  1. 建客户
  2. 建合同（两级，>=10万）
  3. 提交（pending）
  4. 审批（manager approve → 仍 pending）
  5. 双击 409：同 version 再 approve（**演示主角**）
  6. 看审计（GET 详情的 logs）
  7. 导出 CSV（/reports/contracts.csv）

每步打印 PASS/FAIL 与响应摘要；任何一步卡壳 = 追问点记录。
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

API = "http://127.0.0.1:8327"  # 演示专用 uvicorn（8326 是 DSH 网关，端口教训）
KEY = "demo-key-12345678"

STEPS: list[str] = []


def step(name: str, ok: bool, detail: str = "") -> None:
    mark = "✅ PASS" if ok else "❌ FAIL"
    STEPS.append(f"{mark} {name}" + (f" —— {detail}" if detail else ""))
    print(f"{mark} {name}" + (f" —— {detail}" if detail else ""))


def call(method: str, path: str, body: dict | None = None, *, token: str | None = None):
    req = urllib.request.Request(
        f"{API}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"X-API-Key": KEY, "Content-Type": "application/json"}
        | ({"Authorization": f"Bearer {token}"} if token else {}),
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def main() -> None:
    tag = uuid.uuid4().hex[:6]
    print(f"动线排练 tag={tag}\n")

    # 1. 建客户
    s, cust, _ = call("POST", "/api/v2/customers", {"name": f"排练客户-{tag}"})
    step("1 建客户", s == 201, f"id={cust.get('id')}")

    # 2. 建合同（两级）
    s, contract, _ = call(
        "POST",
        "/api/v2/contracts",
        {
            "contract_no": f"HT-REHEARSE-{tag.upper()}",
            "customer_id": cust["id"],
            "title": "排练合同",
            "amount_cents": 128_000_000,
        },
    )
    ok2 = s == 201 and len(contract.get("nodes", [])) == 2
    step(
        "2 建合同（两级节点）",
        ok2,
        f"id={contract.get('id')} nodes={len(contract.get('nodes', []))}",
    )
    cid = contract["id"]

    # 3. 提交
    s, sub, _ = call("POST", f"/api/v2/contracts/{cid}/submit", {})
    step("3 提交 → pending", s == 200 and sub.get("status") == "pending", f"v={sub.get('version')}")

    # 4. 审批（manager）
    s, appr, _ = call(
        "POST",
        f"/api/v2/contracts/{cid}/approve",
        {"expected_version": sub["version"], "actor": "manager-演示"},
    )
    step(
        "4 manager approve（仍 pending=两级）",
        s == 200 and appr.get("status") == "pending",
        f"v={appr.get('version')}",
    )

    # 5. 双击 409（用旧 version 再 approve —— 演示主角）
    s, dup, h = call(
        "POST",
        f"/api/v2/contracts/{cid}/approve",
        {"expected_version": sub["version"], "actor": "manager-重复点击"},
    )
    ok5 = s == 409 and dup.get("code") == "VERSION_CONFLICT"
    step("5 双击 → 409 VERSION_CONFLICT", ok5, f"Retry-After={h.get('Retry-After')}")

    # 6. director 完成审批链（用新 version）+ 看审计
    s, detail, _ = call("GET", f"/api/v2/contracts/{cid}")
    cur_ver = detail.get("version")
    print(f"    [probe] detail version={cur_ver} status={detail.get('status')}")
    s, final, _ = call(
        "POST",
        f"/api/v2/contracts/{cid}/approve",
        {"expected_version": cur_ver, "actor": "director-演示"},
    )
    print(f"    [probe] director approve: {s} {json.dumps(final, ensure_ascii=False)[:150]}")
    s2, detail2, _ = call("GET", f"/api/v2/contracts/{cid}")
    logs = detail2.get("logs", [])
    # 审计语义：submit + manager approve + director approve = 3 条；
    # 409 被拒绝的请求**不留痕**（审计只记发生的迁移，不记被拒的尝试）
    ok6 = final.get("status") == "approved" and len(logs) == 3
    step(
        "6 director approve → approved；审计 3 条（409 不留痕）",
        ok6,
        f"logs={len(logs)}",
    )

    # 7. CSV 导出（文本响应，不走 json）
    req = urllib.request.Request(f"{API}/api/v2/reports/contracts.csv", headers={"X-API-Key": KEY})
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()[:120].decode("utf-8-sig", errors="replace")
        ct = resp.headers.get("Content-Type", "")
    step("7 CSV 导出（UTF-8 BOM）", "text/csv" in ct, f"Content-Type={ct}")

    print("\n" + "=" * 60)
    fails = [s for s in STEPS if s.startswith("❌")]
    if fails:
        print(f"卡壳点（= 面试官可能的追问点）：{len(fails)}")
        for f in fails:
            print(" ", f)
    else:
        print("全动线 7 步 PASS —— 可以录制。")


if __name__ == "__main__":
    main()
