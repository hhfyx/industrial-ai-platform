"""生成 README 的合同审批演示 GIF：从 Gate 实录轨迹逐帧重演（不录屏）。

沿用 make_agent_gif.py 的「轨迹渲染帧」模式：每帧是终端画面式的文字快照
（PIL 画），按步骤推进。帧数据来自 2026-11-30 Gate 验收的真实时序
（docs/backend-month.md §二 #3/#4），不是编造的演示数据。

帧脚本（30 秒，每帧 ~3.3s，共 9 帧）：
  建客户 201 → 建合同 201(两级节点) → submit(pending,v1)
  → manager approve(仍 pending,v2) → director approve(approved,v3)
  → 20 并发 approve 瞬间(409 冲突雨) → 冲突分布(200x1/409x19)
  → 审计日志表 → 版本冲突 message 特写

依赖：Pillow（项目 venv 已有）。输出 docs/contract-approval-demo.gif（<3MB）。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

W, H = 960, 540
BG = (24, 26, 32)
FG = (220, 223, 230)
ACCENT = (102, 170, 255)
GREEN = (108, 200, 130)
RED = (235, 110, 110)
YELLOW = (230, 200, 110)
DIM = (120, 126, 138)

FONT_PATH = "C:/Windows/Fonts/consola.ttf"
CJK_FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def _font(size: int, cjk: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(CJK_FONT_PATH if cjk else FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def frame(title: str, lines: list[tuple[str, str, int]], step: str) -> Image.Image:
    """lines: [(text, color, size)] —— 逐行渲染一个 960x540 帧。"""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 36], fill=(38, 41, 50))
    d.text(
        (16, 8),
        "industrial-ai-platform — 合同审批模块（MySQL 8 / 乐观锁 / 20 并发）",
        font=_font(15),
        fill=FG,
    )
    d.text((W - 150, 8), step, font=_font(14, cjk=True), fill=DIM)
    y = 58
    d.text((16, y), f"$ {title}", font=_font(15), fill=ACCENT)
    y += 34
    for text, color, size in lines:
        d.text(
            (24, y),
            text,
            font=_font(size, cjk=any(0x4E00 <= ord(c) <= 0x9FFF for c in text)),
            fill=color,
        )
        y += size + 10
    return img


def main() -> None:
    frames: list[Image.Image] = []

    frames.append(
        frame(
            'curl -X POST /api/v2/customers  -d \'{"name":"某某建工集团"}\'',
            [
                ("HTTP/1.1 201 Created", GREEN, 16),
                ("{", FG, 15),
                ('  "id": 1, "name": "某某建工集团"', FG, 15),
                ("}", FG, 15),
                ("", DIM, 14),
                ("→ 客户入库（customers.name 唯一约束）", DIM, 14),
            ],
            "1/9 建客户",
        )
    )

    frames.append(
        frame(
            "curl -X POST /api/v2/contracts -d '{...amount_cents:128000000}'",
            [
                ("HTTP/1.1 201 Created", GREEN, 16),
                ('"status": "draft", "version": 0', FG, 15),
                ('"nodes": [ {"seq":1,"role":"manager"},', FG, 15),
                ('           {"seq":2,"role":"director"} ]', FG, 15),
                ("", DIM, 14),
                ("→ ≥10 万（10_000_000 分）路由出两级审批链", DIM, 14),
                ("  阈值规则在建单时生效（plan_nodes 纯函数）", DIM, 14),
            ],
            "2/9 建合同",
        )
    )

    frames.append(
        frame(
            "curl -X POST /api/v2/contracts/1/submit",
            [
                ("HTTP/1.1 200 OK", GREEN, 16),
                ('"status": "pending", "version": 1', FG, 15),
                ("", DIM, 14),
                ("→ 状态机迁移 draft→pending（合法迁移 #1）", DIM, 14),
                ("  approval_logs 追加：submit / system / draft→pending", DIM, 14),
            ],
            "3/9 提交",
        )
    )

    frames.append(
        frame(
            "curl -X POST /api/v2/contracts/1/approve -d '{expected_version:1,...}'",
            [
                ("HTTP/1.1 200 OK", GREEN, 16),
                ('"status": "pending", "version": 2', FG, 15),
                ('"nodes": [ manager=approved, director=waiting ]', FG, 15),
                ("", DIM, 14),
                ("→ 一级通过但合同仍 pending（非末节点，迁移 #2）", DIM, 14),
                ("  单事务三表：node + contract(version+1) + log", DIM, 14),
            ],
            "4/9 一级审批",
        )
    )

    frames.append(
        frame(
            "curl -X POST /api/v2/contracts/1/approve -d '{expected_version:2,...}'",
            [
                ("HTTP/1.1 200 OK", GREEN, 16),
                ('"status": "approved", "version": 3', GREEN, 15),
                ("", DIM, 14),
                ("→ 末节点通过 → approved（迁移 #3）", DIM, 14),
                ("  审计轨迹完整：submit → approve → approve", DIM, 14),
            ],
            "5/9 二级审批",
        )
    )

    frames.append(
        frame(
            "20 个 approve 同时打进来（asyncio.gather / 20 条 HTTP）",
            [
                ("t0  req-01 read version=1 ─┐", FG, 15),
                ("t0  req-02 read version=1 ─┤ 20 个事务重叠在同一瞬间", YELLOW, 14),
                ("t0  ...     read version=1 ─┤（pool_size=25，连接不排队）", DIM, 14),
                ("t0  req-20 read version=1 ─┘", FG, 15),
                ("", DIM, 14),
                ("→ 先到行锁的事务先写，其余等待", DIM, 14),
            ],
            "6/9 20 并发瞬间",
        )
    )

    frames.append(
        frame(
            "并发结果分布（真实 HTTP 实测，2026-11-30 Gate）",
            [
                ("200 OK      × 1   ← 恰好一个赢家", GREEN, 17),
                ("409 Conflict × 19  ← 全部 VERSION_CONFLICT", RED, 17),
                ("500         × 0   ← 无半提交、无脏数据", GREEN, 15),
                ("", DIM, 14),
                ('"该合同已被他人处理（当前 version=2，你提交的是 1）"', DIM, 14),
                ("  approval_logs 只多 1 条 —— 19 个失败事务全部回滚", DIM, 14),
            ],
            "7/9 冲突分布",
        )
    )

    frames.append(
        frame(
            "SELECT action, actor, from_status, to_status FROM approval_logs",
            [
                ("submit   system     draft   → pending", FG, 15),
                ("approve  manager-1  pending → pending", FG, 15),
                ("approve  director-1 pending → approved", GREEN, 15),
                ("approve  a-1        pending → approved", GREEN, 15),
                ("", DIM, 14),
                ("→ 只 INSERT 不 UPDATE/DELETE；谁、何时、从什么态到什么态", DIM, 14),
                ("  （塞主表 JSON = 改合同等于改历史，审计不可信）", DIM, 14),
            ],
            "8/9 审计日志",
        )
    )

    frames.append(
        frame(
            "乐观锁：读 version → 校验 → 写 version（同一把行锁内）",
            [
                ("expected_version != 表里 version → 409", YELLOW, 16),
                ("", DIM, 14),
                ("为什么不用悲观锁：审批低频，不想让事务持行锁", DIM, 14),
                ("等用户思考；冲突时 409 让用户刷新重试即可", DIM, 14),
                ("", DIM, 14),
                ("README / 简历数字来源：docs/backend-month.md 台账", DIM, 14),
            ],
            "9/9 收束",
        )
    )

    out = PROJECT_ROOT / "docs" / "contract-approval-demo.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=3300,
        loop=0,
        optimize=True,
    )
    size_kb = out.stat().st_size / 1024
    print(f"OK {out} ({size_kb:.0f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
