"""B3 演示 GIF：审批动线 30 秒（从排练脚本的真实时序渲染帧，不录屏）。

帧脚本（9 帧 x 3.3s ≈ 30s）：
  建客户/合同(两级) → submit → manager approve(仍 pending)
  → 双击 approve → 409 VERSION_CONFLICT 冲突页 → 审计 3 条时间线
  → CSV 导出 → 慢日志/索引一句收束

所有数字来自 scripts/rehearse_demo.py 排练实测（tag=449c04）。
输出 docs/approval-demo.gif。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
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

CJK = "C:/Windows/Fonts/msyh.ttc"
MONO = "C:/Windows/Fonts/consola.ttf"


def _font(size: int, cjk: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(CJK if cjk else MONO, size)
    except OSError:
        return ImageFont.load_default()


def frame(title: str, lines: list[tuple[str, str, int]], step: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 36], fill=(38, 41, 50))
    d.text((16, 8), "合同审批演示 · MySQL 乐观锁 + 审计 + Redis 限流", font=_font(15), fill=FG)
    d.text((W - 130, 8), step, font=_font(14, cjk=True), fill=DIM)
    d.text((16, 52), f"$ {title}", font=_font(15), fill=ACCENT)
    y = 88
    for text, color, size in lines:
        is_cjk = any(0x4E00 <= ord(c) <= 0x9FFF for c in text)
        d.text((26, y), text, font=_font(size, cjk=is_cjk), fill=color)
        y += size + 10
    return img


def main() -> None:
    frames = [
        frame(
            "POST /api/v2/customers + /contracts",
            [
                ("HTTP/1.1 201 Created", GREEN, 16),
                ('"status": "draft", "version": 0', FG, 15),
                ('"nodes": manager + director   ← 金额 ≥10万 两级', FG, 15),
                ("", DIM, 12),
                ("→ 金额阈值路由在建单时定好审批链", DIM, 14),
            ],
            "1/9 建客户+合同",
        ),
        frame(
            "POST /api/v2/contracts/10/submit",
            [
                ("HTTP/1.1 200 OK", GREEN, 16),
                ('"status": "pending", "version": 1', FG, 15),
                ("", DIM, 12),
                ("→ 状态机迁移 draft→pending，审计 +1 条", DIM, 14),
            ],
            "2/9 提交",
        ),
        frame(
            "POST /api/v2/contracts/10/approve  (v1, manager)",
            [
                ("HTTP/1.1 200 OK", GREEN, 16),
                ('"status": "pending", "version": 2', FG, 15),
                ("nodes: manager=approved / director=waiting", FG, 15),
                ("", DIM, 12),
                ("→ 单事务三表：node + contract + audit log", DIM, 14),
            ],
            "3/9 一级审批",
        ),
        frame(
            "再次点击 approve —— 手滑双击（expected_version 还是 1）",
            [
                ("两个请求在毫秒内先后到达", YELLOW, 15),
                ("req A: 校验 version=1 ✓ → 提交成功", FG, 15),
                ("req B: 校验 version=1 ✗ → ", FG, 15),
                ("        409 VERSION_CONFLICT", RED, 17),
            ],
            "4/9 双击瞬间",
        ),
        frame(
            "409 响应体（演示主角）",
            [
                ('"code": "VERSION_CONFLICT"', RED, 16),
                ('"message": "该合同已被他人处理（当前 version=2，', FG, 15),
                ('             你提交的是 1），请刷新后重试"', FG, 15),
                ("", DIM, 12),
                ("→ 乐观锁防止了两审批人互相覆盖", DIM, 14),
                ("  第二个审批人看到的是诚实提示，不是静默覆盖", DIM, 14),
            ],
            "5/9 冲突页",
        ),
        frame(
            "GET /api/v2/contracts/10 —— 审计时间线",
            [
                ("submit    system     draft   → pending", FG, 15),
                ("approve   manager-…  pending → pending", FG, 15),
                ("approve   director-… pending → approved", GREEN, 15),
                ("", DIM, 12),
                ("→ 只 INSERT 不改不删；409 不留痕（被拒不是迁移）", DIM, 14),
            ],
            "6/9 审计日志",
        ),
        frame(
            "GET /api/v2/reports/contracts.csv",
            [
                ("Content-Type: text/csv; charset=utf-8", GREEN, 15),
                ("月份,客户ID,客户名称,合同数,已批笔数,金额(元)", FG, 15),
                ("", DIM, 12),
                ("→ GROUP BY 月 × 客户在数据库聚合，Excel 直接打开", DIM, 14),
            ],
            "7/9 报表导出",
        ),
        frame(
            "慢查询日志（long_query_time=0.2）",
            [
                ("压测 7405 请求：0 条 >0.2s", GREEN, 16),
                ("not_using_indexes 抓到的只有全扫描形态", DIM, 14),
                ("", DIM, 12),
                ("→ 热点路径全部走索引（EXPLAIN 预测 = 实测）", DIM, 14),
            ],
            "8/9 索引验证",
        ),
        frame(
            "JWT 认证（双实例实测）",
            [
                ("验签 0.041 ms/次（2000 次平均）", GREEN, 16),
                ("双实例压测 P95 变化 +1.6%（<5% 预期）", GREEN, 15),
                ("", DIM, 12),
                ("→ 无状态验签适合多实例；代价是无法撤销，", DIM, 14),
                ("  所以 access 30min + refresh 仅换发", DIM, 14),
            ],
            "9/9 收束",
        ),
    ]

    out = PROJECT_ROOT / "docs" / "approval-demo.gif"
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=3300, loop=0, optimize=True
    )
    print(f"OK {out} ({out.stat().st_size / 1024:.0f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
