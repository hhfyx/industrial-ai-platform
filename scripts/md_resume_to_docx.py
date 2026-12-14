"""resume-final-w14.md → docx（中转，再转 PDF）。保持简洁单页简历样式。"""

import re
import sys

sys.path.insert(0, ".")

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

MD = r"D:\git\网页\industrial-ai-platform\docs\resume-final-w14.md"
OUT = r"D:\git\网页\industrial-ai-platform\docs\resume-final-w14.docx"

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(10)

# 中文字体需要 eastAsia 设置
from docx.oxml.ns import qn  # noqa: E402 — Normal 样式构造后再设

style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")


def add_runs(par, text: str, base_bold: bool = False) -> None:
    """解析 **bold** 标记生成 runs。"""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        elif part:
            r = par.add_run(part)
            if base_bold:
                r.bold = True


with open(MD, encoding="utf-8") as f:
    lines = f.read().split("\n")

i = 0
# 顶部：姓名（第一行非 # 非 > 非空）
while i < len(lines):
    line = lines[i].strip()
    if line and not line.startswith("#") and not line.startswith(">") and line != "---":
        break
    i += 1

# 姓名居中放大
name = lines[i].strip()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run(name)
r.bold = True
r.font.size = Pt(18)
i += 1

# 联系行
if i < len(lines) and "|" in lines[i]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(lines[i].strip())
    i += 1

for line in lines[i:]:
    s = line.strip()
    if not s or s == "---":
        continue
    if s.startswith("# "):
        continue  # 文档标题跳过（姓名已是标题位）
    if s.startswith("## "):
        h = doc.add_heading(s[3:], level=1)
        for r in h.runs:
            r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
        continue
    if s.startswith("### "):
        h = doc.add_heading(s[4:], level=2)
        for r in h.runs:
            r.font.color.rgb = RGBColor(0x2E, 0x4A, 0x6E)
        continue
    if s.startswith("> "):
        p = doc.add_paragraph()
        r = p.add_run(s[2:])
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        r.italic = True
        continue
    if s.startswith("- "):
        p = doc.add_paragraph(style="List Bullet")
        add_runs(p, s[2:])
        continue
    p = doc.add_paragraph()
    add_runs(p, s)

doc.save(OUT)
print("saved", OUT)
