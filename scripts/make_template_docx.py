"""模板风格简历 → DOCX（双列时间轴风格简化版）。"""

import re
import sys

sys.path.insert(0, ".")

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

MD = r"D:\git\网页\industrial-ai-platform\docs\resume-template-style.md"
OUT = r"D:\git\网页\industrial-ai-platform\docs\resume-template-style.docx"

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(9.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")


def add_runs(par, text: str, size: float | None = None) -> None:
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        elif part:
            r = par.add_run(part)
        if size and r is not None and par.runs:
            par.runs[-1].font.size = Pt(size)


with open(MD, encoding="utf-8") as f:
    lines = f.read().split("\n")

i = 0
# 姓名
while i < len(lines):
    if lines[i].strip() and not lines[i].startswith("#"):
        break
    i += 1

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run(lines[i].strip())
r.bold = True
r.font.size = Pt(16)
i += 1

while i < len(lines):
    s = lines[i].strip()
    if s.startswith("# "):
        i += 1
        continue
    if s and "|" in s and i <= 5:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(s)
        i += 1
        continue
    break

for line in lines[i:]:
    s = line.strip()
    if not s:
        continue
    if s.startswith("# "):
        continue
    if s.startswith("## "):
        h = doc.add_heading(s[3:], level=1)
        for r in h.runs:
            r.font.size = Pt(13)
            r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
        continue
    if s.startswith("### "):
        # 项目标题行：加粗深蓝
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        add_runs(p, s[4:], size=11)
        for r in p.runs:
            r.bold = True
            r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
        continue
    if s.startswith("• "):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, s[2:], size=9.5)
        continue
    if s.startswith("- "):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, s[2:], size=9.5)
        continue
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    add_runs(p, s, size=9.5)

doc.save(OUT)
print("saved", OUT)
