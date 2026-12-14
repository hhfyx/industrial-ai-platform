"""验证 B4 题库 DOCX：结构 + 题数。"""

from docx import Document

doc = Document(r"D:\git\网页\industrial-ai-platform\docs\B4后端综合题库.docx")
h1 = [p.text for p in doc.paragraphs if p.style.name == "Heading 1"]
h2 = [p.text for p in doc.paragraphs if p.style.name == "Heading 2"]
traps = sum(1 for p in doc.paragraphs if "【常见错误】" in p.text)
print("组数:", len(h1))
for t in h1:
    print(" ", t)
print("题数:", len(h2))
print("常见错误标注:", traps)
assert len(h1) == 6 and len(h2) == 45 and traps >= 45, "题库结构不符"
print("结构验证通过：6 组 45 题，每题带常见错误")
