"""Create report/reference.docx: the Word style template pandoc uses for report.docx.

Style modelled on the course's example report: Arial 12 pt, double spacing,
first-line indented paragraphs, bold headings, bordered tables, footnotes.
    python report/make_reference_docx.py      (needs pandoc and python-docx)
"""
import os
import subprocess
import tempfile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reference.docx")

with tempfile.TemporaryDirectory() as tmp:
    base = os.path.join(tmp, "base.docx")
    subprocess.run(["pandoc", "-o", base, "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(base)

BLACK = RGBColor(0, 0, 0)


def font(style, size, bold=None, italic=None):
    style.font.name = "Arial"
    style.font.size = Pt(size)
    style.font.color.rgb = BLACK
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    for k in ["w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"]:
        rfonts.set(qn(k), "Arial")
    for k in ["w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"]:
        if rfonts.get(qn(k)) is not None:
            del rfonts.attrib[qn(k)]


_ALL = {st.name: st for st in doc.styles}
S = _ALL  # look up by UI name (python-docx maps "Heading 1" oddly)
for name in ["Normal", "Body Text", "First Paragraph", "Compact"]:
    st = S[name]
    font(st, 12)
    pf = st.paragraph_format
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
for name in ["Body Text", "First Paragraph"]:
    S[name].paragraph_format.first_line_indent = Inches(0.5)
S["Compact"].paragraph_format.line_spacing = 1.15   # tight lists and table cells
S["Compact"].paragraph_format.first_line_indent = Inches(0)
S["Compact"].paragraph_format.space_after = Pt(2)

# "Caption" (bold "Figure N." / "Table N." line above a figure/table) and "Figure" (centred image)
for name, align in [("Caption", WD_ALIGN_PARAGRAPH.LEFT), ("Figure", WD_ALIGN_PARAGRAPH.CENTER)]:
    st = S[name]
    font(st, 11, italic=False)
    pf = st.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Inches(0)
    pf.line_spacing = 1.15
    pf.space_before = Pt(6) if name == "Caption" else Pt(0)
    pf.space_after = Pt(4) if name == "Caption" else Pt(10)
    pf.keep_with_next = name == "Caption"

font(S["Title"], 14, bold=True)
S["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
S["Title"].paragraph_format.space_after = Pt(18)
for name, size, before in [("Heading 1", 14, 18), ("Heading 2", 12, 12), ("Heading 3", 12, 6)]:
    st = S[name]
    font(st, size, bold=True, italic=False)
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
for name in ["Image Caption", "Table Caption"]:
    if name in S:
        font(S[name], 11, italic=False)
        S[name].paragraph_format.line_spacing = 1.15
        S[name].paragraph_format.space_after = Pt(6)
for name in ["Footnote Text"]:
    font(S[name], 9)
    S[name].paragraph_format.line_spacing = 1.0
if "Source Code" in S:
    S["Source Code"].paragraph_format.line_spacing = 1.0

# bordered "Table" style, single spaced, 11 pt
tbl = S["Table"]
tblpr = tbl.element.find(qn("w:tblPr"))
if tblpr is None:
    tblpr = OxmlElement("w:tblPr"); tbl.element.append(tblpr)
for old in tblpr.findall(qn("w:tblBorders")):
    tblpr.remove(old)
borders = OxmlElement("w:tblBorders")
for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
    b = OxmlElement(f"w:{side}")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), "000000")
    borders.append(b)
tblpr.append(borders)
font(tbl, 11)
tbl.paragraph_format.line_spacing = 1.15
tbl.paragraph_format.first_line_indent = Inches(0)
tbl.paragraph_format.line_spacing = 1.0

# Letter page, 1-inch margins
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ["left_margin", "right_margin", "top_margin", "bottom_margin"]:
    setattr(sec, side, Inches(1))

doc.save(OUT)
print("wrote", OUT)
