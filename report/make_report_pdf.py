"""
Render report.md to report.pdf with reportlab. Handles only what the report
uses: headings, paragraphs, bullets, pipe tables, indented formulas and images.

Run:  python report/make_report_pdf.py
"""

import os
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

WIDTH = A4[0] - 4 * cm


def inline(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)


def table(lines, style):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    rows = [rows[0]] + rows[2:]                      # drop the |---| line
    first = 0.34 * WIDTH
    widths = [first] + [(WIDTH - first) / (len(rows[0]) - 1)] * (len(rows[0]) - 1)
    t = Table([[Paragraph(inline(c), style) for c in r] for r in rows],
              colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def main():
    s = getSampleStyleSheet()
    body = s["BodyText"]
    body.fontSize, body.leading, body.spaceAfter = 9.5, 12.2, 4
    cell = body.clone("cell", fontSize=8.5, leading=11, spaceAfter=0)
    code = s["Code"].clone("formula", fontSize=8.5, leftIndent=12, spaceAfter=8)
    heads = {"# ": s["Title"], "## ": s["Heading2"]}

    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    lines = open("report.md", encoding="utf-8").read().split("\n")
    story, i = [], 0
    while i < len(lines):
        line = lines[i]
        image = re.match(r"!\[(.*)\]\((.+)\)", line)
        if not line.strip():
            i += 1
            continue
        if line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            story += [table(lines[i:j], cell), Spacer(1, 8)]
            i = j
            continue
        if image:
            w, h = ImageReader(image[2]).getSize()
            story += [Image(image[2], width=WIDTH, height=WIDTH * h / w),
                      Paragraph("<i>" + inline(image[1]) + "</i>", cell), Spacer(1, 8)]
        elif line.startswith("    "):
            story.append(Preformatted(line.strip(), code))
        elif line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), body, bulletText="-"))
        elif any(line.startswith(k) for k in heads):
            mark = next(k for k in heads if line.startswith(k))
            story.append(Paragraph(inline(line[len(mark):]), heads[mark]))
        else:
            story.append(Paragraph(inline(line), body))
        i += 1

    def number(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))

    SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                      title="Weighted conformal prediction: when it works and what it costs",
                      author="Akrem Zarrouk").build(story, onFirstPage=number, onLaterPages=number)


if __name__ == "__main__":
    main()
