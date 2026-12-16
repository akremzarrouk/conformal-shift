"""Build a one-page research summary PDF (for referees and applications)."""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors

styles = getSampleStyleSheet()
body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9.5, leading=12.5)
head = ParagraphStyle("h", parent=styles["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=2)
title = ParagraphStyle("t", parent=styles["Title"], fontSize=15, spaceAfter=2)
sub = ParagraphStyle("s", parent=body, textColor=colors.HexColor("#555555"))

doc = SimpleDocTemplate("research_summary.pdf", pagesize=A4,
                        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.4 * cm, bottomMargin=1.4 * cm)
s = []
s.append(Paragraph("When prediction intervals stop telling the truth", title))
s.append(Paragraph("Conformal prediction under covariate shift: an independent research project. "
                   "Akrem Zarrouk, BSc Data Science and Business Analytics, University of London "
                   "(EMFSS programme). December 2026.", sub))

s.append(Paragraph("Question", head))
s.append(Paragraph(
    "Conformal prediction wraps any model in intervals that contain the true value 90% of the "
    "time, if new data look like the data used to calibrate it. What happens when they do not, "
    "and how well does the standard fix (weighting calibration points by an estimated density "
    "ratio, Tibshirani et al. 2019) work in practice?", body))

s.append(Paragraph("Method", head))
s.append(Paragraph(
    "Reproducible Python experiments (scikit-learn, gradient boosted models): controlled "
    "synthetic shifts of increasing strength, a misspecified ratio model, a real dataset "
    "(442 diabetes patients, test set re-weighted towards high BMI), and a sweep of "
    "calibration sizes. Every setting is repeated 20 to 200 times and reported with "
    "standard errors.", body))

s.append(Paragraph("Findings", head))
rows = [["Finding", "Evidence"],
        [Paragraph("Standard intervals quietly fail under shift.", body),
         Paragraph("Coverage falls from 90% to 67% (synthetic) and to 83% (real data).", body)],
        [Paragraph("Weighting restores the guarantee.", body),
         Paragraph("With a suitable ratio model, weighted intervals stay near or above the 90% target (88% to 96%) in every setting tested.", body)],
        [Paragraph("Only if the ratio model is flexible enough.", body),
         Paragraph("A linear ratio model gives no protection when the shift changes the spread; "
                   "a boosted classifier recovers 89 to 92%.", body)],
        [Paragraph("With little data, the guarantee is kept by refusing.", body),
         Paragraph("Up to half of test points get an infinite interval with about 110 "
                   "calibration patients.", body)],
        [Paragraph("A usable rule of thumb.", body),
         Paragraph("Infinite intervals become rare once the effective sample size, "
                   "n x exp(-shift^2), reaches about 75 to 100.", body)]]
t = Table(rows, colWidths=[6.2 * cm, 11.2 * cm])
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f1fb")),
                       ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                       ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                       ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
s.append(t)
s.append(Spacer(1, 6))
s.append(Image("coverage_real.png", width=11.5 * cm, height=11.5 * cm * 630 / 1050))

s.append(Paragraph("Why it matters", head))
s.append(Paragraph(
    "Models are routinely used on data that drift away from their training data: a new clinic, "
    "a new detector run, a new market. An interval that still says 90% when the truth is 67% "
    "is worse than no interval. The practical output of this project is a checklist: test for "
    "shift, weight with a flexible ratio model, and check the effective sample size before "
    "trusting the result.", body))
s.append(Paragraph("Code and full results: README in the project repository.", sub))

doc.build(s)
