"""Downloadable PDF report: Matplotlib charts laid out with ReportLab."""
import io
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

POS, NEU, NEG, INK = "#0F8B6D", "#A9B4C2", "#C8412F", "#14213D"


def _png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    buffer.seek(0)
    return buffer


def _image(buffer, width):
    img = Image(buffer)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width, width * ratio
    return img


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def mix_chart(counts):
    fig = Figure(figsize=(7, 1.5))
    ax = fig.subplots()
    total, left = max(sum(counts.values()), 1), 0
    for label, color in (("positive", POS), ("neutral", NEU), ("negative", NEG)):
        share = counts[label] / total
        ax.barh(0, share, left=left, color=color, label="%s %d (%.0f%%)" % (label.title(), counts[label], 100 * share))
        left += share
    ax.set_xlim(0, 1)
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    return _png(fig)


def aspect_chart(rows):
    fig = Figure(figsize=(7, 3))
    ax = fig.subplots()
    y = np.arange(len(rows))
    values = [r["score"] for r in rows]
    ax.barh(y, values, color=[POS if v >= 0 else NEG for v in values])
    ax.set_yticks(y, ["%s (%d)" % (r["aspect"], r["mentions"]) for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Average tone (-1 negative, +1 positive)")
    _clean(ax)
    return _png(fig)


def timeline_chart(sentences):
    values = np.array([s["polarity"] for s in sentences])
    window = max(3, len(values) // 20)
    smooth = np.convolve(values, np.ones(window) / window, mode="same")
    x = np.arange(1, len(values) + 1)
    fig = Figure(figsize=(7, 2.4))
    ax = fig.subplots()
    ax.fill_between(x, smooth, 0, where=smooth >= 0, color=POS, alpha=0.35, interpolate=True)
    ax.fill_between(x, smooth, 0, where=smooth < 0, color=NEG, alpha=0.35, interpolate=True)
    ax.plot(x, smooth, color=INK, lw=1.1)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("Sentence number (rolling average of %d)" % window)
    ax.set_ylabel("Tone")
    _clean(ax)
    return _png(fig)


def build(analysis):
    styles = getSampleStyleSheet()
    body, h1, h2 = styles["BodyText"], styles["Title"], styles["Heading2"]
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            title="FinDocAI report")
    width = doc.width

    def p(text, style=body):
        return Paragraph(escape(text), style)

    s = analysis["stats"]
    story = [p("FinDocAI analysis report", h1), p(analysis["name"], h2),
             p("Engine: %s. %d pages, %d sentences. Net tone %+d on a scale of -100 to +100. %d risk-language flags."
               % (analysis["engine"], s["pages"], s["sentences"], s["net_tone"], s["flags"])),
             p("Research prototype. Not investment advice. Flags are prompts for human review, not risk ratings."),
             p("Key sentences", h2)]
    story += [p("• %s (p. %d)" % (x["text"], x["page"])) for x in analysis["summary"]]
    story += [p("Sentiment mix", h2), _image(mix_chart(s["counts"]), width),
              p("Tone across the document", h2), _image(timeline_chart(analysis["sentences"]), width),
              p("Aspects", h2), _image(aspect_chart(analysis["aspects"]), width), p("Risk-related language", h2)]
    if analysis["risks"]:
        rows = [["Level", "Category", "Source passage"]]
        for f in analysis["risks"][:40]:
            rows.append([f["level"].title(), p(f["category"]), p("%s (p. %d)" % (f["text"], f["page"]))])
        table = Table(rows, colWidths=[18 * mm, 36 * mm, width - 54 * mm], repeatRows=1)
        table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
                                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                   ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5DBE5"))]))
        story.append(table)
        if len(analysis["risks"]) > 40:
            story += [Spacer(1, 6), p("%d further flags are available in the app." % (len(analysis["risks"]) - 40))]
    else:
        story.append(p("No risk-related language was matched."))
    doc.build(story)
    buffer.seek(0)
    return buffer
