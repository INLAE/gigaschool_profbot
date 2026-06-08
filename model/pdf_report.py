"""
PDF-отчёт о профориентации — ReportLab + водяной знак GigaSchool.
"""
from __future__ import annotations

from datetime import datetime
from io import BytesIO

from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
)

# ── Шрифты ────────────────────────────────────────────────────────────────────

_FONT_REG  = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def _register_fonts() -> tuple[str, str]:
    """Регистрирует DejaVu (Cyrillic-ready). Fallback → Helvetica."""
    try:
        pdfmetrics.registerFont(TTFont("DejaVu",      _FONT_REG))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", _FONT_BOLD))
        return "DejaVu", "DejaVu-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"

# ── Цвета ─────────────────────────────────────────────────────────────────────

ACCENT     = HexColor("#5B6EF5")
LIGHT_GRAY = HexColor("#CCCCCC")
TEXT_MUTED = HexColor("#888888")
WATERMARK  = Color(0.80, 0.80, 0.80, alpha=0.25)
BRAND      = "GigaSchool"

# ── Canvas с водяным знаком ───────────────────────────────────────────────────

class _WatermarkCanvas(rl_canvas.Canvas):
    """Печатает диагональный водяной знак на каждой странице."""

    def __init__(self, *args, font_reg: str = "Helvetica", **kwargs):
        self._wm_font = font_reg
        super().__init__(*args, **kwargs)

    def showPage(self):
        self._draw_watermark()
        super().showPage()

    def save(self):
        self._draw_watermark()
        super().save()

    def _draw_watermark(self):
        w, h = A4
        self.saveState()
        self.setFont(self._wm_font, 52)
        self.setFillColor(WATERMARK)
        self.translate(w / 2, h / 2)
        self.rotate(40)
        self.drawCentredString(0, 0, BRAND)
        self.restoreState()


# ── Стили ─────────────────────────────────────────────────────────────────────

def _make_styles(reg: str, bold: str) -> dict:
    return {
        "title": ParagraphStyle(
            "title", fontName=bold, fontSize=22,
            textColor=ACCENT, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName=reg, fontSize=10,
            textColor=TEXT_MUTED, spaceAfter=18,
        ),
        "heading": ParagraphStyle(
            "heading", fontName=bold, fontSize=13,
            textColor=ACCENT, spaceBefore=16, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", fontName=reg, fontSize=10,
            leading=16, spaceAfter=8,
        ),
        "prof_name": ParagraphStyle(
            "prof_name", fontName=bold, fontSize=11,
            spaceBefore=12, spaceAfter=3,
        ),
        "footer": ParagraphStyle(
            "footer", fontName=reg, fontSize=8,
            textColor=TEXT_MUTED, spaceBefore=6,
        ),
    }


# ── Публичная функция ─────────────────────────────────────────────────────────

def build_pdf_report(user_metadata: dict, ai_recommendation_json: dict) -> bytes:
    """
    Генерирует PDF-отчёт профориентации.

    Args:
        user_metadata:          словарь с who_user / about_user / test_user
        ai_recommendation_json: {"professions": {name: description, ...}}

    Returns:
        Байты готового PDF.
    """
    reg, bold = _register_fonts()
    s = _make_styles(reg, bold)

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2.2 * cm, rightMargin=2.2 * cm,
        topMargin=2.5 * cm,  bottomMargin=2.0 * cm,
    )

    def canvas_maker(*args, **kwargs):
        return _WatermarkCanvas(*args, font_reg=reg, **kwargs)

    story = []

    # ── Обложка ───────────────────────────────────────────────────────────────
    story.append(Paragraph("Профориентационный отчёт", s["title"]))
    story.append(Paragraph(
        f"Дата: {datetime.now().strftime('%d.%m.%Y')} · {BRAND}",
        s["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=ACCENT, spaceAfter=14))

    # ── Профиль пользователя ──────────────────────────────────────────────────
    who   = user_metadata.get("who_user",   "")
    about = user_metadata.get("about_user", "")
    if who or about:
        story.append(Paragraph("Ваш профиль", s["heading"]))
        if who:
            story.append(Paragraph(who, s["body"]))
        if about:
            story.append(Paragraph(about, s["body"]))

    # ── Результаты диагностики ────────────────────────────────────────────────
    test = user_metadata.get("test_user", "")
    if test:
        story.append(Paragraph("Результаты диагностики", s["heading"]))
        story.append(Paragraph(test[:900], s["body"]))

    story.append(HRFlowable(
        width="100%", thickness=0.5, color=LIGHT_GRAY, spaceAfter=4,
    ))

    # ── Рекомендованные профессии ─────────────────────────────────────────────
    professions: dict = (ai_recommendation_json or {}).get("professions", {})
    if professions:
        story.append(Paragraph("Рекомендованные профессии", s["heading"]))
        for idx, (name, desc) in enumerate(professions.items(), 1):
            story.append(Paragraph(f"{idx}. {name}", s["prof_name"]))
            story.append(Paragraph(str(desc), s["body"]))

    # ── Подвал ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.6 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=LIGHT_GRAY))
    story.append(Paragraph(
        f"Создан с помощью {BRAND} · gigaschool.ru",
        s["footer"],
    ))

    doc.build(story, canvasmaker=canvas_maker)
    return buf.getvalue()
