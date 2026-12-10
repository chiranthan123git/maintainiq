"""Server-side ReportLab PDF report generation from immutable saved prediction snapshots."""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Restrained technical-report palette designed for crisp white-paper readability.
_COLOR_INK = colors.HexColor("#0F172A")
_COLOR_SUBTLE = colors.HexColor("#475569")
_COLOR_BORDER = colors.HexColor("#CBD5E1")
_COLOR_BG_ALT = colors.HexColor("#F8FAFC")
_COLOR_HEADER_BG = colors.HexColor("#E2E8F0")
_COLOR_TEAL = colors.HexColor("#0E7490")
_COLOR_GREEN = colors.HexColor("#047857")
_COLOR_RED = colors.HexColor("#B91C1C")
_COLOR_AMBER = colors.HexColor("#B45309")
_COLOR_BG_WARN = colors.HexColor("#FFFBEB")
_COLOR_BG_NORMAL = colors.HexColor("#ECFDF5")
_COLOR_BG_FAILURE = colors.HexColor("#FEF2F2")

_PAGE_WIDTH, _PAGE_HEIGHT = A4
_MARGIN_H = 16 * mm
_MARGIN_TOP = 21 * mm
_MARGIN_BOTTOM = 18 * mm
_CONTENT_WIDTH = _PAGE_WIDTH - (2 * _MARGIN_H)

_AI4I_CANONICAL_INPUT_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Air temperature [K]", "Air Temperature", "K"),
    ("Process temperature [K]", "Process Temperature", "K"),
    ("Rotational speed [rpm]", "Rotational Speed", "rpm"),
    ("Torque [Nm]", "Torque", "Nm"),
    ("Tool wear [min]", "Tool Wear", "min"),
    ("Type", "Machine Type", "category"),
)

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2014": "-",
    "\u2013": "-",
    "\u2212": "-",
    "\u00b7": "|",
    "\u2248": "~=",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00b5": "u",
    "\u03bc": "u",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
}


def _clean_text(value: Any) -> str:
    """Normalize arbitrary strings cleanly into WinAnsi/Latin-1-safe text."""
    text = str(value if value is not None else "-")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    # Replace remaining non-WinAnsi code points cleanly instead of rendering tofu boxes.
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_para_text(value: Any) -> str:
    """Clean and XML-escape text for safe rendering inside ReportLab Paragraph."""
    return escape(_clean_text(value))


def _format_timestamp_utc(raw_iso: Any) -> str:
    """Format ISO-8601 timestamps consistently in UTC for auditable reports."""
    if not raw_iso:
        return "-"
    text = str(raw_iso).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        return dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return _clean_text(text)


def _format_number(value: Any, decimals: int = 4) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if abs(num - round(num)) < 1e-9:
            return f"{int(round(num)):,}"
        formatted = f"{num:.{decimals}f}".rstrip("0").rstrip(".")
        return formatted
    return _clean_text(value)


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=_COLOR_INK,
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=_COLOR_SUBTLE,
            spaceAfter=8,
        ),
        "section": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=_COLOR_TEAL,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "BodyText",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=_COLOR_INK,
        ),
        "muted": ParagraphStyle(
            "MutedBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=_COLOR_SUBTLE,
        ),
        "cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=_COLOR_INK,
        ),
        "cell_bold": ParagraphStyle(
            "TableCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11.5,
            textColor=_COLOR_INK,
        ),
    }


def _standard_table_style(
    *,
    header_bg: colors.Color = _COLOR_HEADER_BG,
    has_header: bool = True,
) -> TableStyle:
    commands: list[tuple[Any, ...]] = [
        ("BOX", (0, 0), (-1, -1), 0.6, _COLOR_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, _COLOR_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if has_header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _COLOR_BG_ALT]),
            ]
        )
    else:
        commands.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, _COLOR_BG_ALT]))
    return TableStyle(commands)


def _notice_box(
    text: str,
    *,
    styles: dict[str, ParagraphStyle],
    bg_color: colors.Color = _COLOR_BG_ALT,
    accent_color: colors.Color = _COLOR_TEAL,
) -> Table:
    tbl = Table([[Paragraph(_pdf_para_text(text), styles["cell"])]], colWidths=[_CONTENT_WIDTH])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("BOX", (0, 0), (-1, -1), 0.5, _COLOR_BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, accent_color),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return tbl


def _build_probability_bar_drawing(
    *,
    normal_prob_pct: float,
    failure_prob_pct: float,
    threshold: float,
    neg_label: str,
    pos_label: str,
    width: float = _CONTENT_WIDTH,
) -> Drawing:
    """Render a native ReportLab stacked horizontal bar showing class probabilities & threshold."""
    height = 38
    drawing = Drawing(width, height)

    bar_x = 0
    bar_y = 14
    bar_w = width
    bar_h = 12

    norm_ratio = max(0.0, min(1.0, float(normal_prob_pct) / 100.0))
    fail_ratio = max(0.0, min(1.0, float(failure_prob_pct) / 100.0))
    total_ratio = norm_ratio + fail_ratio
    if total_ratio > 0:
        norm_ratio /= total_ratio
        fail_ratio /= total_ratio
    else:
        norm_ratio = 0.5
        fail_ratio = 0.5

    norm_w = bar_w * norm_ratio
    fail_w = bar_w * fail_ratio

    # Background track
    drawing.add(
        Rect(
            bar_x,
            bar_y,
            bar_w,
            bar_h,
            fillColor=_COLOR_BG_ALT,
            strokeColor=_COLOR_BORDER,
            strokeWidth=0.6,
        )
    )
    if norm_w > 0.5:
        drawing.add(
            Rect(
                bar_x,
                bar_y,
                norm_w,
                bar_h,
                fillColor=_COLOR_GREEN,
                strokeColor=None,
                strokeWidth=0,
            )
        )
    if fail_w > 0.5:
        drawing.add(
            Rect(
                bar_x + norm_w,
                bar_y,
                fail_w,
                bar_h,
                fillColor=_COLOR_RED if fail_ratio >= threshold else _COLOR_AMBER,
                strokeColor=None,
                strokeWidth=0,
            )
        )

    # Marker at (1 - threshold) from left indicates failure threshold boundary from right, OR
    # show marker for positive/failure scale cleanly with caption on left/right.
    thresh_ratio = max(0.0, min(1.0, float(threshold)))
    marker_x = bar_x + bar_w * (1.0 - thresh_ratio)
    drawing.add(
        Line(
            marker_x,
            bar_y - 3,
            marker_x,
            bar_y + bar_h + 3,
            strokeColor=_COLOR_INK,
            strokeWidth=1.2,
        )
    )

    # Top labels
    drawing.add(
        String(
            0,
            bar_y + bar_h + 5,
            _clean_text(f"{neg_label}: {normal_prob_pct:.2f}%"),
            fontName="Helvetica-Bold",
            fontSize=8,
            fillColor=_COLOR_GREEN,
        )
    )
    drawing.add(
        String(
            width,
            bar_y + bar_h + 5,
            _clean_text(f"{pos_label}: {failure_prob_pct:.2f}%"),
            fontName="Helvetica-Bold",
            fontSize=8,
            fillColor=_COLOR_RED if fail_ratio >= threshold else _COLOR_AMBER,
            textAnchor="end",
        )
    )
    drawing.add(
        String(
            0,
            2,
            _clean_text(
                f"Decision boundary marker shown at failure threshold {threshold * 100:.1f}% "
                "(right-hand segment represents positive/failure class probability)."
            ),
            fontName="Helvetica",
            fontSize=7.5,
            fillColor=_COLOR_SUBTLE,
        )
    )
    return drawing


def _build_shap_chart_drawing(
    contributions: list[dict[str, Any]],
    *,
    width: float = _CONTENT_WIDTH,
) -> Drawing:
    """Render a native ReportLab horizontal bar chart of signed probability-scale SHAP values."""
    sorted_items = sorted(
        contributions,
        key=lambda c: abs(float(c.get("shap_value") or 0.0)),
        reverse=True,
    )
    # Bound extreme wide feature lists sensibly on chart while keeping all rows in table.
    chart_items = sorted_items[:12]

    row_h = 18
    top_pad = 22
    bottom_pad = 16
    height = top_pad + bottom_pad + max(1, len(chart_items)) * row_h

    label_col_w = 155.0
    value_col_w = 64.0
    plot_x = label_col_w
    plot_w = max(120.0, width - label_col_w - value_col_w - 8.0)
    zero_x = plot_x + (plot_w / 2.0)

    max_abs = max(
        [abs(float(item.get("shap_value") or 0.0)) for item in chart_items] + [1e-6]
    )

    drawing = Drawing(width, height)

    # Plot frame
    drawing.add(
        Rect(
            plot_x,
            bottom_pad,
            plot_w,
            height - top_pad - bottom_pad,
            fillColor=_COLOR_BG_ALT,
            strokeColor=_COLOR_BORDER,
            strokeWidth=0.5,
        )
    )

    # Zero reference axis
    drawing.add(
        Line(
            zero_x,
            bottom_pad - 2,
            zero_x,
            height - top_pad + 4,
            strokeColor=_COLOR_INK,
            strokeWidth=0.9,
        )
    )

    # Chart header guides
    drawing.add(
        String(
            zero_x - 6,
            height - 12,
            "<- Decreases Failure Est.",
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=_COLOR_TEAL,
            textAnchor="end",
        )
    )
    drawing.add(
        String(
            zero_x + 6,
            height - 12,
            "Increases Failure Est. ->",
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=_COLOR_RED,
            textAnchor="start",
        )
    )

    for idx, item in enumerate(chart_items):
        val = float(item.get("shap_value") or 0.0)
        name = _clean_text(item.get("display_name") or item.get("feature") or "Feature")
        if len(name) > 26:
            name = name[:23] + "..."

        row_bottom = height - top_pad - ((idx + 1) * row_h)
        bar_y = row_bottom + 4
        bar_h = row_h - 8

        # Row divider
        if idx > 0:
            drawing.add(
                Line(
                    0,
                    row_bottom + row_h,
                    width,
                    row_bottom + row_h,
                    strokeColor=_COLOR_HEADER_BG,
                    strokeWidth=0.35,
                )
            )

        # Feature name on left
        drawing.add(
            String(
                2,
                bar_y + 2,
                name,
                fontName="Helvetica",
                fontSize=8,
                fillColor=_COLOR_INK,
            )
        )

        # Signed bar
        bar_len = (abs(val) / max_abs) * ((plot_w / 2.0) - 6.0)
        if val > 0 and bar_len > 0.4:
            drawing.add(
                Rect(
                    zero_x,
                    bar_y,
                    bar_len,
                    bar_h,
                    fillColor=_COLOR_RED,
                    strokeColor=None,
                    strokeWidth=0,
                )
            )
        elif val < 0 and bar_len > 0.4:
            drawing.add(
                Rect(
                    zero_x - bar_len,
                    bar_y,
                    bar_len,
                    bar_h,
                    fillColor=_COLOR_TEAL,
                    strokeColor=None,
                    strokeWidth=0,
                )
            )

        # Exact signed SHAP value on right
        signed_str = f"{val:+.4f}" if val != 0 else "0.0000"
        val_color = _COLOR_RED if val > 0 else (_COLOR_TEAL if val < 0 else _COLOR_SUBTLE)
        drawing.add(
            String(
                width - 2,
                bar_y + 2,
                signed_str,
                fontName="Helvetica-Bold",
                fontSize=8,
                fillColor=val_color,
                textAnchor="end",
            )
        )

    drawing.add(
        String(
            zero_x,
            4,
            "0.0000 (Model Base Scale)",
            fontName="Helvetica",
            fontSize=7,
            fillColor=_COLOR_SUBTLE,
            textAnchor="middle",
        )
    )
    return drawing


class _NumberedCanvas(rl_canvas.Canvas):
    """Two-pass canvas adding crisp report header/footer and 'Page X of Y' numbering."""

    def __init__(self, *args: Any, report_id: str, prediction_id: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._report_id = _clean_text(report_id)
        self._prediction_id = _clean_text(prediction_id)

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        self.saveState()

        # Draw compact continuation header cleanly on pages 2+ (Page 1 displays the main title block).
        if page_num > 1:
            header_y = _PAGE_HEIGHT - 13 * mm
            self.setStrokeColor(_COLOR_BORDER)
            self.setLineWidth(0.5)
            self.line(_MARGIN_H, header_y - 3, _PAGE_WIDTH - _MARGIN_H, header_y - 3)
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(_COLOR_TEAL)
            self.drawString(_MARGIN_H, header_y, "PREDICTIVE MAINTENANCE SYSTEM")
            self.setFont("Helvetica", 8)
            self.setFillColor(_COLOR_SUBTLE)
            self.drawRightString(_PAGE_WIDTH - _MARGIN_H, header_y, "Diagnostic Prediction Report")

        # Bottom footer hairline + IDs + Page X of Y
        footer_y = 11 * mm
        self.setStrokeColor(_COLOR_BORDER)
        self.setLineWidth(0.5)
        self.line(_MARGIN_H, footer_y + 8, _PAGE_WIDTH - _MARGIN_H, footer_y + 8)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(_COLOR_SUBTLE)
        self.drawString(
            _MARGIN_H,
            footer_y,
            f"Report ID: {self._report_id}   |   Prediction ID: {self._prediction_id}",
        )
        self.drawRightString(
            _PAGE_WIDTH - _MARGIN_H,
            footer_y,
            f"Page {page_num} of {total_pages}",
        )
        self.restoreState()


def generate_prediction_report_pdf(detail: dict[str, Any]) -> tuple[str, bytes]:
    """Generate a complete PDF diagnostic report from a saved prediction snapshot."""
    report_id = f"rpt_{uuid.uuid4().hex[:12]}"
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    prediction_id = str(detail.get("prediction_id") or "unknown")
    is_baseline = bool(detail.get("is_baseline"))

    styles = _build_styles()
    story: list[Any] = []

    # Title block
    story.append(Paragraph("Predictive Maintenance System", styles["title"]))
    subtitle = (
        "Technical Failure Prediction Report — AI4I 2020 Baseline Pipeline"
        if is_baseline
        else f"Technical Failure Prediction Report — Custom Binary Model ({_clean_text(detail.get('dataset_name'))})"
    )
    story.append(Paragraph(_pdf_para_text(subtitle), styles["subtitle"]))

    # Section A — Report & Model Identity Metadata
    story.append(Paragraph("1. Report &amp; Model Metadata", styles["section"]))
    meta_rows = [
        [
            Paragraph("Report ID", styles["cell_bold"]),
            Paragraph(_pdf_para_text(report_id), styles["cell"]),
            Paragraph("Report Generated", styles["cell_bold"]),
            Paragraph(_pdf_para_text(generated_at), styles["cell"]),
        ],
        [
            Paragraph("Prediction ID", styles["cell_bold"]),
            Paragraph(_pdf_para_text(prediction_id), styles["cell"]),
            Paragraph("Prediction Recorded", styles["cell_bold"]),
            Paragraph(_pdf_para_text(_format_timestamp_utc(detail.get("created_at"))), styles["cell"]),
        ],
        [
            Paragraph("Dataset", styles["cell_bold"]),
            Paragraph(
                _pdf_para_text(
                    f"{detail.get('dataset_name', '-')} (v{detail.get('dataset_version', '-')}) "
                    f"[{detail.get('dataset_id', '-')}]"
                ),
                styles["cell"],
            ),
            Paragraph("Model Version", styles["cell_bold"]),
            Paragraph(
                _pdf_para_text(
                    f"{detail.get('model_name', '-')} ({detail.get('model_version', '-')}) "
                    f"[{detail.get('model_id', '-')}]"
                ),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Target Column", styles["cell_bold"]),
            Paragraph(_pdf_para_text(detail.get("target_column", "-")), styles["cell"]),
            Paragraph("Algorithm", styles["cell_bold"]),
            Paragraph(_pdf_para_text(detail.get("algorithm", "-")), styles["cell"]),
        ],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[_CONTENT_WIDTH * 0.17, _CONTENT_WIDTH * 0.33, _CONTENT_WIDTH * 0.17, _CONTENT_WIDTH * 0.33],
    )
    meta_table.setStyle(_standard_table_style(has_header=False))
    story.append(meta_table)
    story.append(Spacer(1, 6))

    # Section B — Machine / Feature Input Parameters
    story.append(Paragraph("2. Observed Input Parameters", styles["section"]))
    raw_inputs = detail.get("inputs") if isinstance(detail.get("inputs"), dict) else {}
    input_rows: list[list[Any]] = [
        [
            Paragraph("Parameter", styles["cell_bold"]),
            Paragraph("Observed Value", styles["cell_bold"]),
            Paragraph("Unit / Type", styles["cell_bold"]),
        ]
    ]
    if is_baseline:
        seen_keys: set[str] = set()
        for col_key, label, unit in _AI4I_CANONICAL_INPUT_ROWS:
            if col_key in raw_inputs:
                seen_keys.add(col_key)
                input_rows.append(
                    [
                        Paragraph(_pdf_para_text(label), styles["cell"]),
                        Paragraph(_pdf_para_text(_format_number(raw_inputs[col_key])), styles["cell_bold"]),
                        Paragraph(_pdf_para_text(unit), styles["cell"]),
                    ]
                )
        for extra_k in sorted(raw_inputs.keys()):
            if extra_k not in seen_keys:
                input_rows.append(
                    [
                        Paragraph(_pdf_para_text(extra_k), styles["cell"]),
                        Paragraph(_pdf_para_text(_format_number(raw_inputs[extra_k])), styles["cell_bold"]),
                        Paragraph("-", styles["cell"]),
                    ]
                )
    else:
        for feat_name, feat_val in raw_inputs.items():
            is_num = isinstance(feat_val, (int, float)) and not isinstance(feat_val, bool)
            unit_label = "numeric" if is_num else "category / string"
            input_rows.append(
                [
                    Paragraph(_pdf_para_text(feat_name), styles["cell"]),
                    Paragraph(_pdf_para_text(_format_number(feat_val)), styles["cell_bold"]),
                    Paragraph(_pdf_para_text(unit_label), styles["cell"]),
                ]
            )

    if len(input_rows) == 1:
        input_rows.append(
            [
                Paragraph("No recorded input features", styles["muted"]),
                Paragraph("-", styles["cell"]),
                Paragraph("-", styles["cell"]),
            ]
        )

    input_table = Table(
        input_rows,
        colWidths=[_CONTENT_WIDTH * 0.48, _CONTENT_WIDTH * 0.30, _CONTENT_WIDTH * 0.22],
        repeatRows=1,
    )
    input_table.setStyle(_standard_table_style(has_header=True))
    story.append(input_table)
    story.append(Spacer(1, 6))

    # Section C — Prediction Summary & Probability Indicator
    story.append(Paragraph("3. Prediction Results", styles["section"]))
    predicted_class = str(detail.get("predicted_class") or "Normal")
    predicted_label = str(detail.get("predicted_label") or predicted_class)
    neg_label = str(detail.get("negative_label") or "Normal")
    pos_label = str(detail.get("positive_label") or "Failure")
    normal_prob = float(detail.get("normal_probability") or 0.0)
    failure_prob = float(detail.get("failure_probability") or 0.0)
    threshold = float(detail.get("classification_threshold") or 0.5)
    input_status = str(detail.get("input_status") or "nominal")

    if predicted_class == "Failure":
        status_bg = _COLOR_BG_FAILURE
        status_accent = _COLOR_RED
        condition_summary = (
            f"Predicted Condition: {predicted_label} (Positive / Failure Class) — "
            f"Model failure estimate ({failure_prob:.2f}%) meets or exceeds decision threshold ({threshold * 100:.1f}%)."
        )
    elif input_status == "physically_inconsistent":
        status_bg = _COLOR_BG_WARN
        status_accent = _COLOR_AMBER
        condition_summary = (
            f"Predicted Condition: {predicted_label} — Outside expected temperature relationship in dataset; "
            "treat raw estimate with caution."
        )
    else:
        status_bg = _COLOR_BG_NORMAL
        status_accent = _COLOR_GREEN
        condition_summary = (
            f"Predicted Condition: {predicted_label} (Normal / Negative Class) — "
            f"Failure estimate ({failure_prob:.2f}%) is below decision threshold ({threshold * 100:.1f}%)."
        )

    story.append(
        _notice_box(
            condition_summary,
            styles=styles,
            bg_color=status_bg,
            accent_color=status_accent,
        )
    )
    story.append(Spacer(1, 6))

    pred_rows = [
        [
            Paragraph("Metric", styles["cell_bold"]),
            Paragraph("Value", styles["cell_bold"]),
            Paragraph("Metric", styles["cell_bold"]),
            Paragraph("Value", styles["cell_bold"]),
        ],
        [
            Paragraph("Predicted Condition", styles["cell_bold"]),
            Paragraph(_pdf_para_text(predicted_label), styles["cell"]),
            Paragraph("Decision Threshold", styles["cell_bold"]),
            Paragraph(_pdf_para_text(f"{threshold * 100:.1f}% ({threshold:g})"), styles["cell"]),
        ],
        [
            Paragraph(_pdf_para_text(f"{pos_label} Probability"), styles["cell_bold"]),
            Paragraph(_pdf_para_text(f"{failure_prob:.2f}%"), styles["cell"]),
            Paragraph(_pdf_para_text(f"{neg_label} Probability"), styles["cell_bold"]),
            Paragraph(_pdf_para_text(f"{normal_prob:.2f}%"), styles["cell"]),
        ],
        [
            Paragraph("Input Validation Status", styles["cell_bold"]),
            Paragraph(_pdf_para_text(input_status.replace("_", " ")), styles["cell"]),
            Paragraph("Recorded Warnings", styles["cell_bold"]),
            Paragraph(_pdf_para_text(str(len(detail.get("warnings") or []))), styles["cell"]),
        ],
    ]
    pred_table = Table(
        pred_rows,
        colWidths=[_CONTENT_WIDTH * 0.25, _CONTENT_WIDTH * 0.25, _CONTENT_WIDTH * 0.25, _CONTENT_WIDTH * 0.25],
    )
    pred_table.setStyle(_standard_table_style(has_header=True))
    story.append(pred_table)
    story.append(Spacer(1, 6))
    story.append(
        _build_probability_bar_drawing(
            normal_prob_pct=normal_prob,
            failure_prob_pct=failure_prob,
            threshold=threshold,
            neg_label=neg_label,
            pos_label=pos_label,
        )
    )
    story.append(Spacer(1, 6))

    # Section D — Explainable AI (SHAP)
    shap_heading = Paragraph(_pdf_para_text("4. Explainable AI - SHAP Feature Contributions"), styles["section"])
    shap_data = detail.get("shap_explanation")
    shap_supported = bool(detail.get("shap_supported"))
    if isinstance(shap_data, dict) and isinstance(shap_data.get("contributions"), list):
        base_val = float(shap_data.get("base_value") or 0.0)
        raw_prob = float(shap_data.get("predicted_failure_probability_raw") or 0.0)
        reconstructed = float(shap_data.get("reconstructed_probability") or 0.0)
        add_err = float(shap_data.get("additivity_error") or 0.0)
        method = str(shap_data.get("explainer_method") or "TreeExplainer")
        bg_size = int(shap_data.get("background_sample_size") or 0)
        shap_ts = _format_timestamp_utc(detail.get("shap_generated_at"))

        pos_drivers = shap_data.get("top_positive_drivers") or []
        neg_drivers = shap_data.get("top_negative_drivers") or []
        pos_text = ", ".join(str(x) for x in pos_drivers) if pos_drivers else "None"
        neg_text = ", ".join(str(x) for x in neg_drivers) if neg_drivers else "None"

        summary_p = Paragraph(
            _pdf_para_text(
                f"Method: {method} (background n={bg_size}, scale=probability, generated {shap_ts}). "
                f"Base expectation = {base_val:.4f}; model output = {raw_prob:.4f}; "
                f"reconstructed sum = {reconstructed:.4f} (additivity residual {add_err:.2e})."
            ),
            styles["body"],
        )
        drivers_p = Paragraph(
            _pdf_para_text(
                f"Pushing toward positive/failure estimate: {pos_text}.  |  "
                f"Pushing away from failure estimate: {neg_text}."
            ),
            styles["muted"],
        )
        chart = _build_shap_chart_drawing(shap_data["contributions"])

        contrib_rows: list[list[Any]] = [
            [
                Paragraph("Feature", styles["cell_bold"]),
                Paragraph("Input Value", styles["cell_bold"]),
                Paragraph("SHAP Contribution", styles["cell_bold"]),
                Paragraph("Direction", styles["cell_bold"]),
            ]
        ]
        sorted_contribs = sorted(
            shap_data["contributions"],
            key=lambda item: abs(float(item.get("shap_value") or 0.0)),
            reverse=True,
        )
        for item in sorted_contribs:
            sval = float(item.get("shap_value") or 0.0)
            unit = str(item.get("unit") or "")
            raw_iv = _format_number(item.get("input_value"))
            iv_display = f"{raw_iv} {unit}" if unit and unit != "category" else raw_iv
            direction = str(item.get("direction") or "neutral")
            if direction == "increases_failure_risk":
                dir_label = "Increases failure estimate"
            elif direction == "decreases_failure_risk":
                dir_label = "Decreases failure estimate"
            else:
                dir_label = "Neutral (~0)"

            contrib_rows.append(
                [
                    Paragraph(_pdf_para_text(item.get("display_name") or item.get("feature")), styles["cell"]),
                    Paragraph(_pdf_para_text(iv_display), styles["cell"]),
                    Paragraph(_pdf_para_text(f"{sval:+.4f}" if sval != 0 else "0.0000"), styles["cell_bold"]),
                    Paragraph(_pdf_para_text(dir_label), styles["cell"]),
                ]
            )

        contrib_table = Table(
            contrib_rows,
            colWidths=[_CONTENT_WIDTH * 0.34, _CONTENT_WIDTH * 0.22, _CONTENT_WIDTH * 0.18, _CONTENT_WIDTH * 0.26],
            repeatRows=1,
        )
        contrib_table.setStyle(_standard_table_style(has_header=True))

        story.append(KeepTogether([shap_heading, summary_p, Spacer(1, 3), drivers_p, Spacer(1, 6), chart]))
        story.append(Spacer(1, 6))
        story.append(contrib_table)
    elif not shap_supported:
        story.append(
            KeepTogether(
                [
                    shap_heading,
                    _notice_box(
                        "SHAP explanation is unsupported for this model configuration and was not generated.",
                        styles=styles,
                        bg_color=_COLOR_BG_ALT,
                        accent_color=_COLOR_SUBTLE,
                    ),
                ]
            )
        )
    else:
        story.append(
            KeepTogether(
                [
                    shap_heading,
                    _notice_box(
                        "SHAP explanation was not generated for this prediction prior to report export.",
                        styles=styles,
                        bg_color=_COLOR_BG_ALT,
                        accent_color=_COLOR_TEAL,
                    ),
                ]
            )
        )
    story.append(Spacer(1, 6))

    # Section E — Multi-Label Failure-Mode Analysis (AI4I Baseline Only)
    fm_heading = Paragraph("5. Multi-Label Failure-Mode Analysis", styles["section"])
    fm_data = detail.get("failure_modes")
    if not is_baseline:
        story.append(
            KeepTogether(
                [
                    fm_heading,
                    _notice_box(
                        "Not applicable for custom datasets: multi-label failure-mode prediction "
                        "(HDF, PWF, OSF, TWF, RNF) is restricted strictly to the preserved AI4I 2020 "
                        "baseline model and is never inferred or fabricated for custom models.",
                        styles=styles,
                        bg_color=_COLOR_BG_ALT,
                        accent_color=_COLOR_SUBTLE,
                    ),
                ]
            )
        )
    elif isinstance(fm_data, dict) and isinstance(fm_data.get("predictions"), list):
        active_modes = fm_data.get("predicted_modes") or []
        active_summary = ", ".join(str(m) for m in active_modes) if active_modes else "None above threshold"
        fm_ts = _format_timestamp_utc(detail.get("failure_modes_generated_at"))
        fm_intro = Paragraph(
            _pdf_para_text(
                f"Active failure modes above threshold: {active_summary} (generated {fm_ts}). "
                "Each mode is evaluated by an independent binary classifier; probabilities do not sum to 100%."
            ),
            styles["body"],
        )

        fm_rows: list[list[Any]] = [
            [
                Paragraph("Mode", styles["cell_bold"]),
                Paragraph("Probability", styles["cell_bold"]),
                Paragraph("Threshold", styles["cell_bold"]),
                Paragraph("Status", styles["cell_bold"]),
                Paragraph("Reliability &amp; Caveat", styles["cell_bold"]),
            ]
        ]
        for mode in fm_data["predictions"]:
            prob_pct = float(mode.get("probability") or 0.0)
            thresh_pct = float(mode.get("threshold") or 0.5) * 100.0
            is_pred = bool(mode.get("predicted"))
            rel = str(mode.get("reliability") or "unknown").capitalize()
            warning_note = mode.get("warning") or mode.get("evidence_note") or "-"
            fm_rows.append(
                [
                    Paragraph(
                        _pdf_para_text(f"{mode.get('code', '')} - {mode.get('name', '')}"),
                        styles["cell_bold"],
                    ),
                    Paragraph(_pdf_para_text(f"{prob_pct:.2f}%"), styles["cell"]),
                    Paragraph(_pdf_para_text(f"{thresh_pct:.1f}%"), styles["cell"]),
                    Paragraph(
                        _pdf_para_text("Predicted" if is_pred else "Not Predicted"),
                        styles["cell_bold"] if is_pred else styles["cell"],
                    ),
                    Paragraph(_pdf_para_text(f"[{rel}] {warning_note}"), styles["cell"]),
                ]
            )

        fm_table = Table(
            fm_rows,
            colWidths=[
                _CONTENT_WIDTH * 0.22,
                _CONTENT_WIDTH * 0.12,
                _CONTENT_WIDTH * 0.11,
                _CONTENT_WIDTH * 0.14,
                _CONTENT_WIDTH * 0.41,
            ],
            repeatRows=1,
        )
        fm_table.setStyle(_standard_table_style(has_header=True))
        story.append(KeepTogether([fm_heading, fm_intro, Spacer(1, 5), fm_table]))
    else:
        story.append(
            KeepTogether(
                [
                    fm_heading,
                    _notice_box(
                        "Multi-label failure-mode analysis (HDF, PWF, OSF, TWF, RNF) was not generated "
                        "for this AI4I prediction prior to report export.",
                        styles=styles,
                        bg_color=_COLOR_BG_ALT,
                        accent_color=_COLOR_TEAL,
                    ),
                ]
            )
        )
    story.append(Spacer(1, 6))

    # Section F — Input Warnings & Limitations / Disclaimers
    warn_heading = Paragraph("6. Warnings, Dataset Context &amp; Limitations", styles["section"])
    warnings_list = detail.get("warnings") if isinstance(detail.get("warnings"), list) else []
    warn_flowables: list[Any] = [warn_heading]
    if warnings_list:
        for idx_w, warn in enumerate(warnings_list):
            code = warn.get("code", "WARNING") if isinstance(warn, dict) else "WARNING"
            field = warn.get("field", "") if isinstance(warn, dict) else ""
            msg = warn.get("message", "") if isinstance(warn, dict) else str(warn)
            obs_range = warn.get("observed_range") if isinstance(warn, dict) else None
            full_msg = f"[{code}] ({field}) {msg}"
            if obs_range:
                full_msg += f" Observed range: {obs_range}."
            box = _notice_box(
                full_msg,
                styles=styles,
                bg_color=_COLOR_BG_WARN,
                accent_color=_COLOR_AMBER,
            )
            if idx_w == 0:
                warn_flowables.extend([box, Spacer(1, 4)])
                story.append(KeepTogether(warn_flowables))
            else:
                story.append(box)
                story.append(Spacer(1, 4))
    else:
        warn_flowables.extend(
            [
                Paragraph(
                    "No out-of-distribution or unexpected input-relationship warnings were flagged for these observations.",
                    styles["muted"],
                ),
                Spacer(1, 4),
            ]
        )
        story.append(KeepTogether(warn_flowables))

    dataset_origin_notice = (
        "Synthetic Dataset Notice: AI4I 2020 is a synthetic predictive maintenance benchmark dataset "
        "designed to reflect stylized failure mechanisms for algorithm evaluation, not physical sensor telemetry "
        "from an operational factory line."
        if is_baseline
        else (
            f"Custom Dataset Scope: Predictions reflect statistical relationships learned from the uploaded CSV "
            f"'{detail.get('dataset_name', '-')}' (v{detail.get('dataset_version', '-')}). "
            "Model reliability outside the uploaded data distribution is unverified."
        )
    )
    decision_disclaimer = (
        "Decision-Support Limitations: Machine failure predictions, probability estimates, SHAP feature contributions, "
        "and failure-mode outputs describe trained model behavior for decision support only. They do not establish "
        "physical root causes, safety certification, or confirmed mechanical diagnoses."
    )
    story.append(_notice_box(dataset_origin_notice, styles=styles, bg_color=_COLOR_BG_ALT, accent_color=_COLOR_TEAL))
    story.append(Spacer(1, 4))
    story.append(_notice_box(decision_disclaimer, styles=styles, bg_color=_COLOR_BG_ALT, accent_color=_COLOR_SUBTLE))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=_MARGIN_H,
        rightMargin=_MARGIN_H,
        topMargin=_MARGIN_TOP,
        bottomMargin=_MARGIN_BOTTOM,
        title=f"Predictive Maintenance Report - {prediction_id}",
        author="Predictive Maintenance System",
    )
    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
            *args,
            report_id=report_id,
            prediction_id=prediction_id,
            **kwargs,
        ),
    )
    return report_id, buffer.getvalue()
