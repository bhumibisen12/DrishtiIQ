"""Deterministic report and dataset exporters (HTML, PDF, Parquet, CSV, JSON, Power BI)."""

from __future__ import annotations

import html
import io
from collections.abc import Sequence
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from drishtiiq.ai.models import KPI, DatasetUnderstanding, SuggestedKPI
from drishtiiq.data.models import DatasetProfile
from drishtiiq.export.powerbi import export_powerbi_package_zip
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import ReportSpec
from drishtiiq.report.renderer import RenderedVisual

logger = get_logger(__name__)


def export_csv(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_parquet(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to Parquet bytes via PyArrow."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow")
    return buf.getvalue()


def export_report_spec_json(spec: ReportSpec) -> bytes:
    """Serialize a validated `ReportSpec` to formatted JSON bytes."""
    return spec.model_dump_json(indent=2).encode("utf-8")


def export_html_report(
    spec: ReportSpec,
    rendered_visuals: Sequence[RenderedVisual],
) -> bytes:
    """Render a self-contained HTML report embedding interactive Plotly figures."""
    title_escaped = html.escape(spec.title)
    summary_escaped = html.escape(spec.summary or "")
    subtitle_escaped = html.escape(spec.subtitle or "")

    chart_blocks: list[str] = []
    for idx, item in enumerate(rendered_visuals):
        include_js: str | bool = "cdn" if idx == 0 else False
        fig_html = item.figure.to_html(full_html=False, include_plotlyjs=include_js)
        chart_blocks.append(
            f'<section class="card"><h3>{html.escape(item.spec.title)}</h3>{fig_html}</section>'
        )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title_escaped}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           background: #F8FAFC; color: #0F172A; margin: 0; padding: 32px; }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    .header {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
               padding: 24px; margin-bottom: 24px; }}
    .header h1 {{ margin: 0 0 8px 0; color: #1E293B; }}
    .subtitle {{ color: #475569; margin: 0 0 8px 0; }}
    .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
             padding: 20px; margin-bottom: 20px; }}
    .card h3 {{ margin-top: 0; color: #1E293B; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>{title_escaped}</h1>
      <p class="subtitle">{subtitle_escaped}</p>
      <p>{summary_escaped}</p>
    </div>
    {"".join(chart_blocks)}
  </div>
</body>
</html>"""
    logger.info(f"Exported HTML report for '{spec.report_id}' ({len(rendered_visuals)} visuals)")
    return document.encode("utf-8")


def export_pdf_report(
    spec: ReportSpec,
    df: pd.DataFrame,
    kpis: Sequence[KPI | SuggestedKPI] | None = None,
) -> bytes:
    """Generate a clean summary PDF report using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=spec.title)
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph(html.escape(spec.title), styles["Title"]),
        Spacer(1, 8),
    ]

    if spec.subtitle:
        story.append(Paragraph(html.escape(spec.subtitle), styles["Heading3"]))
    if spec.summary:
        story.append(Paragraph(html.escape(spec.summary), styles["BodyText"]))
        story.append(Spacer(1, 12))

    if kpis:
        story.append(Paragraph("Approved KPIs", styles["Heading2"]))
        kpi_rows = [["KPI", "Formula", "Grain"]]
        for kpi in kpis:
            kpi_rows.append([kpi.name, kpi.formula, getattr(kpi, "grain", "overall")])
        kpi_table = Table(kpi_rows, repeatRows=1)
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.extend([kpi_table, Spacer(1, 14)])

    story.append(Paragraph("Dataset Preview (Top 15 Rows)", styles["Heading2"]))
    preview_cols = list(df.columns[:6])
    preview_df = df[preview_cols].head(15)
    table_data = [preview_cols] + [
        [str(val)[:28] for val in row] for row in preview_df.itertuples(index=False, name=None)
    ]
    data_table = Table(table_data, repeatRows=1)
    data_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(data_table)

    doc.build(story)
    logger.info(f"Exported PDF report for '{spec.report_id}' ({len(preview_df)} preview rows)")
    return buf.getvalue()


def export_powerbi_package(
    spec: ReportSpec,
    df: pd.DataFrame,
    kpis: Sequence[KPI | SuggestedKPI] | None = None,
    *,
    profile: DatasetProfile | None = None,
    understanding: DatasetUnderstanding | None = None,
) -> bytes:
    """Delegate Power BI ZIP generation to the modular `powerbi` package exporter."""
    table_name = spec.dataset_name or "dataset"
    return export_powerbi_package_zip(
        tables={table_name: df},
        spec=spec,
        kpis=kpis,
        profile=profile,
        understanding=understanding,
    )
