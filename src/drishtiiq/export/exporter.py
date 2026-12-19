"""Deterministic report and dataset exporters (HTML, PDF, Parquet, CSV, JSON, Power BI)."""

from __future__ import annotations

import base64
import contextlib
import html
import io
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from drishtiiq.ai.models import KPI, DatasetUnderstanding, SuggestedKPI
from drishtiiq.data.models import DatasetProfile
from drishtiiq.export.powerbi import export_powerbi_package_zip
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import DashboardSpec, ReportPage, ReportSpec
from drishtiiq.report.renderer import (
    RenderedSnapshotPage,
    RenderedSnapshotVisual,
    RenderedVisual,
    ReportSnapshot,
    SnapshotKPIValue,
    build_report_snapshot,
    build_visual_description,
    format_dataset_report_heading,
    format_kpi_value,
    partition_bento_visuals,
    render_snapshot,
    sanitize_dataset_link,
)
from drishtiiq.report.themes import get_dashboard_theme

logger = get_logger(__name__)


_BRAND_LOGO_PATH = Path(__file__).resolve().parents[3] / "assets" / "drishtiiq_logo.png"


def _brand_logo_html() -> str:
    """Return an inline base64 brand logo badge for offline HTML/PDF report headers."""
    if not _BRAND_LOGO_PATH.is_file():
        return ""
    encoded = base64.b64encode(_BRAND_LOGO_PATH.read_bytes()).decode("ascii")
    return (
        '<div class="brand-logo-wrap">'
        f'<img class="brand-logo" src="data:image/png;base64,{encoded}" alt="DrishtiIQ" />'
        "</div>"
    )


class PDFRendererError(RuntimeError):
    """Raised when a headless Chromium/browser PDF renderer is missing or fails."""


def export_csv(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_parquet(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to Parquet bytes via PyArrow."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow")
    return buf.getvalue()


def export_report_spec_json(spec: ReportSpec) -> bytes:
    """Serialize a validated `ReportSpec` / `DashboardSpec` to formatted JSON bytes."""
    return spec.model_dump_json(indent=2).encode("utf-8")


def _coerce_legacy_html_inputs(
    snapshot_or_spec: ReportSnapshot | DashboardSpec,
    rendered_or_visuals: Sequence[RenderedSnapshotPage] | Sequence[RenderedVisual],
) -> tuple[ReportSnapshot, list[RenderedSnapshotPage]]:
    """Support both snapshot-based exports and legacy `(spec, rendered_visuals)` calls."""
    if isinstance(snapshot_or_spec, ReportSnapshot):
        pages = [p for p in rendered_or_visuals if isinstance(p, RenderedSnapshotPage)]
        return snapshot_or_spec, pages

    spec = snapshot_or_spec
    snapshot = build_report_snapshot(spec)
    legacy_items: list[RenderedSnapshotVisual] = []
    for rv in rendered_or_visuals:
        if isinstance(rv, RenderedSnapshotPage):
            return snapshot, [p for p in rendered_or_visuals if isinstance(p, RenderedSnapshotPage)]
        if isinstance(rv, RenderedVisual):
            kpi_val: SnapshotKPIValue | None = None
            if rv.spec.chart_type in {"card", "kpi_card"} and rv.figure.data:
                raw_val = getattr(rv.figure.data[0], "value", 0.0) or 0.0
                kpi_val = SnapshotKPIValue(
                    value=float(raw_val),
                    formatted_value=format_kpi_value(float(raw_val)),
                )
            legacy_items.append(
                RenderedSnapshotVisual(
                    spec=rv.spec,
                    effective_spec=rv.spec,
                    page_id=spec.pages[0].page_id if spec.pages else "page_1",
                    figure=rv.figure,
                    kpi_card=kpi_val,
                    description=build_visual_description(rv.spec, kpi_card=kpi_val),
                )
            )
    page = (
        spec.pages[0]
        if spec.pages
        else ReportPage(
            page_id="page_1", title=spec.title, visual_ids=[v.spec.visual_id for v in legacy_items]
        )
    )
    return snapshot, [RenderedSnapshotPage(page=page, visuals=legacy_items)]


def _render_html_table_block(
    df: pd.DataFrame,
    *,
    total_rows: int,
    accent_color: str,
    text_color: str,
) -> str:
    """Render a capped HTML table with explicit 'Showing first N of M rows' caption."""
    if df.empty:
        return '<div class="empty-notice">No data matches the active filters.</div>'
    shown_rows = len(df)
    headers_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html: list[str] = []
    for row in df.itertuples(index=False, name=None):
        cells = "".join(f"<td>{html.escape(str(val))}</td>" for val in row)
        rows_html.append(f"<tr>{cells}</tr>")
    return (
        f'<div class="table-caption">Showing first {shown_rows:,} of {total_rows:,} rows</div>'
        '<div class="table-scroll">'
        f'<table class="snapshot-table" style="--accent:{accent_color}; --txt:{text_color};">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


_CHART_TYPE_LABELS: dict[str, str] = {
    "card": "KPI Card",
    "kpi_card": "KPI Card",
    "gauge": "KPI Gauge",
    "multi_row_card": "Top Performers Card",
    "bar": "Bar Chart",
    "stacked_bar": "Stacked Bar Chart",
    "stacked_bar_100": "100% Stacked Bar",
    "line": "Line Chart",
    "area": "Area Chart",
    "stacked_area": "Stacked Area Chart",
    "combo": "Combo Chart",
    "pie": "Pie Chart",
    "donut": "Donut Chart",
    "treemap": "Treemap",
    "sunburst": "Sunburst",
    "funnel": "Funnel Chart",
    "waterfall": "Waterfall Chart",
    "pareto": "Pareto Chart",
    "scatter": "Scatter Plot",
    "bubble": "Bubble Chart",
    "histogram": "Histogram",
    "box": "Box Plot",
    "violin": "Violin Plot",
    "heatmap": "Heatmap",
    "correlation_heatmap": "Correlation Heatmap",
    "calendar_heatmap": "Calendar Heatmap",
    "table": "Summary Table",
    "matrix": "Pivot Matrix",
    "map": "Geographic Map",
}


def _format_visual_fields_meta(item: RenderedSnapshotVisual) -> str:
    """Build a short human-readable field summary line for a visual guide card."""
    spec = item.effective_spec
    parts: list[str] = []
    agg = (spec.aggregation or "sum").strip().lower()
    if spec.y_columns:
        cols = ", ".join(c.replace("_", " ").title() for c in spec.y_columns[:2])
        parts.append(f"Measure: {agg.upper()}({cols})")
    if spec.x_column:
        parts.append(f"Axis / Dimension: {spec.x_column.replace('_', ' ').title()}")
    if spec.group_by:
        parts.append(f"Breakdown: {spec.group_by.replace('_', ' ').title()}")
    return " · ".join(parts)


def _render_descriptions_section_html(
    *,
    report_heading: str,
    dataset_desc: str,
    snapshot: ReportSnapshot,
    items_with_section: Sequence[tuple[RenderedSnapshotVisual, str]],
    accent_color: str,
) -> str:
    """Render Page 2+ Dashboard & Visual Descriptions section explaining every visual."""
    if not items_with_section:
        return ""

    guide_cards: list[str] = []
    for idx, (item, section_label) in enumerate(items_with_section, start=1):
        vis_desc = item.description or build_visual_description(
            item.effective_spec,
            kpi_card=item.kpi_card,
            data_df=item.table_df,
            is_empty=item.is_empty,
        )
        type_label = _CHART_TYPE_LABELS.get(
            item.spec.chart_type, item.spec.chart_type.replace("_", " ").title()
        )
        meta_line = _format_visual_fields_meta(item)
        meta_html = f'<div class="guide-meta">{html.escape(meta_line)}</div>' if meta_line else ""
        kpi_val_badge = ""
        if item.spec.chart_type in {"card", "kpi_card"} and item.kpi_card is not None:
            kpi_val_badge = (
                f'<span class="guide-value-pill" style="border-color: {accent_color};">'
                f"{html.escape(item.kpi_card.formatted_value)}</span>"
            )
        guide_cards.append(
            f'<article class="visual-guide-card" '
            f'data-guide-visual-id="{html.escape(item.spec.visual_id)}">'
            '<div class="guide-card-top">'
            f"<h3>{idx}. {html.escape(item.spec.title)}</h3>"
            '<div class="guide-badges">'
            f"{kpi_val_badge}"
            f'<span class="guide-badge guide-type">{html.escape(type_label)}</span>'
            f'<span class="guide-badge guide-section">{html.escape(section_label)}</span>'
            "</div>"
            "</div>"
            f"{meta_html}"
            f'<p class="guide-desc">{html.escape(vis_desc)}</p>'
            "</article>"
        )

    scope_line = (
        f"Active Filters Applied: {snapshot.filter_summary}."
        if snapshot.filter_chips
        else "Active Scope: Full curated dataset included."
    )
    return (
        '<section class="descriptions-page" data-section="visual-descriptions">'
        '<header class="descriptions-header">'
        "<div>"
        "<h2>Dashboard &amp; Visual Descriptions</h2>"
        '<p class="descriptions-subtitle">'
        f"Analytical guide explaining what {html.escape(report_heading)} and each visual represent."
        "</p>"
        "</div>"
        f'<span class="descriptions-count">{len(items_with_section)} Visuals</span>'
        "</header>"
        '<div class="descriptions-overview">'
        f"<strong>Dashboard Overview:</strong> {html.escape(dataset_desc)} "
        f"{html.escape(scope_line)}"
        "</div>"
        f'<div class="visual-guide-grid">{"".join(guide_cards)}</div>'
        "</section>"
    )


def _render_kpi_card_html(
    item: RenderedSnapshotVisual,
    accent_color: str,
) -> str:
    """Render a clean KPI card matching `st.metric` formatting and delta colors."""
    kpi = item.kpi_card
    val_text = kpi.formatted_value if kpi is not None else "0"
    delta_html = ""
    if kpi is not None and kpi.delta_display:
        is_neg = kpi.delta_pct is not None and kpi.delta_pct < 0
        delta_cls = "delta-neg" if is_neg else "delta-pos"
        arrow = "▼" if is_neg else "▲"
        delta_html = (
            f'<div class="kpi-delta {delta_cls}">{arrow} {html.escape(kpi.delta_display)}</div>'
        )
    return (
        f'<div class="kpi-box" style="border-top: 3px solid {accent_color};">'
        f'<div class="kpi-label">{html.escape(item.spec.title)}</div>'
        f'<div class="kpi-value">{html.escape(val_text)}</div>'
        f"{delta_html}"
        "</div>"
    )


def _normalize_row_spans_to_12(row_items: Sequence[RenderedSnapshotVisual]) -> list[int]:
    """Scale a row's column widths to fill all 12 CSS grid columns like `st.columns`."""
    if not row_items:
        return []
    raw_widths = [max(1, min(12, int(it.spec.position.width))) for it in row_items]
    total_w = sum(raw_widths)
    if total_w == 12:
        return raw_widths
    if total_w <= 0:
        even = max(1, 12 // len(raw_widths))
        spans = [even] * len(raw_widths)
        spans[-1] += 12 - sum(spans)
        return spans

    scaled = [max(1, (w * 12) // total_w) for w in raw_widths]
    diff = 12 - sum(scaled)
    idx = 0
    while diff > 0:
        scaled[idx % len(scaled)] += 1
        diff -= 1
        idx += 1
    while diff < 0:
        pos = idx % len(scaled)
        if scaled[pos] > 1:
            scaled[pos] -= 1
            diff += 1
        idx += 1
    return scaled


def _compute_a4_chart_height(
    rendered_pages: Sequence[RenderedSnapshotPage],
    *,
    has_chips: bool,
) -> int:
    """Compute a compact Plotly figure height so all dashboard rows fit cleanly on one A4 page."""
    row_groups: dict[tuple[str, int], list[RenderedSnapshotVisual]] = {}
    for page in rendered_pages:
        for item in page.visuals:
            key = (page.page.page_id, int(item.spec.position.row))
            row_groups.setdefault(key, []).append(item)

    kpi_rows = 0
    chart_rows = 0
    for items in row_groups.values():
        if items and all(v.spec.chart_type in {"card", "kpi_card"} for v in items):
            kpi_rows += 1
        else:
            chart_rows += 1

    if chart_rows <= 0:
        return 260
    avail_px = max(180, 610 - (kpi_rows * 78) - (26 if has_chips else 0))
    overhead_per_row = 38
    per_chart_h = int((avail_px - chart_rows * overhead_per_row) / chart_rows)
    return max(135, min(350, per_chart_h))


def _render_visual_card_html(
    item: RenderedSnapshotVisual,
    *,
    accent_color: str,
    text_color: str,
    for_pdf: bool,
    single_page_a4: bool,
    target_chart_height: int,
    plotly_embedded: bool,
    span_override: int | None = None,
) -> tuple[str, bool]:
    """Render a single KPI card, table, or Plotly visual card to HTML."""
    span = (
        span_override
        if span_override is not None
        else max(1, min(12, int(item.spec.position.width)))
    )
    vis_title_escaped = html.escape(item.spec.title)
    if item.spec.chart_type in {"card", "kpi_card"}:
        inner_html = _render_kpi_card_html(item, accent_color)
        return (
            '<article class="visual-card kpi-card" '
            f'data-visual-id="{html.escape(item.spec.visual_id)}" '
            f'data-chart-type="{html.escape(item.spec.chart_type)}" '
            f'style="grid-column: span {span};">{inner_html}</article>'
        ), plotly_embedded

    if item.is_empty:
        inner_body = '<div class="empty-notice">No data matches the active filters.</div>'
    elif item.table_df is not None:
        inner_body = _render_html_table_block(
            item.table_df,
            total_rows=item.total_rows,
            accent_color=accent_color,
            text_color=text_color,
        )
    elif item.figure is not None:
        include_js: str | bool = not plotly_embedded
        plotly_embedded = True
        fig_cfg = (
            {"staticPlot": True, "displayModeBar": False, "responsive": True}
            if for_pdf
            else {"displayModeBar": "hover", "responsive": True, "scrollZoom": True}
        )
        fig_to_export = go.Figure(item.figure)
        if single_page_a4:
            if for_pdf and item.spec.chart_type in {"multi_row_card", "table", "matrix"}:
                fig_to_export.update_traces(
                    header={"height": 18, "font": {"size": 9}},
                    cells={"height": 15, "font": {"size": 9}},
                )
            fig_to_export.update_layout(
                height=target_chart_height,
                title_text=None,
                margin={"l": 34, "r": 12, "t": 6 if for_pdf else 10, "b": 18 if for_pdf else 24},
            )
        inner_body = fig_to_export.to_html(
            full_html=False,
            include_plotlyjs=include_js,
            config=fig_cfg,
        )
    else:
        inner_body = '<div class="empty-notice">Visual output unavailable.</div>'

    card_html = (
        f'<article class="visual-card" data-visual-id="{html.escape(item.spec.visual_id)}" '
        f'data-chart-type="{html.escape(item.spec.chart_type)}" '
        f'style="grid-column: span {span};">'
        f"<h3>{vis_title_escaped}</h3>"
        f"{inner_body}"
        "</article>"
    )
    return card_html, plotly_embedded


def export_html_report(
    snapshot_or_spec: ReportSnapshot | DashboardSpec,
    rendered_or_visuals: Sequence[RenderedSnapshotPage] | Sequence[RenderedVisual],
    *,
    for_pdf: bool = False,
) -> bytes:
    """Render a clean offline A4 HTML report with heading, link, description, and dashboard."""
    snapshot, rendered_pages = _coerce_legacy_html_inputs(snapshot_or_spec, rendered_or_visuals)
    spec = snapshot.spec
    theme = get_dashboard_theme(spec.theme_id)
    effective_font = spec.font_family or theme.font_family
    heading_weight = str(theme.title_style.get("font_weight", "700"))
    heading_transform = str(theme.title_style.get("text_transform", "none"))
    heading_spacing = str(theme.title_style.get("letter_spacing", "normal"))
    title_size = int(theme.font_sizes.get("title", 20))
    card_title_size = int(theme.font_sizes.get("card_title", 14))
    kpi_size = int(theme.font_sizes.get("kpi_value", 22))
    body_size = int(theme.font_sizes.get("body", 12))
    is_a4_single = bool(snapshot.single_page_a4)
    card_pad = (
        "6px 9px"
        if for_pdf and is_a4_single
        else ("8px 12px" if (is_a4_single or spec.density == "compact") else "14px 18px")
    )
    grid_gap = (
        "6px"
        if for_pdf and is_a4_single
        else ("8px" if (is_a4_single or spec.density == "compact") else "14px")
    )

    report_heading = format_dataset_report_heading(snapshot.dataset_name)
    dataset_desc = (
        snapshot.dataset_description
        or f"Analytical report for the '{snapshot.dataset_name}' dataset."
    )
    safe_link = sanitize_dataset_link(snapshot.dataset_link) or f"{snapshot.dataset_name}.csv"
    link_label = snapshot.dataset_link_label or f"Open Dataset ({snapshot.dataset_name})"
    brand_logo_html = _brand_logo_html()

    filter_bar_html = ""
    if snapshot.filter_chips:
        chips_html = "".join(
            f'<span class="filter-chip">{html.escape(c.label)}</span>'
            for c in snapshot.filter_chips
        )
        filter_bar_html = f'<div class="filter-bar">{chips_html}</div>'

    plotly_embedded = False
    target_chart_h = _compute_a4_chart_height(
        rendered_pages,
        has_chips=bool(snapshot.filter_chips),
    )
    page_sections: list[str] = []
    guide_items: list[tuple[RenderedSnapshotVisual, str]] = []

    if is_a4_single:
        all_items: list[RenderedSnapshotVisual] = [
            item for rpage in rendered_pages for item in rpage.visuals
        ]
        left_specs, _ = partition_bento_visuals([item.spec for item in all_items])
        left_ids = {s.visual_id for s in left_specs}
        left_items = [item for item in all_items if item.spec.visual_id in left_ids]
        main_items = [item for item in all_items if item.spec.visual_id not in left_ids]

        left_cards_html: list[str] = []
        for item in left_items:
            guide_items.append((item, "Overview Rail"))
            l_card, plotly_embedded = _render_visual_card_html(
                item,
                accent_color=theme.accent_color,
                text_color=theme.text_color,
                for_pdf=for_pdf,
                single_page_a4=True,
                target_chart_height=145 if for_pdf else 185,
                plotly_embedded=plotly_embedded,
                span_override=12,
            )
            left_cards_html.append(l_card)

        main_rows: dict[int, list[RenderedSnapshotVisual]] = {}
        for item in main_items:
            main_rows.setdefault(int(item.spec.position.row), []).append(item)

        sorted_row_keys = sorted(main_rows.keys())
        non_kpi_rows = [
            rk
            for rk in sorted_row_keys
            if not all(v.spec.chart_type in {"card", "kpi_card"} for v in main_rows[rk])
        ]
        n_chart_rows = max(1, len(non_kpi_rows))
        has_kpi_row = len(non_kpi_rows) < len(sorted_row_keys)
        avail_main_h = 840 - (110 if has_kpi_row else 0)
        fallback_row_h = max(180, min(330, int((avail_main_h - n_chart_rows * 44) / n_chart_rows)))

        main_row_blocks: list[str] = []
        chart_row_idx = 0
        for rk in sorted_row_keys:
            row_items = sorted(main_rows[rk], key=lambda it: it.spec.position.col)
            row_spans = _normalize_row_spans_to_12(row_items)
            is_kpi_row = all(v.spec.chart_type in {"card", "kpi_card"} for v in row_items)
            if is_kpi_row:
                row_target_h = 76 if for_pdf else 110
            elif n_chart_rows <= 2:
                if for_pdf:
                    row_target_h = 195 if chart_row_idx == 0 else 180
                else:
                    row_target_h = 292 if chart_row_idx == 0 else 262
                chart_row_idx += 1
            else:
                row_target_h = min(155, fallback_row_h) if for_pdf else fallback_row_h
                chart_row_idx += 1

            row_cards: list[str] = []
            for item, span_w in zip(row_items, row_spans, strict=True):
                guide_items.append((item, "Headline KPI" if is_kpi_row else "Main Dashboard"))
                c_html, plotly_embedded = _render_visual_card_html(
                    item,
                    accent_color=theme.accent_color,
                    text_color=theme.text_color,
                    for_pdf=for_pdf,
                    single_page_a4=True,
                    target_chart_height=row_target_h,
                    plotly_embedded=plotly_embedded,
                    span_override=span_w,
                )
                row_cards.append(c_html)
            main_row_blocks.append(f'<div class="grid-12">{"".join(row_cards)}</div>')

        main_html = (
            "".join(main_row_blocks)
            if main_row_blocks
            else '<div class="empty-notice">No visuals configured on this dashboard.</div>'
        )
        left_visuals_block = f'<div class="bento-left-stack">{"".join(left_cards_html)}</div>'
        body_shell = (
            '<div class="bento-shell-16x9">'
            '<aside class="bento-left-rail">'
            '<header class="report-header">'
            f"{brand_logo_html}"
            f"<h1>{html.escape(report_heading)}</h1>"
            f'<p class="dataset-description">{html.escape(dataset_desc)}</p>'
            f'<a class="dataset-link" href="{html.escape(safe_link)}" target="_blank"'
            f' rel="noopener noreferrer">{html.escape(link_label)}</a>'
            f"{filter_bar_html}"
            "</header>"
            f"{left_visuals_block}"
            "</aside>"
            f'<main class="bento-main-grid a4-dashboard">{main_html}</main>'
            "</div>"
        )
    else:
        total_pages = max(1, len(rendered_pages))
        for page_idx, rpage in enumerate(rendered_pages, start=1):
            cards_html: list[str] = []
            for item in rpage.visuals:
                guide_items.append((item, rpage.page.title))
                card_html, plotly_embedded = _render_visual_card_html(
                    item,
                    accent_color=theme.accent_color,
                    text_color=theme.text_color,
                    for_pdf=for_pdf,
                    single_page_a4=False,
                    target_chart_height=target_chart_h,
                    plotly_embedded=plotly_embedded,
                )
                cards_html.append(card_html)

            page_body = (
                f'<div class="grid-12">{"".join(cards_html)}</div>'
                if cards_html
                else '<div class="empty-notice">No visuals configured on this page.</div>'
            )
            page_sections.append(
                f'<section class="dashboard-page" data-page-id="{html.escape(rpage.page.page_id)}">'
                '<div class="page-banner">'
                f"<h2>{html.escape(rpage.page.title)}</h2>"
                f'<span class="page-counter">Page {page_idx} of {total_pages}</span>'
                "</div>"
                f"{page_body}"
                "</section>"
            )

    descriptions_section_html = _render_descriptions_section_html(
        report_heading=report_heading,
        dataset_desc=dataset_desc,
        snapshot=snapshot,
        items_with_section=guide_items,
        accent_color=theme.accent_color,
    )
    sheet_class = "container a4-sheet" if is_a4_single else "container"
    single_a4_attr = "true" if is_a4_single else "false"
    link_attr = html.escape(safe_link)
    link_txt = html.escape(link_label)
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(report_heading)}</title>
  <style>
    @page {{
      size: A4 landscape;
      margin: 5mm;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background-color: {theme.background};
      color: {theme.text_color};
      font-family: {effective_font};
      font-size: {body_size}px;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      padding: {"8px 10px" if for_pdf else "14px 18px"};
    }}
    .a4-sheet {{
      width: {"1030px" if for_pdf else "1600px"};
      max-width: {"1030px" if for_pdf else "100%"};
      min-height: {"0" if for_pdf else "900px"};
      aspect-ratio: {"auto" if for_pdf else "16 / 9"};
      margin: {"0 auto" if for_pdf else "12px auto"};
      padding: {"6px 8px" if for_pdf else "14px 18px"};
      background-color: {theme.background};
      {"box-shadow: 0 4px 18px rgba(15, 23, 42, 0.12); border-radius: 6px;" if not for_pdf else ""}
    }}
    .bento-shell-16x9 {{
      display: grid;
      grid-template-columns: {"230px minmax(0, 1fr)" if for_pdf else "320px minmax(0, 1fr)"};
      gap: {"8px" if for_pdf else "10px"};
      align-items: start;
      width: 100%;
    }}
    .bento-left-rail {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 0;
    }}
    .bento-left-stack {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .bento-main-grid {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 0;
    }}
    .report-header {{
      background: {theme.card_background};
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-left: 5px solid {theme.accent_color};
      border-radius: {theme.border_radius};
      box-shadow: {theme.shadow};
      padding: {card_pad};
      margin-bottom: {grid_gap};
    }}
    .header-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 4px;
    }}
    .report-header h1 {{
      margin: 0;
      font-size: {title_size}px;
      font-weight: {heading_weight};
      text-transform: {heading_transform};
      letter-spacing: {heading_spacing};
      color: {theme.text_color};
      line-height: 1.2;
    }}
    .brand-logo-wrap {{
      margin-bottom: {"4px" if for_pdf else "6px"};
    }}
    .brand-logo {{
      display: block;
      height: {"22px" if for_pdf else "28px"};
      width: auto;
      background: #FFFFFF;
      padding: 2px 6px;
      border-radius: 4px;
    }}
    .dataset-link {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 10px;
      border-radius: 6px;
      background: {theme.accent_color}18;
      border: 1px solid {theme.accent_color};
      color: {theme.accent_color};
      font-size: 12px;
      font-weight: 600;
      text-decoration: none;
    }}
    .dataset-link:hover {{
      text-decoration: underline;
    }}
    .dataset-description {{
      margin: 6px 0 8px 0;
      color: {theme.text_color};
      font-size: {body_size}px;
      line-height: 1.35;
    }}
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin-top: 6px;
      padding-top: 6px;
      border-top: 1px solid rgba(148, 163, 184, 0.2);
      font-size: 11px;
    }}
    .filter-chip {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      background: {theme.accent_color}22;
      border: 1px solid {theme.accent_color};
      color: {theme.text_color};
      font-weight: 600;
    }}
    .dashboard-page {{
      margin-bottom: 18px;
    }}
    .a4-dashboard {{
      margin-bottom: 0;
    }}
    .page-banner {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 2px solid {theme.accent_color};
      padding-bottom: 4px;
      margin-bottom: {grid_gap};
    }}
    .page-banner h2 {{
      margin: 0;
      font-size: {card_title_size + 2}px;
      font-weight: {heading_weight};
      color: {theme.text_color};
    }}
    .page-counter {{ font-size: 12px; opacity: 0.75; }}
    .grid-12 {{
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: {grid_gap};
      align-items: stretch;
    }}
    .visual-card {{
      background: {theme.card_background};
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: {theme.border_radius};
      box-shadow: {theme.shadow};
      padding: {card_pad};
      overflow: hidden;
      min-width: 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .visual-card h3 {{
      margin: 0 0 4px 0;
      font-size: {card_title_size}px;
      font-weight: {heading_weight};
      color: {theme.text_color};
      line-height: 1.25;
    }}
    .kpi-card {{ padding: 0; }}
    .kpi-box {{
      padding: {card_pad};
      border-radius: {theme.border_radius};
      height: 100%;
    }}
    .kpi-label {{
      font-size: {max(10 if for_pdf else 11, card_title_size - 2)}px;
      color: {theme.text_color};
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .kpi-value {{ font-size: {
        19 if for_pdf else kpi_size
    }px; font-weight: 700; line-height: 1.15; }}
    .kpi-delta {{ margin-top: 3px; font-size: 10.5px; font-weight: 600; }}
    .descriptions-page {{
      width: {"1030px" if for_pdf else "1600px"};
      max-width: {"1030px" if for_pdf else "100%"};
      margin: {"0 auto" if for_pdf else "18px auto 24px auto"};
      padding: {"10px 12px" if for_pdf else "18px 22px"};
      background-color: {theme.background};
      break-before: page;
      page-break-before: always;
      {"box-shadow: 0 4px 18px rgba(15, 23, 42, 0.12); border-radius: 6px;" if not for_pdf else ""}
    }}
    .descriptions-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      border-bottom: 2px solid {theme.accent_color};
      padding-bottom: 8px;
      margin-bottom: 10px;
    }}
    .descriptions-header h2 {{
      margin: 0;
      font-size: {title_size}px;
      font-weight: {heading_weight};
      color: {theme.text_color};
    }}
    .descriptions-subtitle {{
      margin: 4px 0 0 0;
      font-size: {body_size}px;
      color: {theme.text_color};
    }}
    .descriptions-count {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      background: {theme.accent_color}18;
      border: 1px solid {theme.accent_color};
      color: {theme.accent_color};
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .descriptions-overview {{
      background: {theme.card_background};
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-left: 4px solid {theme.accent_color};
      border-radius: {theme.border_radius};
      padding: 10px 14px;
      margin-bottom: 12px;
      font-size: {body_size}px;
      line-height: 1.4;
      color: {theme.text_color};
    }}
    .visual-guide-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      align-items: stretch;
    }}
    .visual-guide-card {{
      background: {theme.card_background};
      border: 1px solid rgba(148, 163, 184, 0.28);
      border-top: 3px solid {theme.accent_color};
      border-radius: {theme.border_radius};
      box-shadow: {theme.shadow};
      padding: {"10px 12px" if for_pdf else "12px 15px"};
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .guide-card-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
      margin-bottom: 4px;
    }}
    .guide-card-top h3 {{
      margin: 0;
      font-size: {card_title_size}px;
      font-weight: {heading_weight};
      color: {theme.text_color};
      line-height: 1.25;
    }}
    .guide-badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      justify-content: flex-end;
      flex-shrink: 0;
    }}
    .guide-badge, .guide-value-pill {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 600;
      white-space: nowrap;
      color: {theme.text_color};
      background: rgba(148, 163, 184, 0.16);
      border: 1px solid rgba(148, 163, 184, 0.35);
    }}
    .guide-type {{
      background: {theme.accent_color}1A;
      border-color: {theme.accent_color};
      color: {theme.accent_color};
    }}
    .guide-value-pill {{
      font-weight: 700;
      background: {theme.card_background};
    }}
    .guide-meta {{
      font-size: 11px;
      font-weight: 600;
      color: {theme.text_color};
      margin-bottom: 5px;
    }}
    .guide-desc {{
      margin: 0;
      font-size: {body_size}px;
      line-height: 1.4;
      color: {theme.text_color};
    }}
    .delta-pos {{ color: #16A34A; }}
    .delta-neg {{ color: #DC2626; }}
    .table-caption {{ font-size: 11px; opacity: 0.78; margin-bottom: 4px; }}
    .table-scroll {{ overflow-x: auto; }}
    .snapshot-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 11px;
    }}
    .snapshot-table th {{
      background: {theme.accent_color};
      color: #FFFFFF;
      text-align: left;
      padding: 5px 7px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.35);
    }}
    .snapshot-table td {{
      padding: 4px 7px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.2);
      color: {theme.text_color};
    }}
    .empty-notice {{
      padding: 16px;
      text-align: center;
      border: 1px dashed rgba(148, 163, 184, 0.45);
      border-radius: 6px;
      opacity: 0.8;
      font-style: italic;
    }}
    .plotly-graph-div {{ width: 100% !important; }}
    @media print {{
      .container, .a4-sheet {{ max-width: none; padding: 0; margin: 0; box-shadow: none; }}
      .descriptions-page {{
        max-width: none;
        margin: 0;
        padding: 6px 8px;
        box-shadow: none;
        break-before: page;
        page-break-before: always;
      }}
      .dashboard-page {{ break-after: page; page-break-after: always; margin-bottom: 0; }}
      .dashboard-page:last-of-type, .a4-dashboard {{ break-after: auto; page-break-after: auto; }}
    }}
    @media screen and (max-width: 820px) {{
      {
        ""
        if for_pdf
        else (
            ".bento-shell-16x9 { grid-template-columns: 1fr; } "
            ".visual-card { grid-column: span 12 !important; } "
            ".visual-guide-grid { grid-template-columns: 1fr; }"
        )
    }
    }}
  </style>
</head>
<body data-theme-id="{html.escape(theme.theme_id)}" data-single-a4="{single_a4_attr}">
  <div class="{sheet_class}">
    {
        body_shell
        if is_a4_single
        else f'''<header class="report-header">
      {brand_logo_html}
      <div class="header-top">
        <h1>{html.escape(report_heading)}</h1>
        <a class="dataset-link" href="{link_attr}" target="_blank"
           rel="noopener noreferrer">{link_txt}</a>
      </div>
      <p class="dataset-description">{html.escape(dataset_desc)}</p>
      {filter_bar_html}
    </header>
    {"".join(page_sections)}'''
    }
  </div>
  {descriptions_section_html}
  <script>
    function fitSingleA4Sheet() {{
      if (document.body.getAttribute("data-single-a4") !== "true") return;
      var sheet = document.querySelector(".a4-sheet");
      if (!sheet) return;
      sheet.style.zoom = "1";
      var h = sheet.scrollHeight || 0;
      var w = sheet.scrollWidth || 0;
      var s = 1;
      if (w > 1020) s = Math.min(s, 1020 / w);
      if (h > 640) s = Math.min(s, 640 / h);
      if (s < 1) sheet.style.zoom = String(Math.max(0.50, s));
    }}
    window.addEventListener("load", function () {{
      fitSingleA4Sheet();
      setTimeout(fitSingleA4Sheet, 150);
    }});
    window.addEventListener("beforeprint", function () {{
      if (window.Plotly && window.Plotly.Plots) {{
        document.querySelectorAll(".plotly-graph-div").forEach(function (el) {{
          try {{ window.Plotly.Plots.resize(el); }} catch (e) {{}}
        }});
      }}
      fitSingleA4Sheet();
    }});
  </script>
</body>
</html>"""

    total_visuals = sum(len(p.visuals) for p in rendered_pages)
    logger.info(
        f"Exported A4 HTML report for '{snapshot.dataset_name}' "
        f"({len(rendered_pages)} page(s), {total_visuals} visual(s), single_a4={is_a4_single})"
    )
    return document.encode("utf-8")


def _find_system_chromium_binary() -> str | None:
    """Locate an installed Chrome, Chromium, or Microsoft Edge executable."""
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found

    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for path_str in candidates:
        if Path(path_str).is_file():
            return path_str
    return None


def _render_html_to_pdf_via_playwright(html_text: str, snapshot: ReportSnapshot) -> bytes:
    """Render HTML to A4 landscape PDF bytes using Playwright Chromium or system channels."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise PDFRendererError(
            "Playwright is not installed. "
            "Run `pip install playwright && playwright install chromium`."
        ) from exc

    result_box: dict[str, Any] = {}

    def _worker() -> None:
        last_err: Exception | None = None
        try:
            with sync_playwright() as pw:
                launch_attempts: list[dict[str, Any]] = []
                try:
                    if Path(pw.chromium.executable_path).is_file():
                        launch_attempts.append(
                            {
                                "headless": True,
                                "timeout": 10000,
                                "args": ["--no-sandbox", "--disable-gpu"],
                            }
                        )
                except Exception:
                    pass
                for ch in ("chrome", "msedge"):
                    launch_attempts.append(
                        {
                            "channel": ch,
                            "headless": True,
                            "timeout": 10000,
                            "args": ["--no-sandbox", "--disable-gpu"],
                        }
                    )

                for kwargs in launch_attempts:
                    browser = None
                    try:
                        browser = pw.chromium.launch(**kwargs)
                        vp = (
                            {"width": 1080, "height": 760}
                            if snapshot.single_page_a4
                            else {"width": 1122, "height": 794}
                        )
                        page = browser.new_page(viewport=vp)
                        page.set_content(html_text, wait_until="load")
                        page.evaluate(
                            "() => {"
                            "  if (window.Plotly && window.Plotly.Plots) {"
                            "    document.querySelectorAll('.plotly-graph-div').forEach(el => "
                            "      window.Plotly.Plots.resize(el));"
                            "  }"
                            "  if (typeof fitSingleA4Sheet === 'function') { fitSingleA4Sheet(); }"
                            "}"
                        )
                        pdf_bytes = page.pdf(
                            format="A4",
                            landscape=True,
                            print_background=True,
                            display_header_footer=False,
                            scale=1.0,
                            margin={
                                "top": "5mm",
                                "bottom": "5mm",
                                "left": "5mm",
                                "right": "5mm",
                            },
                        )
                        result_box["pdf"] = bytes(pdf_bytes)
                        return
                    except Exception as exc:
                        last_err = exc
                    finally:
                        if browser is not None:
                            with contextlib.suppress(Exception):
                                browser.close()
        except Exception as exc:
            last_err = exc
        result_box["error"] = str(last_err or "No Chromium/Chrome/Edge executable available.")

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    worker.join(timeout=20.0)
    if "pdf" in result_box:
        return result_box["pdf"]
    if worker.is_alive():
        raise PDFRendererError(
            "Timed out waiting for headless Chromium/Chrome/Edge PDF renderer (20s)."
        )
    raise PDFRendererError(
        f"Headless Chromium/Chrome/Edge browser unavailable via Playwright: "
        f"{result_box.get('error', 'unknown error')}"
    )


def _render_html_to_pdf_via_cli(html_text: str, executable: str) -> bytes:
    """Render HTML to A4 landscape PDF bytes using system Chrome/Edge `--print-to-pdf`."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_path = tmp_path / "report.html"
        pdf_path = tmp_path / "report.pdf"
        profile_dir = tmp_path / "browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_text, encoding="utf-8")

        cmd = [
            executable,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--window-size=1600,900",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path}",
            "--virtual-time-budget=8000",
            html_path.as_uri(),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=False)
        except Exception as exc:
            raise PDFRendererError(f"Browser PDF CLI execution failed: {exc}") from exc
        if proc.returncode != 0 or not pdf_path.is_file():
            raise PDFRendererError(
                f"Browser PDF CLI failed (exit={proc.returncode}): {proc.stderr.strip()}"
            )
        return pdf_path.read_bytes()


def render_html_to_pdf_bytes(html_text: str, snapshot: ReportSnapshot) -> bytes:
    """Convert snapshot HTML into pixel-faithful A4 landscape PDF via Playwright or CLI."""
    errors: list[str] = []
    # In restricted Windows sandboxes, Playwright named pipes can block while CLI checks quickly.
    if os.environ.get("DRISHTIIQ_PDF_PREFER_CLI") != "1":
        try:
            return _render_html_to_pdf_via_playwright(html_text, snapshot)
        except PDFRendererError as exc:
            errors.append(str(exc))

    exe = _find_system_chromium_binary()
    if exe:
        try:
            return _render_html_to_pdf_via_cli(html_text, exe)
        except PDFRendererError as exc:
            errors.append(str(exc))

    detail = " | ".join(errors) if errors else "No headless Chromium/Chrome/Edge found."
    raise PDFRendererError(
        "Unable to generate pixel-faithful PDF because no headless Chromium renderer could start. "
        "Run `python -m playwright install chromium` or ensure Google Chrome / Microsoft Edge is "
        f"available. Details: {detail}"
    )


def export_pdf_report(
    snapshot_or_spec: ReportSnapshot | DashboardSpec,
    rendered_or_df: Sequence[RenderedSnapshotPage] | pd.DataFrame | None = None,
    kpis: Sequence[KPI | SuggestedKPI] | None = None,
    *,
    require_browser: bool = True,
) -> bytes:
    """Generate a pixel-faithful A4 landscape PDF from `ReportSnapshot` (or legacy inputs)."""
    del kpis  # KPI cards come directly from the shared ReportSnapshot visuals.
    if isinstance(snapshot_or_spec, ReportSnapshot):
        snapshot = snapshot_or_spec
        if isinstance(rendered_or_df, Sequence) and not isinstance(rendered_or_df, str | bytes):
            rendered_pages = [p for p in rendered_or_df if isinstance(p, RenderedSnapshotPage)]
        elif isinstance(rendered_or_df, pd.DataFrame):
            rendered_pages = render_snapshot(snapshot, {"main": rendered_or_df})
        else:
            rendered_pages = []
    else:
        spec = snapshot_or_spec
        df = rendered_or_df if isinstance(rendered_or_df, pd.DataFrame) else pd.DataFrame()
        snapshot = build_report_snapshot(spec, df=df if not df.empty else None)
        rendered_pages = render_snapshot(snapshot, {"main": df}) if not df.empty else []

    html_bytes = export_html_report(snapshot, rendered_pages, for_pdf=True)
    html_text = html_bytes.decode("utf-8")

    try:
        pdf_bytes = render_html_to_pdf_bytes(html_text, snapshot)
    except PDFRendererError:
        if require_browser:
            raise
        raise

    logger.info(
        f"Exported pixel-faithful PDF report for '{snapshot.spec.report_id}' "
        f"({len(rendered_pages)} page(s), {len(pdf_bytes)} bytes)"
    )
    return pdf_bytes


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
