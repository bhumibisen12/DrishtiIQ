"""Deterministic report and dataset exporters (HTML, PDF, Parquet, CSV, JSON, Power BI)."""

from __future__ import annotations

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
    format_kpi_value,
    render_snapshot,
)
from drishtiiq.report.themes import get_dashboard_theme

logger = get_logger(__name__)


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


def _render_kpi_card_html(item: RenderedSnapshotVisual, accent_color: str) -> str:
    """Render a KPI card matching `st.metric` formatting and delta colors."""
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
        f'<div class="kpi-box" style="border-left: 4px solid {accent_color};">'
        f'<div class="kpi-label">{html.escape(item.spec.title)}</div>'
        f'<div class="kpi-value">{html.escape(val_text)}</div>'
        f"{delta_html}"
        "</div>"
    )


def export_html_report(
    snapshot_or_spec: ReportSnapshot | DashboardSpec,
    rendered_or_visuals: Sequence[RenderedSnapshotPage] | Sequence[RenderedVisual],
    *,
    for_pdf: bool = False,
) -> bytes:
    """Render a self-contained offline HTML report faithfully matching the dashboard snapshot."""
    snapshot, rendered_pages = _coerce_legacy_html_inputs(snapshot_or_spec, rendered_or_visuals)
    spec = snapshot.spec
    theme = get_dashboard_theme(spec.theme_id)
    effective_font = spec.font_family or theme.font_family
    heading_weight = str(theme.title_style.get("font_weight", "700"))
    heading_transform = str(theme.title_style.get("text_transform", "none"))
    heading_spacing = str(theme.title_style.get("letter_spacing", "normal"))
    title_size = int(theme.font_sizes.get("title", 22))
    card_title_size = int(theme.font_sizes.get("card_title", 15))
    kpi_size = int(theme.font_sizes.get("kpi_value", 26))
    body_size = int(theme.font_sizes.get("body", 13))
    card_pad = "10px 14px" if spec.density == "compact" else "16px 20px"
    grid_gap = "10px" if spec.density == "compact" else "16px"

    chips_html = (
        "".join(
            f'<span class="filter-chip">{html.escape(c.label)}</span>'
            for c in snapshot.filter_chips
        )
        if snapshot.filter_chips
        else '<span class="filter-chip muted">No active filters (showing all rows)</span>'
    )

    plotly_embedded = False
    page_sections: list[str] = []
    total_pages = max(1, len(rendered_pages))

    for page_idx, rpage in enumerate(rendered_pages, start=1):
        cards_html: list[str] = []
        for item in rpage.visuals:
            span = max(1, min(12, int(item.spec.position.width)))
            vis_title_escaped = html.escape(item.spec.title)
            if item.spec.chart_type in {"card", "kpi_card"}:
                inner_html = _render_kpi_card_html(item, theme.accent_color)
                cards_html.append(
                    '<article class="visual-card kpi-card" '
                    f'data-visual-id="{html.escape(item.spec.visual_id)}" '
                    f'data-chart-type="{html.escape(item.spec.chart_type)}" '
                    f'style="grid-column: span {span};">{inner_html}</article>'
                )
                continue

            if item.is_empty:
                inner_body = '<div class="empty-notice">No data matches the active filters.</div>'
            elif item.table_df is not None:
                inner_body = _render_html_table_block(
                    item.table_df,
                    total_rows=item.total_rows,
                    accent_color=theme.accent_color,
                    text_color=theme.text_color,
                )
            elif item.figure is not None:
                include_js: str | bool = not plotly_embedded
                plotly_embedded = True
                fig_cfg = (
                    {"staticPlot": True, "displayModeBar": False, "responsive": True}
                    if for_pdf
                    else {"displayModeBar": True, "responsive": True, "scrollZoom": True}
                )
                inner_body = item.figure.to_html(
                    full_html=False,
                    include_plotlyjs=include_js,
                    config=fig_cfg,
                )
            else:
                inner_body = '<div class="empty-notice">Visual output unavailable.</div>'

            cards_html.append(
                f'<article class="visual-card" data-visual-id="{html.escape(item.spec.visual_id)}" '
                f'data-chart-type="{html.escape(item.spec.chart_type)}" '
                f'style="grid-column: span {span};">'
                f"<h3>{vis_title_escaped}</h3>"
                f"{inner_body}"
                "</article>"
            )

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

    subtitle_html = f'<p class="subtitle">{html.escape(spec.subtitle)}</p>' if spec.subtitle else ""
    summary_html = f'<p class="summary">{html.escape(spec.summary)}</p>' if spec.summary else ""
    rows_label = f"{snapshot.filtered_row_count:,} of {snapshot.source_row_count:,}"
    theme_label = f"{html.escape(theme.name)} ({html.escape(theme.theme_id)})"

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(spec.title)}</title>
  <style>
    @page {{
      size: A4 landscape;
      margin: 14mm 10mm 14mm 10mm;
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
      max-width: 1360px;
      margin: 0 auto;
      padding: {"12px 16px" if for_pdf else "24px 28px"};
    }}
    .report-header {{
      background: {theme.card_background};
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-left: 6px solid {theme.accent_color};
      border-radius: {theme.border_radius};
      box-shadow: {theme.shadow};
      padding: {card_pad};
      margin-bottom: {grid_gap};
    }}
    .report-header h1 {{
      margin: 0 0 6px 0;
      font-size: {title_size}px;
      font-weight: {heading_weight};
      text-transform: {heading_transform};
      letter-spacing: {heading_spacing};
      color: {theme.text_color};
    }}
    .subtitle {{ margin: 0 0 6px 0; opacity: 0.85; font-size: {body_size + 1}px; }}
    .summary {{ margin: 0 0 10px 0; opacity: 0.9; }}
    .meta-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      opacity: 0.85;
      margin-bottom: 8px;
    }}
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      padding-top: 8px;
      border-top: 1px solid rgba(148, 163, 184, 0.2);
      font-size: 12px;
    }}
    .filter-chip {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      background: {theme.accent_color}22;
      border: 1px solid {theme.accent_color};
      color: {theme.text_color};
      font-weight: 600;
    }}
    .filter-chip.muted {{
      border-color: rgba(148, 163, 184, 0.45);
      background: transparent;
      font-weight: 400;
      opacity: 0.8;
    }}
    .dashboard-page {{
      margin-bottom: 24px;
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
      font-size: {card_title_size + 3}px;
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
      margin: 0 0 8px 0;
      font-size: {card_title_size}px;
      font-weight: {heading_weight};
      color: {theme.text_color};
    }}
    .kpi-card {{ padding: 0; }}
    .kpi-box {{
      padding: {card_pad};
      border-radius: {theme.border_radius};
      height: 100%;
    }}
    .kpi-label {{ font-size: {card_title_size}px; opacity: 0.85; margin-bottom: 6px; }}
    .kpi-value {{ font-size: {kpi_size}px; font-weight: 700; line-height: 1.15; }}
    .kpi-delta {{ margin-top: 6px; font-size: 12px; font-weight: 600; }}
    .delta-pos {{ color: #16A34A; }}
    .delta-neg {{ color: #DC2626; }}
    .table-caption {{ font-size: 12px; opacity: 0.78; margin-bottom: 6px; }}
    .table-scroll {{ overflow-x: auto; }}
    .snapshot-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    .snapshot-table th {{
      background: {theme.accent_color};
      color: #FFFFFF;
      text-align: left;
      padding: 6px 8px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.35);
    }}
    .snapshot-table td {{
      padding: 5px 8px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.2);
      color: {theme.text_color};
    }}
    .empty-notice {{
      padding: 20px;
      text-align: center;
      border: 1px dashed rgba(148, 163, 184, 0.45);
      border-radius: 6px;
      opacity: 0.8;
      font-style: italic;
    }}
    .plotly-graph-div {{ width: 100% !important; }}
    @media print {{
      .container {{ max-width: none; padding: 0; }}
      .dashboard-page {{ break-after: page; page-break-after: always; margin-bottom: 0; }}
      .dashboard-page:last-of-type {{ break-after: auto; page-break-after: auto; }}
    }}
    @media (max-width: 820px) {{
      .visual-card {{ grid-column: span 12 !important; }}
    }}
  </style>
</head>
<body data-theme-id="{html.escape(theme.theme_id)}">
  <div class="container">
    <header class="report-header">
      <h1>{html.escape(spec.title)}</h1>
      {subtitle_html}
      {summary_html}
      <div class="meta-row">
        <span><strong>Dataset:</strong> {html.escape(snapshot.dataset_name)}</span>
        <span><strong>Rows:</strong> {rows_label}</span>
        <span><strong>Theme:</strong> {theme_label}</span>
        <span><strong>Generated:</strong> {html.escape(snapshot.generated_at)}</span>
      </div>
      <div class="filter-bar">
        <strong>Active Filters (Snapshot):</strong> {chips_html}
      </div>
    </header>
    {"".join(page_sections)}
  </div>
  <script>
    if (window.Plotly && window.Plotly.Plots) {{
      window.addEventListener("beforeprint", function () {{
        document.querySelectorAll(".plotly-graph-div").forEach(function (el) {{
          try {{ window.Plotly.Plots.resize(el); }} catch (e) {{}}
        }});
      }});
    }}
  </script>
</body>
</html>"""

    total_visuals = sum(len(p.visuals) for p in rendered_pages)
    logger.info(
        f"Exported faithful HTML report for '{spec.report_id}' "
        f"({len(rendered_pages)} page(s), {total_visuals} visual(s), theme={theme.theme_id})"
    )
    return document.encode("utf-8")


def _build_pdf_header_footer(snapshot: ReportSnapshot) -> tuple[str, str]:
    """Return Playwright header and footer HTML templates for A4 landscape PDFs."""
    title = html.escape(snapshot.spec.title)
    dataset = html.escape(snapshot.dataset_name)
    flt = html.escape(snapshot.filter_summary)
    ts = html.escape(snapshot.generated_at)
    header_html = (
        '<div style="width:100%;font-size:8px;color:#475569;padding:0 10mm;'
        'display:flex;justify-content:space-between;font-family:sans-serif;">'
        f"<span><strong>{title}</strong> &middot; Source: {dataset}</span>"
        f"<span>Filters: {flt}</span>"
        "</div>"
    )
    footer_html = (
        '<div style="width:100%;font-size:8px;color:#475569;padding:0 10mm;'
        'display:flex;justify-content:space-between;font-family:sans-serif;">'
        f"<span>Generated: {ts}</span>"
        '<span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>'
        "</div>"
    )
    return header_html, footer_html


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

    header_tpl, footer_tpl = _build_pdf_header_footer(snapshot)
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
                        page = browser.new_page(viewport={"width": 1122, "height": 794})
                        page.set_content(html_text, wait_until="load")
                        page.evaluate(
                            "() => { if (window.Plotly && window.Plotly.Plots) {"
                            "document.querySelectorAll('.plotly-graph-div').forEach(el => "
                            "window.Plotly.Plots.resize(el)); } }"
                        )
                        pdf_bytes = page.pdf(
                            format="A4",
                            landscape=True,
                            print_background=True,
                            display_header_footer=True,
                            header_template=header_tpl,
                            footer_template=footer_tpl,
                            margin={
                                "top": "14mm",
                                "bottom": "14mm",
                                "left": "10mm",
                                "right": "10mm",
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
