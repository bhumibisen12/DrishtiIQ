"""Compare App Dashboard `ReportSnapshot` vs faithful HTML and PDF exports."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from drishtiiq.export import PDFRendererError, export_html_report, export_pdf_report  # noqa: E402
from drishtiiq.report import (  # noqa: E402
    DashboardPage,
    DashboardSpec,
    FilterState,
    GlobalFilterSpec,
    VisualInteractions,
    VisualPosition,
    VisualSpec,
    build_report_snapshot,
    get_dashboard_theme,
    render_snapshot,
)
from drishtiiq.ui.state import build_demo_sales_dataframe  # noqa: E402


def _build_repro_inputs() -> tuple[pd.DataFrame, DashboardSpec, FilterState]:
    """Build 2-page dark-mode sales dashboard with active slicer + cross-filter."""
    df = build_demo_sales_dataframe()
    visuals = [
        VisualSpec(
            visual_id="kpi_rev",
            chart_type="kpi_card",
            title="Total Revenue",
            y_columns=["revenue"],
            aggregation="sum",
            position=VisualPosition(row=0, col=0, width=6, height=2),
        ),
        VisualSpec(
            visual_id="bar_region",
            chart_type="bar",
            title="Revenue by Region",
            x_column="region",
            y_columns=["revenue"],
            aggregation="sum",
            sort="desc",
            position=VisualPosition(row=1, col=0, width=6, height=4),
        ),
        VisualSpec(
            visual_id="line_trend",
            chart_type="line",
            title="Monthly Revenue Trend",
            x_column="order_date",
            y_columns=["revenue"],
            aggregation="sum",
            date_grain="month",
            position=VisualPosition(row=2, col=0, width=12, height=4),
        ),
        VisualSpec(
            visual_id="pie_channel",
            chart_type="donut",
            title="Revenue by Channel",
            x_column="channel",
            y_columns=["revenue"],
            aggregation="sum",
            position=VisualPosition(row=0, col=0, width=6, height=4),
            interactions=VisualInteractions(drill_path=["channel", "category"]),
        ),
        VisualSpec(
            visual_id="tbl_detail",
            chart_type="table",
            title="Revenue Detail Table",
            x_column="category",
            y_columns=["order_id", "category", "revenue", "units"],
            aggregation="none",
            position=VisualPosition(row=1, col=0, width=12, height=5),
        ),
    ]

    spec = DashboardSpec(
        report_id="repro_sales_2p",
        title="Sales Export Fidelity Comparison",
        subtitle="2-page dark-mode dashboard with slicers & cross-filter",
        summary="Compares shared ReportSnapshot parity across Dashboard, HTML, and PDF.",
        dataset_name="demo_sales",
        theme_id="dark_mode",
        font_family="Georgia, serif",
        pages=[
            DashboardPage(
                page_id="p2_regional",
                title="Page 2 First: Regional & Channel",
                visual_ids=["pie_channel", "tbl_detail"],
            ),
            DashboardPage(
                page_id="p1_exec",
                title="Page 1 Second: Executive Overview",
                visual_ids=["kpi_rev", "bar_region", "line_trend"],
            ),
        ],
        global_filters=[
            GlobalFilterSpec(column="region", filter_type="multiselect", label="Region"),
        ],
        visuals=visuals,
    )

    filters = FilterState(
        categories={"region": ["North", "East"]},
        cross_filters={"pie_channel": ("channel", ["Direct"])},
    )
    return df, spec, filters


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _extract_plotly_calls_from_html(html_text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"Plotly\.newPlot\(\s*", html_text):
        pos = _skip_ws(html_text, match.end())
        try:
            _, end_id = decoder.raw_decode(html_text, pos)
            comma1 = html_text.find(",", end_id)
            pos_data = _skip_ws(html_text, comma1 + 1)
            data_obj, end_data = decoder.raw_decode(html_text, pos_data)
            comma2 = html_text.find(",", end_data)
            pos_layout = _skip_ws(html_text, comma2 + 1)
            layout_obj, _ = decoder.raw_decode(html_text, pos_layout)
            calls.append({"data": data_obj, "layout": layout_obj})
        except Exception:
            continue
    return calls


def _decode_plotly_array(val: Any) -> list[Any]:
    if isinstance(val, dict) and "bdata" in val and "dtype" in val:
        raw = base64.b64decode(val["bdata"])
        return np.frombuffer(raw, dtype=np.dtype(val["dtype"])).tolist()
    if isinstance(val, list | tuple | np.ndarray):
        return list(val)
    return []


def _summarize_trace_numbers(data: list[dict[str, Any]]) -> str:
    if not data:
        return "no traces"
    t0 = data[0]
    ttype = t0.get("type", "unknown")
    if ttype == "pie":
        labels = _decode_plotly_array(t0.get("labels", []))
        values = [float(v) for v in _decode_plotly_array(t0.get("values", []))]
        pairs = [(lbl, round(val, 2)) for lbl, val in zip(labels, values, strict=False)]
        return f"sum={sum(values):,.2f}; slices={pairs}"
    ys: list[float] = []
    for tr in data:
        for val in _decode_plotly_array(tr.get("y", [])):
            if isinstance(val, int | float):
                ys.append(float(val))
    return f"points={len(ys)}; sum={sum(ys):,.2f}"


def run_comparison() -> None:
    """Compare shared `ReportSnapshot` renders vs HTML & PDF outputs."""
    df, spec, filters = _build_repro_inputs()
    theme = get_dashboard_theme(spec.theme_id)
    snapshot = build_report_snapshot(spec, filter_state=filters, dataset_name="demo_sales", df=df)
    rendered_pages = render_snapshot(snapshot, {"main": df})

    html_text = export_html_report(snapshot, rendered_pages).decode("utf-8")
    html_calls = _extract_plotly_calls_from_html(html_text)
    html_chart_iter = iter(html_calls)

    pdf_summary = "skipped (browser unavailable in sandbox)"
    try:
        pdf_bytes = export_pdf_report(snapshot, rendered_pages)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pdf_summary = f"OK ({len(reader.pages)} PDF pages, {len(pdf_bytes)} bytes)"
    except PDFRendererError as exc:
        pdf_summary = f"unavailable: {exc}"

    print(f"Theme: {theme.theme_id} ({theme.background} / {theme.card_background})")
    print(f"Filters: {snapshot.filter_summary}")
    print(f"PDF Status: {pdf_summary}\n")
    print("| Page | Visual ID | Chart Type | Snapshot Numbers | HTML Export Numbers | Match |")
    print("| --- | --- | --- | --- | --- | --- |")

    for rpage in rendered_pages:
        for item in rpage.visuals:
            vid = item.spec.visual_id
            if item.kpi_card is not None:
                snap_val = f"{item.kpi_card.formatted_value} ({item.kpi_card.delta_display})"
                present = item.kpi_card.formatted_value in html_text
                print(
                    f"| {rpage.page.title} | `{vid}` | `kpi_card` | {snap_val} | "
                    f"HTML KPI card present={present} | {present} |"
                )
            elif item.table_df is not None:
                snap_val = f"rows={len(item.table_df)} of {item.total_rows}"
                cap = f"Showing first {len(item.table_df):,} of {item.total_rows:,} rows"
                present = cap in html_text
                print(
                    f"| {rpage.page.title} | `{vid}` | `table` | {snap_val} | "
                    f"Caption present={present} | {present} |"
                )
            elif item.figure is not None:
                dash_sum = _summarize_trace_numbers(item.figure.to_plotly_json()["data"])
                call = next(html_chart_iter, {"data": []})
                html_sum = _summarize_trace_numbers(call["data"])
                print(
                    f"| {rpage.page.title} | `{vid}` | `{item.spec.chart_type}` | "
                    f"{dash_sum} | {html_sum} | {dash_sum == html_sum} |"
                )


if __name__ == "__main__":
    run_comparison()
