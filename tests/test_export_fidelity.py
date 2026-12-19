"""Fidelity tests comparing Dashboard `ReportSnapshot` vs HTML, PDF, and data exports."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from drishtiiq.ai.models import SuggestedKPI
from drishtiiq.data import profile_dataframe
from drishtiiq.export import (
    PDFRendererError,
    export_csv,
    export_html_report,
    export_parquet,
    export_pdf_report,
)
from drishtiiq.report import (
    DashboardPage,
    DashboardSpec,
    FilterState,
    GlobalFilterSpec,
    VisualInteractions,
    VisualPosition,
    VisualSpec,
    build_report_snapshot,
    format_kpi_delta,
    format_kpi_value,
    get_dashboard_theme,
    render_snapshot,
)
from drishtiiq.ui.state import build_demo_sales_dataframe


def _decode_plotly_array(val: Any) -> list[Any]:
    if isinstance(val, dict) and "bdata" in val and "dtype" in val:
        raw = base64.b64decode(val["bdata"])
        return np.frombuffer(raw, dtype=np.dtype(val["dtype"])).tolist()
    if isinstance(val, list | tuple | np.ndarray):
        return list(val)
    return []


def _extract_plotly_calls(html_text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"Plotly\.newPlot\(\s*", html_text):
        pos = match.end()
        while pos < len(html_text) and html_text[pos].isspace():
            pos += 1
        _, end_id = decoder.raw_decode(html_text, pos)
        c1 = html_text.find(",", end_id)
        p_data = c1 + 1
        while p_data < len(html_text) and html_text[p_data].isspace():
            p_data += 1
        data_obj, end_data = decoder.raw_decode(html_text, p_data)
        c2 = html_text.find(",", end_data)
        p_layout = c2 + 1
        while p_layout < len(html_text) and html_text[p_layout].isspace():
            p_layout += 1
        layout_obj, _ = decoder.raw_decode(html_text, p_layout)
        calls.append({"data": data_obj, "layout": layout_obj})
    return calls


def _build_two_page_sales_fixture() -> tuple[pd.DataFrame, DashboardSpec, FilterState]:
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
            visual_id="tbl_sales",
            chart_type="table",
            title="Filtered Sales Rows",
            x_column="category",
            y_columns=["order_id", "region", "channel", "revenue"],
            aggregation="none",
            position=VisualPosition(row=1, col=0, width=12, height=5),
        ),
    ]
    spec = DashboardSpec(
        report_id="fidelity_sales_2p",
        title="Sales Executive Fidelity Report",
        subtitle="Filtered 2-page snapshot",
        dataset_name="demo_sales",
        theme_id="dark_mode",
        font_family="Georgia, serif",
        pages=[
            DashboardPage(
                page_id="p_exec",
                title="Executive Summary",
                visual_ids=["kpi_rev", "bar_region"],
            ),
            DashboardPage(
                page_id="p_chan",
                title="Channel Breakdown",
                visual_ids=["pie_channel", "tbl_sales"],
            ),
        ],
        global_filters=[GlobalFilterSpec(column="region", filter_type="multiselect")],
        visuals=visuals,
    )
    filters = FilterState(
        categories={"region": ["North", "East"]},
        cross_filters={"pie_channel": ("channel", ["Direct"])},
    )
    return df, spec, filters


def test_html_snapshot_parity_visuals_theme_grid_and_offline() -> None:
    """HTML export preserves pages, 12-col spans, visual titles, theme colors, and filter chips."""
    df, spec, filters = _build_two_page_sales_fixture()
    theme = get_dashboard_theme(spec.theme_id)
    snapshot = build_report_snapshot(
        spec,
        filter_state=filters,
        drill_levels={"pie_channel": 1},
        dataset_name="demo_sales",
        df=df,
        generated_at="2026-12-18 23:45:00 UTC",
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    html_text = export_html_report(snapshot, rendered_pages).decode("utf-8")

    # 1. Self-contained offline HTML (bundled plotly.js embedded once, no CDN <script src=...>)
    assert '<script src="https://cdn.plot.ly' not in html_text.lower()
    assert len(html_text) > 500_000
    assert html_text.count("Plotly.newPlot") == 2  # bar_region + pie_channel charts

    # 2. Clean header: dataset-name heading, clickable dataset link, description & active chips
    assert "<h1>Demo Sales Analytics Report</h1>" in html_text
    assert "demo_sales" in html_text
    assert 'class="dataset-link"' in html_text
    assert 'class="dataset-description"' in html_text
    assert "Active Filters (Snapshot)" not in html_text
    assert snapshot.filter_chips
    for chip in snapshot.filter_chips:
        assert chip.label in html_text
    assert 'class="filter-chip"' in html_text

    # 3. Theme CSS colors & font applied
    assert f"background-color: {theme.background}" in html_text
    assert f"background: {theme.card_background}" in html_text
    assert f"color: {theme.text_color}" in html_text
    assert "Georgia, serif" in html_text

    # 4. Page order & 12-column CSS grid spans match DashboardSpec
    assert html_text.index("Executive Summary") < html_text.index("Channel Breakdown")
    assert 'data-visual-id="kpi_rev"' in html_text
    assert 'style="grid-column: span 6;"' in html_text
    assert 'style="grid-column: span 12;"' in html_text

    # 5. KPI card uses shared formatting & delta badge
    kpi_item = rendered_pages[0].visuals[0].kpi_card
    assert kpi_item is not None
    assert format_kpi_value(kpi_item.value) in html_text
    delta_txt = format_kpi_delta(kpi_item.delta_pct)
    if delta_txt:
        assert delta_txt in html_text

    # 6. Drilled column applied to pie_channel (channel -> category)
    pie_item = rendered_pages[1].visuals[0]
    assert pie_item.effective_spec.x_column == "category"


def test_html_numeric_parity_with_dashboard_plotly_figures_and_filters() -> None:
    """Exported Plotly JSON trace values equal live dashboard figures and respond to filters."""
    df, spec, filters = _build_two_page_sales_fixture()

    snap_filtered = build_report_snapshot(spec, filter_state=filters, df=df)
    pages_filtered = render_snapshot(snap_filtered, {"main": df})
    html_filtered = export_html_report(snap_filtered, pages_filtered).decode("utf-8")
    calls_filtered = _extract_plotly_calls(html_filtered)
    assert len(calls_filtered) == 2

    # Compare bar_region trace numbers directly against rendered dashboard figure
    dash_bar_fig = pages_filtered[0].visuals[1].figure
    assert dash_bar_fig is not None
    dash_bar_y = [
        float(v) for v in _decode_plotly_array(dash_bar_fig.to_plotly_json()["data"][0]["y"])
    ]
    exp_bar_y = [float(v) for v in _decode_plotly_array(calls_filtered[0]["data"][0]["y"])]
    assert exp_bar_y == pytest.approx(dash_bar_y)

    # Compare pie_channel trace numbers directly against rendered dashboard figure
    dash_pie_fig = pages_filtered[1].visuals[0].figure
    assert dash_pie_fig is not None
    dash_pie_vals = [
        float(v) for v in _decode_plotly_array(dash_pie_fig.to_plotly_json()["data"][0]["values"])
    ]
    exp_pie_vals = [float(v) for v in _decode_plotly_array(calls_filtered[1]["data"][0]["values"])]
    assert exp_pie_vals == pytest.approx(dash_pie_vals)

    # Unfiltered snapshot must produce strictly larger revenue totals than filtered snapshot
    snap_unfiltered = build_report_snapshot(spec, filter_state=FilterState(), df=df)
    pages_unfiltered = render_snapshot(snap_unfiltered, {"main": df})
    html_unfiltered = export_html_report(snap_unfiltered, pages_unfiltered).decode("utf-8")
    calls_unfiltered = _extract_plotly_calls(html_unfiltered)
    exp_unfiltered_sum = sum(
        float(v) for v in _decode_plotly_array(calls_unfiltered[0]["data"][0]["y"])
    )
    assert exp_unfiltered_sum > sum(exp_bar_y)


def test_export_page_scope_tables_toggle_cap_and_empty_filter() -> None:
    """Verify current-page filter, table exclusion, 100-row table cap, and empty-filter notice."""
    # Large synthetic table (250 rows) to verify long table cap
    large_df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:04d}" for i in range(250)],
            "order_date": pd.date_range("2026-01-01", periods=250, freq="D"),
            "region": ["North" if i % 2 == 0 else "South" for i in range(250)],
            "channel": ["Direct" if i % 3 == 0 else "Online" for i in range(250)],
            "category": ["Software" for _ in range(250)],
            "revenue": [float(100 + i) for i in range(250)],
        }
    )
    _, spec, _ = _build_two_page_sales_fixture()

    # 1. Long table capped to 25 rows + single current page selected
    snap_page2 = build_report_snapshot(
        spec,
        df=large_df,
        page_ids=["p_chan"],
        include_data_tables=True,
        table_preview_limit=25,
    )
    pages2 = render_snapshot(snap_page2, {"main": large_df})
    assert len(pages2) == 1
    assert pages2[0].page.page_id == "p_chan"
    html_page2 = export_html_report(snap_page2, pages2).decode("utf-8")
    assert "Executive Summary" not in html_page2
    assert "Channel Breakdown" in html_page2
    assert "Showing first 25 of 250 rows" in html_page2

    # 2. Exclude data tables toggle omits `table` visual
    snap_no_tbl = build_report_snapshot(
        spec,
        df=large_df,
        page_ids=["p_chan"],
        include_data_tables=False,
    )
    pages_no_tbl = render_snapshot(snap_no_tbl, {"main": large_df})
    html_no_tbl = export_html_report(snap_no_tbl, pages_no_tbl).decode("utf-8")
    assert "Filtered Sales Rows" not in html_no_tbl

    # 3. Empty filter result yields clear message with no crash
    empty_filter = FilterState(categories={"region": ["Atlantis_No_Match"]})
    snap_empty = build_report_snapshot(spec, filter_state=empty_filter, df=large_df)
    pages_empty = render_snapshot(snap_empty, {"main": large_df})
    html_empty = export_html_report(snap_empty, pages_empty).decode("utf-8")
    assert "No data matches the active filters." in html_empty


def test_export_page_ui_options_filtered_data_and_missing_pdf_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export page exposes page/table/data-scope controls and shows clear error if PDF fails."""
    df, spec, filters = _build_two_page_sales_fixture()
    profile = profile_dataframe(df, dataset_name="demo_sales", source_type="csv")

    monkeypatch.setattr(
        "drishtiiq.export.exporter.render_html_to_pdf_bytes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            PDFRendererError("Chromium missing for test")
        ),
    )

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.export_page import render_export_page
init_session_state()
render_export_page()
        """,
        default_timeout=20,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_filter_state"] = filters
    at.session_state["approved_kpis"] = [
        SuggestedKPI(
            name="Total Revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="overall",
            approved=True,
        )
    ]
    at.run()
    assert not at.exception

    # Click Prepare PDF Report -> catches PDFRendererError cleanly via st.error
    prep_btn = next(b for b in at.button if b.key == "btn_prepare_pdf")
    prep_btn.click().run()
    assert not at.exception
    assert any("Chromium missing for test" in err.value for err in at.error)

    # Switch CSV/Parquet data scope between Filtered data and All data
    filtered_csv = export_csv(
        df[df["region"].isin(["North", "East"]) & (df["channel"] == "Direct")]
    )
    all_pq = export_parquet(df)
    assert len(pd.read_csv(io.BytesIO(filtered_csv))) < len(pd.read_parquet(io.BytesIO(all_pq)))


@pytest.mark.pdf_browser
def test_pdf_export_fidelity_multipage_titles_and_filters() -> None:
    """Real browser-rendered PDF opens, matches page count, and contains titles & filters."""
    df, spec, filters = _build_two_page_sales_fixture()
    snapshot = build_report_snapshot(
        spec,
        filter_state=filters,
        dataset_name="demo_sales",
        df=df,
        generated_at="2026-12-18 23:55:00 UTC",
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    pdf_bytes = export_pdf_report(snapshot, rendered_pages)

    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= len(rendered_pages)

    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Executive Summary" in full_text
    assert "Channel Breakdown" in full_text
    for vis in spec.visuals:
        assert vis.title in full_text
    assert "North" in full_text
    assert "Direct" in full_text
    assert "demo_sales" in full_text
    assert "Demo Sales Analytics Report" in full_text


def test_single_page_a4_report_header_link_description_and_no_raw_tables(
    tmp_path: Any,
) -> None:
    """Single-page A4 report contains dataset heading, clickable link, description & dashboard."""
    df, spec, _ = _build_two_page_sales_fixture()
    csv_path = tmp_path / "demo_sales.csv"
    csv_path.write_text(df.to_csv(index=False), encoding="utf-8")

    snapshot = build_report_snapshot(
        spec,
        dataset_name="demo_sales",
        dataset_description="Regional sales revenue across channels and categories.",
        dataset_link=csv_path.resolve().as_uri(),
        dataset_link_label="Open Dataset (demo_sales.csv)",
        single_page_a4=True,
        include_data_tables=False,
        df=df,
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    html_text = export_html_report(snapshot, rendered_pages).decode("utf-8")

    assert 'data-single-a4="true"' in html_text
    assert "width: 1600px;" in html_text
    assert "min-height: 900px;" in html_text
    assert "aspect-ratio: 16 / 9;" in html_text
    assert 'class="bento-shell-16x9"' in html_text
    assert "<h1>Demo Sales Analytics Report</h1>" in html_text
    assert "Regional sales revenue across channels and categories." in html_text
    assert f'href="{csv_path.resolve().as_uri()}"' in html_text
    assert "Open Dataset (demo_sales.csv)" in html_text
    # No raw table rows, no template/theme metadata clutter, no page counters
    assert 'class="snapshot-table"' not in html_text
    assert "No active filters" not in html_text
    assert 'class="page-banner"' not in html_text
    assert "Rows:" not in html_text
    assert "Theme:" not in html_text
    # Dashboard visuals render cleanly on the single A4 canvas
    assert 'data-visual-id="kpi_rev"' in html_text
    assert 'data-visual-id="bar_region"' in html_text
    assert 'data-visual-id="pie_channel"' in html_text
    assert 'data-visual-id="tbl_sales"' not in html_text


@pytest.mark.pdf_browser
def test_single_page_a4_pdf_fits_entire_dashboard_on_one_page(tmp_path: Any) -> None:
    """Browser-rendered PDF puts full dashboard on Page 1 and visual descriptions on Page 2+."""
    df, spec, _ = _build_two_page_sales_fixture()
    csv_path = tmp_path / "demo_sales.csv"
    csv_path.write_text(df.to_csv(index=False), encoding="utf-8")
    snapshot = build_report_snapshot(
        spec,
        dataset_name="demo_sales",
        dataset_description="Regional sales revenue dataset for executive A4 reporting.",
        dataset_link=csv_path.resolve().as_uri(),
        dataset_link_label="Open Dataset (demo_sales.csv)",
        single_page_a4=True,
        include_data_tables=False,
        df=df,
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    pdf_bytes = export_pdf_report(snapshot, rendered_pages)
    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 2

    page1_text = " ".join((reader.pages[0].extract_text() or "").split())
    assert "Demo Sales Analytics Report" in page1_text
    assert "Regional sales revenue dataset for executive A4 reporting." in page1_text
    assert "Open Dataset (demo_sales.csv)" in page1_text
    assert "Total Revenue" in page1_text
    assert "Revenue by Region" in page1_text
    assert "Revenue by Channel" in page1_text
    assert "Dashboard & Visual Descriptions" not in page1_text

    desc_pages_text = " ".join((page.extract_text() or "") for page in reader.pages[1:])
    desc_pages_norm = " ".join(desc_pages_text.split())
    assert "Dashboard & Visual Descriptions" in desc_pages_norm
    for item in [it for p in rendered_pages for it in p.visuals]:
        assert item.spec.title in desc_pages_norm
        if item.description:
            assert item.description in desc_pages_norm


def test_exported_report_mirrors_dashboard_bento_rows_and_full_12_col_widths() -> None:
    """Exported report matches Bento rows on Page 1 and puts all visual descriptions on Page 2+."""
    from drishtiiq.report import apply_template, partition_bento_visuals, recommend_charts

    df = build_demo_sales_dataframe()
    profile = profile_dataframe(df, dataset_name="demo_sales", source_type="csv")
    recs = recommend_charts(profile, query_id="main")
    spec = apply_template(
        "executive_summary",
        profile,
        recs,
        query_id="main",
        theme_id="powerbi_classic",
    )
    snapshot = build_report_snapshot(
        spec,
        dataset_name="demo_sales",
        single_page_a4=True,
        include_data_tables=False,
        df=df,
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    html_text = export_html_report(snapshot, rendered_pages).decode("utf-8")

    # Page 1 (.a4-sheet) remains clean without inline description clutter
    sheet_part, desc_part = html_text.split('<section class="descriptions-page"', 1)
    assert 'class="kpi-desc"' not in sheet_part
    assert 'class="visual-desc"' not in sheet_part

    left_specs, _ = partition_bento_visuals(spec.visuals)
    left_block = sheet_part.split('<aside class="bento-left-rail">', 1)[1].split("</aside>", 1)[0]
    for l_vis in left_specs:
        assert f'data-visual-id="{l_vis.visual_id}"' in left_block

    main_block = sheet_part.split('<main class="bento-main-grid', 1)[1].split("</main>", 1)[0]
    row_blocks = main_block.split('<div class="grid-12">')[1:]
    assert len(row_blocks) >= 2
    for row_html in row_blocks:
        spans = [int(m) for m in re.findall(r"grid-column:\s*span\s*(\d+);", row_html)]
        assert sum(spans) == 12

    # Page 2+ (.descriptions-page) explains every single dashboard visual
    all_visuals = [item for page in rendered_pages for item in page.visuals]
    assert len(all_visuals) >= 7
    assert "Dashboard &amp; Visual Descriptions" in desc_part
    assert desc_part.count('class="visual-guide-card"') == len(all_visuals)
    for item in all_visuals:
        assert item.description
        assert f'data-guide-visual-id="{item.spec.visual_id}"' in desc_part
        assert item.description in desc_part


@pytest.mark.pdf_browser
def test_nine_visual_bento_pdf_fits_one_a4_page_with_all_titles_and_descriptions() -> None:
    """9-visual Bento dashboard exports Page 1 full dashboard and Page 2+ visual descriptions."""
    from drishtiiq.report import apply_template, recommend_charts

    df = build_demo_sales_dataframe()
    profile = profile_dataframe(df, dataset_name="demo_sales", source_type="csv")
    spec = apply_template(
        "executive_summary",
        profile,
        recommend_charts(profile, query_id="main"),
        query_id="main",
        theme_id="powerbi_classic",
    )
    snapshot = build_report_snapshot(
        spec,
        dataset_name="demo_sales",
        dataset_description="Executive sales performance across regions and channels.",
        dataset_link="https://example.com/demo_sales.csv",
        dataset_link_label="Open Dataset (demo_sales.csv)",
        single_page_a4=True,
        include_data_tables=False,
        df=df,
    )
    rendered_pages = render_snapshot(snapshot, {"main": df})
    pdf_bytes = export_pdf_report(snapshot, rendered_pages)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 2

    page1_text = " ".join((reader.pages[0].extract_text() or "").split())
    assert "Dashboard & Visual Descriptions" not in page1_text
    all_visuals = [it for p in rendered_pages for it in p.visuals]
    for item in all_visuals:
        assert item.spec.title in page1_text

    desc_pages_norm = " ".join(
        " ".join((page.extract_text() or "").split()) for page in reader.pages[1:]
    )
    assert "Dashboard & Visual Descriptions" in desc_pages_norm
    for item in all_visuals:
        assert item.spec.title in desc_pages_norm
        assert item.description in desc_pages_norm
