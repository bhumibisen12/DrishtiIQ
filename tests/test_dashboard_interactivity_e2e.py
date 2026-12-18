"""End-to-end tests for shared filter state, cross-filtering, Copilot, and DashboardSpec."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
from streamlit.testing.v1 import AppTest

from drishtiiq.data import profile_dataframe
from drishtiiq.report import (
    DashboardSpec,
    FilterChip,
    FilterState,
    GlobalFilterSpec,
    ReportPage,
    VisualInteractions,
    VisualPosition,
    VisualSpec,
    apply_filter_state,
    build_filtered_duckdb_sql,
)


def _sales_df() -> pd.DataFrame:
    rows = []
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Software"]
    for idx in range(16):
        region = regions[idx % 4]
        cat = categories[idx % 2]
        month = (idx % 4) + 1
        rows.append(
            {
                "order_id": f"ORD-{idx:03d}",
                "order_date": f"2026-{month:02d}-{(idx % 20) + 1:02d}",
                "region": region,
                "category": cat,
                "revenue": float(100 * (idx + 1)),
                "units": int(idx + 1),
            }
        )
    return pd.DataFrame(rows)


def _interactive_spec() -> DashboardSpec:
    visuals = [
        VisualSpec(
            visual_id="kpi_rev",
            title="Total Revenue",
            chart_type="card",
            query_id="main",
            y_columns=["revenue"],
            aggregation="sum",
            size="sm",
            layout_width="third",
            position=VisualPosition(row=0, col=0, width=4, height=2),
        ),
        VisualSpec(
            visual_id="trend_month",
            title="Monthly Revenue",
            chart_type="line",
            query_id="main",
            x_column="order_date",
            y_columns=["revenue"],
            aggregation="sum",
            date_grain="month",
            sort="asc",
            interactions=VisualInteractions(cross_filter=True),
            size="md",
            layout_width="half",
            position=VisualPosition(row=1, col=0, width=6, height=4),
        ),
        VisualSpec(
            visual_id="bar_region",
            title="Revenue by Region",
            chart_type="bar",
            query_id="main",
            x_column="region",
            y_columns=["revenue"],
            aggregation="sum",
            sort="desc",
            interactions=VisualInteractions(cross_filter=True),
            size="md",
            layout_width="half",
            position=VisualPosition(row=1, col=6, width=6, height=4),
        ),
        VisualSpec(
            visual_id="pie_cat",
            title="Revenue by Category",
            chart_type="pie",
            query_id="main",
            x_column="category",
            y_columns=["revenue"],
            aggregation="sum",
            interactions=VisualInteractions(cross_filter=True),
            size="md",
            layout_width="half",
            position=VisualPosition(row=2, col=0, width=6, height=4),
        ),
    ]
    return DashboardSpec(
        report_id="dash_interactivity",
        title="Sales Interactive Audit",
        theme_id="powerbi_classic",
        template_id="executive_summary",
        global_filters=[
            GlobalFilterSpec(column="order_date", filter_type="date_range"),
            GlobalFilterSpec(column="region", filter_type="multiselect"),
            GlobalFilterSpec(column="category", filter_type="multiselect"),
        ],
        pages=[
            ReportPage(
                page_id="overview",
                title="Overview",
                visual_ids=[v.visual_id for v in visuals],
            )
        ],
        visuals=visuals,
    )


def _metric_float(at: AppTest, idx: int = 0) -> float:
    raw = str(at.metric[idx].value).replace(",", "").strip()
    return float(raw)


def test_period_cross_filter_matches_in_pandas_and_duckdb() -> None:
    df = _sales_df()
    state = FilterState(cross_filters={"trend_month": ("order_date", ["2026-01"])})

    # Sibling visuals (e.g. kpi_rev) get January 2026 rows only; source trend_month stays unfiltered
    sibling_pd = apply_filter_state(df, state, exclude_source_visual_id="kpi_rev")
    source_pd = apply_filter_state(df, state, exclude_source_visual_id="trend_month")
    assert len(sibling_pd) == 4
    assert sibling_pd["order_date"].str.startswith("2026-01").all()
    assert len(source_pd) == len(df)

    # Identical result through validated DuckDB SQL
    sql = build_filtered_duckdb_sql(
        "sales",
        list(df.columns),
        state,
        exclude_source_visual_id="kpi_rev",
    )
    conn = duckdb.connect(":memory:")
    try:
        conn.register("sales", df)
        sibling_duck = conn.execute(sql).fetchdf()
    finally:
        conn.close()
    assert len(sibling_duck) == 4
    assert float(sibling_duck["revenue"].sum()) == float(sibling_pd["revenue"].sum())


def test_slicers_cross_filters_and_copilot_stay_synchronized_in_ui() -> None:
    df = _sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    spec = _interactive_spec()
    full_rev = float(df["revenue"].sum())
    north_rev = float(df.loc[df["region"] == "North", "revenue"].sum())
    sw_rev = float(df.loc[df["category"] == "Software", "revenue"].sum())

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.dashboard import render_dashboard_page

init_session_state()
render_dashboard_page()
        """,
        default_timeout=30,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_query_data"] = {"main": df}
    at.run()
    assert not at.exception
    assert _metric_float(at) == full_rev

    # 1. Global multiselect slicer updates KPI and all visuals
    reg_slicer = next(m for m in at.multiselect if m.key == "slicer_cat_region")
    reg_slicer.set_value(["North"]).run()
    assert not at.exception
    assert _metric_float(at) == north_rev

    # Clear all resets slicer & KPI metric cleanly
    next(b for b in at.button if b.key == "btn_clear_all_filters").click().run()
    assert not at.exception
    assert _metric_float(at) == full_rev

    # 2. Numeric slicer updates KPI metric
    num_slicer = next(s for s in at.slider if s.key == "slicer_num_revenue")
    num_slicer.set_value((1000.0, 1600.0)).run()
    assert not at.exception
    assert _metric_float(at) == float(
        df.loc[(df["revenue"] >= 1000.0) & (df["revenue"] <= 1600.0), "revenue"].sum()
    )
    next(b for b in at.button if b.key == "btn_clear_all_filters").click().run()
    assert not at.exception

    # 3. Copilot filter command syncs slicer & updates KPI metric (does not get overwritten!)
    next(t for t in at.text_input if t.key == "copilot_prompt_input").set_value(
        "Filter category to software"
    )
    next(b for b in at.button if b.key == "copilot_send_btn").click().run()
    assert not at.exception
    assert _metric_float(at) == sw_rev

    # 4. Copilot out-of-range year filter ("Filter to 2025 only") must not crash slider
    next(b for b in at.button if b.key == "copilot_chip_3").click().run()
    assert not at.exception
    assert _metric_float(at) == 0.0

    # 5. Copilot "Clear all filters" resets everything cleanly
    next(t for t in at.text_input if t.key == "copilot_prompt_input").set_value("Clear all filters")
    next(b for b in at.button if b.key == "copilot_send_btn").click().run()
    assert not at.exception
    assert _metric_float(at) == full_rev

    # 6. Copilot edits visual chart type & theme cleanly
    next(t for t in at.text_input if t.key == "copilot_prompt_input").set_value(
        "Change bar chart to donut"
    )
    next(b for b in at.button if b.key == "copilot_send_btn").click().run()
    assert not at.exception
    bar_vis = next(
        v for v in at.session_state["dashboard_spec"].visuals if v.visual_id == "bar_region"
    )
    assert bar_vis.chart_type == "donut"


def test_removing_cross_filter_chip_bumps_plot_generation() -> None:
    df = _sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    spec = _interactive_spec()
    north_rev = float(df.loc[df["region"] == "North", "revenue"].sum())
    full_rev = float(df["revenue"].sum())

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.dashboard import render_dashboard_page

init_session_state()
render_dashboard_page()
        """,
        default_timeout=30,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_query_data"] = {"main": df}
    at.session_state["dashboard_filter_state"] = FilterState(
        cross_filters={"bar_region": ("region", ["North"])}
    )
    at.run()
    assert not at.exception
    assert _metric_float(at) == north_rev

    chip_id = FilterChip(
        chip_id="xflt_bar_region",
        kind="cross_filter",
        key="bar_region",
        label="region (click): North",
    ).chip_id
    next(b for b in at.button if b.key == f"chip_rm_{chip_id}").click().run()
    assert not at.exception
    assert _metric_float(at) == full_rev
    assert at.session_state["dashboard_plot_gen"].get("bar_region", 0) >= 1


def test_no_charts_rendered_outside_dashboard_spec() -> None:
    ui_root = Path(__file__).resolve().parents[1] / "src" / "drishtiiq" / "ui"
    for py_file in ui_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        if "plotly_chart" in text:
            # Every UI file calling st.plotly_chart must derive figures from DashboardSpec
            assert "DashboardSpec" in text, f"{py_file} renders charts without DashboardSpec"
