"""Tests for the deterministic chart recommender and Visual Gallery across 3 domains."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from drishtiiq.data import profile_dataframe
from drishtiiq.report import (
    DashboardSpec,
    build_dashboard_from_recommendations,
    recommend_charts,
    render_visual,
    validate_dashboard_spec,
)
from drishtiiq.settings import get_settings


def _sales_dataset() -> pd.DataFrame:
    """Sample retail/sales dataset with dates, low/high-card categories, geo, and 3 measures."""
    countries = ["United States", "Canada", "Germany", "United Kingdom"]
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Software", "Services"]
    rows = []
    for idx in range(40):
        rows.append(
            {
                "order_id": f"ORD-{idx:04d}",
                "order_date": f"2026-{(idx % 12) + 1:02d}-{(idx % 25) + 1:02d}",
                "country": countries[idx % len(countries)],
                "region": regions[idx % len(regions)],
                "category": categories[idx % len(categories)],
                "sku": f"SKU-{idx % 22:03d}",  # 22 unique values (> 15)
                "revenue": float(200 + idx * 35),
                "units": int(2 + (idx % 12)),
                "profit": float(45 + idx * 11),
            }
        )
    return pd.DataFrame(rows)


def _hr_dataset() -> pd.DataFrame:
    """Sample HR dataset with IDs, constant column, hire_date, departments, and measures."""
    departments = ["Engineering", "Sales", "Marketing", "Finance"]
    roles = ["Junior", "Senior", "Lead", "Manager"]
    rows = []
    for idx in range(32):
        rows.append(
            {
                "employee_id": f"EMP-{idx:04d}",
                "company_name": "DrishtiIQ Corp",  # constant column
                "hire_date": f"202{idx % 5}-{(idx % 12) + 1:02d}-15",
                "department": departments[idx % len(departments)],
                "role": roles[idx % len(roles)],
                "salary": float(65_000 + (idx % 8) * 9_500),
                "tenure_years": float(1 + (idx % 10)),
                "performance_score": float(3.0 + (idx % 5) * 0.45),
            }
        )
    return pd.DataFrame(rows)


def _web_analytics_dataset() -> pd.DataFrame:
    """Sample web analytics dataset with lat/lon coordinates, dates, channels, and metrics."""
    channels = ["Organic", "Paid Search", "Social", "Direct", "Referral"]
    devices = ["Desktop", "Mobile", "Tablet"]
    coords = [(37.77, -122.41), (40.71, -74.00), (51.50, -0.12), (48.85, 2.35)]
    rows = []
    for idx in range(30):
        lat, lon = coords[idx % len(coords)]
        rows.append(
            {
                "session_id": f"SES-{idx:05d}",
                "event_date": f"2026-03-{(idx % 28) + 1:02d}",
                "channel": channels[idx % len(channels)],
                "device": devices[idx % len(devices)],
                "lat": lat,
                "lon": lon,
                "sessions": int(100 + idx * 18),
                "conversions": int(4 + (idx % 15)),
                "bounce_rate": round(25.0 + (idx % 35), 2),
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("name", "builder", "id_col", "expect_map"),
    [
        ("sales", _sales_dataset, "order_id", True),
        ("hr", _hr_dataset, "employee_id", False),
        ("web_analytics", _web_analytics_dataset, "session_id", True),
    ],
)
def test_recommender_across_sales_hr_and_web_datasets(
    name: str,
    builder: object,
    id_col: str,
    expect_map: bool,
) -> None:
    """Recommender handles sales, HR, and web datasets, ranking 0-100 without IDs/constants."""
    df = builder()  # type: ignore[operator]
    profile = profile_dataframe(df, dataset_name=name, source_type="csv")
    recs = recommend_charts(profile, query_id="main")

    assert len(recs) >= 12
    scores = [r.score for r in recs]
    assert all(0 <= s <= 100 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert sum(1 for r in recs if r.selected_by_default) == 12

    chart_types = {r.visual.chart_type for r in recs}
    assert "card" in chart_types
    assert "line" in chart_types
    assert "correlation_heatmap" in chart_types
    assert "scatter" in chart_types
    assert "bubble" in chart_types
    assert "histogram" in chart_types
    assert "box" in chart_types
    assert ("map" in chart_types) is expect_map

    # Never use ID or constant columns on visual axes (except raw detail table)
    for rec in recs:
        vis = rec.visual
        if vis.chart_type != "table":
            assert vis.x_column != id_col
            assert id_col not in vis.y_columns
            assert vis.color_column != id_col
            assert vis.x_column != "company_name"
            assert vis.color_column != "company_name"
        if vis.chart_type in {"pie", "donut"} and vis.x_column:
            col_prof = next(c for c in profile.columns if c.name == vis.x_column)
            assert (col_prof.unique_count or 0) <= 15

        # Every recommended chart renders cleanly to a Plotly Figure
        fig = render_visual(vis, df)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    # Top-12 recommendations assemble into a valid DashboardSpec
    top_12_visuals = [r.visual for r in recs if r.selected_by_default]
    spec = build_dashboard_from_recommendations(top_12_visuals, profile)
    validated = validate_dashboard_spec(spec, {"main": df})
    assert isinstance(validated, DashboardSpec)
    assert len(validated.visuals) == 12


def test_sales_high_cardinality_and_web_day_grain_rules() -> None:
    """High-cardinality >15 uses Top-N+Other & Pareto; short web span selects day grain."""
    sales_df = _sales_dataset()
    sales_profile = profile_dataframe(sales_df, dataset_name="sales", source_type="csv")
    sales_recs = recommend_charts(sales_profile)

    topn_bars = [
        r.visual for r in sales_recs if r.visual.chart_type == "bar" and r.visual.x_column == "sku"
    ]
    assert len(topn_bars) == 1
    assert topn_bars[0].group_other is True
    assert topn_bars[0].top_n == 10
    rendered_topn = render_visual(topn_bars[0], sales_df)
    assert "Other" in list(rendered_topn.data[0].x)

    paretos = [r.visual for r in sales_recs if r.visual.chart_type == "pareto"]
    assert len(paretos) >= 1
    assert any(r.visual.date_grain == "month" for r in sales_recs if r.visual.chart_type == "line")

    web_df = _web_analytics_dataset()
    web_profile = profile_dataframe(web_df, dataset_name="web", source_type="csv")
    web_recs = recommend_charts(web_profile)
    web_lines = [r.visual for r in web_recs if r.visual.chart_type == "line"]
    assert any(v.date_grain == "day" for v in web_lines)


def test_visual_gallery_ui_adds_selected_and_autobuilds_dashboard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Post-upload Visual Gallery renders top-12 defaults and builds DashboardSpec."""
    monkeypatch.setenv("DRISHTIIQ_RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("DRISHTIIQ_CLEAN_DATA_DIR", str(tmp_path / "clean"))
    monkeypatch.setenv("DRISHTIIQ_ANALYTICS_DATA_DIR", str(tmp_path / "analytics"))
    monkeypatch.setenv("DRISHTIIQ_DASHBOARDS_DIR", str(tmp_path / "dashboards"))
    monkeypatch.setenv("DRISHTIIQ_DUCKDB_PATH", str(tmp_path / "drishtiiq.duckdb"))
    monkeypatch.setenv("DRISHTIIQ_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.delenv("DRISHTIIQ_LLM_API_KEY", raising=False)
    get_settings.cache_clear()

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.home_upload import render_home_page
init_session_state()
render_home_page()
        """,
        default_timeout=20,
    )
    at.run()
    next(b for b in at.button if b.key == "btn_home_demo").click().run()
    assert not at.exception

    gallery_checks = [c for c in at.checkbox if (c.key or "").startswith("gallery_chk_")]
    assert len(gallery_checks) >= 12
    assert sum(1 for c in gallery_checks if c.value) == 12

    next(b for b in at.button if b.key == "btn_gallery_auto_build").click().run()
    assert not at.exception
    assert at.session_state["dashboard_spec"] is not None
    assert len(at.session_state["dashboard_spec"].visuals) == 12


def test_analyst_kpi_naming_skips_index_and_builds_single_a4_dashboard_without_detail_table() -> (
    None
):
    """Dashboard builds 1 A4 page with analyst KPI names, no `column_0`, and no detail table."""
    df = pd.DataFrame(
        {
            "column_0": list(range(12)),
            "Brand": ["Dell", "Lenovo", "HP", "ASUS"] * 3,
            "Category": ["Gaming", "Ultrabook", "Business"] * 4,
            "Price": [55000.0, 49900.0, 62000.0, 48000.0] * 3,
            "Rating": [4.3, 4.5, 4.2, 4.6] * 3,
        }
    )
    profile = profile_dataframe(df, dataset_name="laptops_catalog", source_type="csv")
    recs = recommend_charts(profile, query_id="main")
    default_top = [r.visual for r in recs if r.selected_by_default]

    # Top-12 default recommendations exclude `column_0` and raw detail tables
    assert all(v.chart_type != "table" for v in default_top)
    assert all("column_0" not in v.y_columns for v in default_top)
    kpi_titles = [v.title for v in default_top if v.chart_type in {"card", "kpi_card"}]
    assert "Average Price" in kpi_titles
    assert "Average Rating" in kpi_titles

    # Dashboard page auto-build creates a compact single A4 page with zero raw tables
    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
        """,
        default_timeout=20,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.run()
    assert not at.exception

    spec: DashboardSpec = at.session_state["dashboard_spec"]
    assert len(spec.pages) == 1
    assert spec.density == "compact"
    assert spec.theme_id == "powerbi_classic"
    assert all(v.chart_type != "table" for v in spec.visuals)
    assert all("column_0" not in v.y_columns for v in spec.visuals)
    assert all(v.position.height <= 3 for v in spec.visuals)


def test_bento_executive_dashboard_has_top7_horizontal_area_and_scorecard() -> None:
    """Bento executive dashboard uses ocean-teal theme, Top-7 horizontal bar, area & scorecard."""
    from drishtiiq.report import render_visual

    brands = ["Dell", "Lenovo", "HP", "ASUS", "Apple", "Acer"]
    cats = ["Laptop", "Workstation", "Gaming"]
    df = pd.DataFrame(
        {
            "order_date": pd.date_range("2026-01-01", periods=36, freq="D"),
            "brand": [brands[i % len(brands)] for i in range(36)],
            "category": [cats[i % len(cats)] for i in range(36)],
            "revenue": [float(1200 + (i % 7) * 350) for i in range(36)],
            "units": [int(2 + (i % 5)) for i in range(36)],
        }
    )
    profile = profile_dataframe(df, dataset_name="sales_bento", source_type="csv")
    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
        """,
        default_timeout=20,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.run()
    assert not at.exception

    spec: DashboardSpec = at.session_state["dashboard_spec"]
    assert spec.theme_id == "powerbi_classic"
    assert len(spec.visuals) >= 7
    chart_types = {v.chart_type for v in spec.visuals}
    assert "area" in chart_types
    assert "multi_row_card" in chart_types

    top_bar = next(
        v
        for v in spec.visuals
        if v.chart_type == "bar" and v.top_n is not None and not v.group_other
    )
    bar_fig = render_visual(top_bar, df, theme_id=spec.theme_id, density=spec.density)
    assert bar_fig.data[0].orientation == "h"

    scorecard_vis = next(v for v in spec.visuals if v.chart_type == "multi_row_card" and v.x_column)
    sc_fig = render_visual(scorecard_vis, df, theme_id=spec.theme_id, density=spec.density)
    assert sc_fig.data[0].type == "table"
    assert "Total" in sc_fig.data[0].cells.values[0]
