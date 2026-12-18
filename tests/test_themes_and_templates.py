"""Tests for the JSON-driven Theme & Template system and Sidebar Appearance panel."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from datavora.profiling import profile_dataframe
from datavora.report import (
    SUPPORTED_TEMPLATE_IDS,
    SUPPORTED_THEME_IDS,
    FilterState,
    GlobalFilterSpec,
    VisualPosition,
    VisualSpec,
    apply_template,
    get_dashboard_theme,
    list_templates,
    list_themes,
    recommend_charts,
    render_dashboard,
    validate_dashboard_spec,
)


def _sales_df() -> pd.DataFrame:
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Software", "Services"]
    rows = []
    for idx in range(36):
        rows.append(
            {
                "order_id": f"ORD-{idx:04d}",
                "order_date": f"2026-{(idx % 12) + 1:02d}-{(idx % 25) + 1:02d}",
                "region": regions[idx % len(regions)],
                "category": categories[idx % len(categories)],
                "revenue": float(250 + idx * 45),
                "profit": float(60 + idx * 14),
                "units": int(2 + (idx % 10)),
            }
        )
    return pd.DataFrame(rows)


def _hr_df() -> pd.DataFrame:
    depts = ["Engineering", "Sales", "Marketing", "Finance"]
    levels = ["Junior", "Mid", "Senior", "Lead"]
    rows = []
    for idx in range(30):
        rows.append(
            {
                "employee_id": f"EMP-{idx:04d}",
                "hire_date": f"202{idx % 5}-{(idx % 12) + 1:02d}-15",
                "department": depts[idx % len(depts)],
                "level": levels[idx % len(levels)],
                "salary": float(70_000 + (idx % 8) * 8_500),
                "tenure_years": float(1 + (idx % 9)),
                "performance_score": round(3.1 + (idx % 5) * 0.4, 2),
            }
        )
    return pd.DataFrame(rows)


def _web_df() -> pd.DataFrame:
    channels = ["Organic", "Paid Search", "Social", "Direct", "Referral"]
    devices = ["Desktop", "Mobile", "Tablet"]
    rows = []
    for idx in range(28):
        rows.append(
            {
                "session_id": f"SES-{idx:05d}",
                "event_date": f"2026-04-{(idx % 28) + 1:02d}",
                "channel": channels[idx % len(channels)],
                "device": devices[idx % len(devices)],
                "sessions": int(120 + idx * 20),
                "conversions": int(5 + (idx % 14)),
                "bounce_rate": round(24.0 + (idx % 30), 2),
            }
        )
    return pd.DataFrame(rows)


def test_all_8_themes_load_with_required_properties() -> None:
    expected = {
        "powerbi_classic",
        "corporate_blue",
        "dark_mode",
        "pastel",
        "high_contrast",
        "minimal_mono",
        "sunset",
        "forest",
    }
    assert set(SUPPORTED_THEME_IDS) == expected
    themes = list_themes()
    assert len(themes) == 8

    for theme in themes:
        assert 8 <= len(theme.color_palette) <= 10
        assert theme.background.startswith("#")
        assert theme.card_background.startswith("#")
        assert theme.font_family
        assert {"title", "subtitle", "card_title", "body", "kpi_value"}.issubset(
            theme.font_sizes.keys()
        )
        assert isinstance(theme.title_style, dict) and len(theme.title_style) >= 1
        assert theme.border_radius
        assert theme.shadow
        assert isinstance(theme.gridline_style, dict) and "showgrid" in theme.gridline_style
        assert theme.plotly_template in {"plotly_white", "plotly_dark", "simple_white"}

    # Legacy aliases still resolve cleanly
    assert get_dashboard_theme("clean_light").theme_id == "powerbi_classic"
    assert get_dashboard_theme("corporate_slate").theme_id == "corporate_blue"
    assert get_dashboard_theme("emerald_modern").theme_id == "forest"


def test_all_8_templates_load_cleanly() -> None:
    expected = {
        "executive_summary",
        "sales_performance",
        "financial_overview",
        "operations_quality",
        "marketing_funnel",
        "hr_analytics",
        "minimal_one_page",
        "exploratory",
    }
    assert set(SUPPORTED_TEMPLATE_IDS) == expected
    templates = list_templates()
    assert len(templates) == 8
    for tpl in templates:
        assert tpl.pages
        assert tpl.preview_layout
        assert any(p.slots for p in tpl.pages)


@pytest.mark.parametrize("template_id", SUPPORTED_TEMPLATE_IDS)
@pytest.mark.parametrize(
    ("dataset_name", "builder"),
    [
        ("sales", _sales_df),
        ("hr", _hr_df),
        ("web_analytics", _web_df),
    ],
)
def test_every_template_works_across_three_datasets(
    template_id: str,
    dataset_name: str,
    builder,
) -> None:
    df = builder()
    profile = profile_dataframe(df, dataset_name=dataset_name)
    recs = recommend_charts(profile)

    spec = apply_template(template_id, profile, recs, theme_id="corporate_blue")
    validated = validate_dashboard_spec(spec, {"main": df})

    assert validated.template_id == template_id
    assert len(validated.visuals) >= 2
    assert validated.pages

    rendered = render_dashboard(validated, {"main": df})
    assert len(rendered) == len(validated.visuals)
    assert all(isinstance(rv.figure, go.Figure) for rv in rendered)


def test_theme_density_font_and_custom_palette_apply_to_figures() -> None:
    df = _sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    spec = apply_template("executive_summary", profile, theme_id="dark_mode")
    custom_colors = ["#111111", "#222222", "#333333", "#444444"]
    styled_spec = spec.model_copy(
        update={
            "font_family": "Georgia, serif",
            "density": "compact",
            "custom_palette": custom_colors,
        }
    )

    rendered = render_dashboard(styled_spec, {"main": df})
    first_fig = next(
        rv.figure for rv in rendered if rv.spec.chart_type not in {"card", "kpi_card", "table"}
    )
    assert first_fig.layout.font.family == "Georgia, serif"
    assert tuple(first_fig.layout.colorway[:4]) == tuple(custom_colors)
    assert first_fig.layout.margin.l <= 36


def test_switching_template_preserves_custom_visuals_filters_and_appearance() -> None:
    df = _sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    initial = apply_template("executive_summary", profile, theme_id="sunset")

    custom_vis = VisualSpec(
        visual_id="custom_user_scatter",
        title="Custom Revenue vs Profit",
        chart_type="scatter",
        query_id="main",
        x_column="revenue",
        y_columns=["profit"],
        aggregation="none",
        position=VisualPosition(row=3, col=0, width=6, height=4),
    )
    edited = initial.model_copy(
        update={
            "font_family": "Inter, Segoe UI, sans-serif",
            "density": "compact",
            "custom_palette": ["#AA0000", "#00AA00", "#0000AA"],
            "global_filters": [
                GlobalFilterSpec(column="region", label="Region", filter_type="multiselect")
            ],
            "visuals": [*initial.visuals, custom_vis],
        }
    )

    switched = apply_template("sales_performance", profile, current_spec=edited)
    validated = validate_dashboard_spec(switched, {"main": df})

    assert validated.template_id == "sales_performance"
    assert validated.theme_id == "sunset"
    assert validated.font_family == "Inter, Segoe UI, sans-serif"
    assert validated.density == "compact"
    assert validated.custom_palette == ["#AA0000", "#00AA00", "#0000AA"]
    assert len(validated.global_filters) == 1
    assert any(v.visual_id == "custom_user_scatter" for v in validated.visuals)


def test_ui_appearance_sidebar_switches_theme_and_template_preserving_filters() -> None:
    df = _sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    spec = apply_template("executive_summary", profile, theme_id="powerbi_classic")
    active_filter = FilterState(search_query="North")

    at = AppTest.from_string(
        """
from datavora.ui.state import init_session_state
from datavora.ui.pages.dashboard import render_dashboard_page

init_session_state()
render_dashboard_page()
        """,
        default_timeout=30,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_filter_state"] = active_filter
    at.session_state["dashboard_query_data"] = {"main": df}
    at.run()
    assert not at.exception

    # Switch theme in Sidebar Appearance
    theme_select = next(s for s in at.selectbox if s.key == "dash_theme_select")
    theme_select.set_value("dark_mode").run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].theme_id == "dark_mode"
    assert at.session_state["dashboard_filter_state"].search_query == "North"

    # Switch template in Sidebar Appearance
    tpl_select = next(s for s in at.selectbox if s.key == "dash_template_select")
    tpl_select.set_value("sales_performance").run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].template_id == "sales_performance"
    assert at.session_state["dashboard_spec"].theme_id == "dark_mode"
    assert at.session_state["dashboard_filter_state"].search_query == "North"

    # Switch density to compact and font family
    density_radio = next(r for r in at.radio if r.key == "dash_density_radio")
    density_radio.set_value("compact").run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].density == "compact"

    font_select = next(s for s in at.selectbox if s.key == "dash_font_select")
    font_select.set_value("Georgia, serif").run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].font_family == "Georgia, serif"
    assert at.session_state["dashboard_filter_state"].search_query == "North"
