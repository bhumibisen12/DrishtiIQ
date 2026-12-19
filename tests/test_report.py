"""Tests for DrishtiIQ's AI Report Designer, validation, fallback, and Plotly renderer."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from drishtiiq.ai import MockLLM
from drishtiiq.ai.models import SuggestedKPI
from drishtiiq.report import (
    ReportPage,
    ReportSpec,
    ReportValidationError,
    VisualSpec,
    build_fallback_report_spec,
    collect_report_validation_errors,
    design_report,
    enforce_layout_order,
    render_report,
    render_visual,
    validate_report_spec,
)


def _sample_sales_df() -> pd.DataFrame:
    """Create a realistic sales query DataFrame for report testing."""
    return pd.DataFrame(
        {
            "order_date": pd.to_datetime(
                ["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01"]
            ),
            "region": ["North", "South", "North", "South", "East", "West"],
            "channel": ["Web", "Direct", "Web", "Direct", "Web", "Partner"],
            "units": [10, 15, 20, 12, 18, 9],
            "revenue": [1000.0, 1500.0, 2200.0, 1300.0, 1950.0, 900.0],
        }
    )


def _high_cardinality_df(n_categories: int = 50) -> pd.DataFrame:
    """Create a DataFrame with `n_categories` unique categories."""
    return pd.DataFrame(
        {
            "sku": [f"SKU-{i:03d}" for i in range(n_categories)],
            "revenue": [float(100 + i) for i in range(n_categories)],
        }
    )


def test_validator_rejects_missing_fields_and_50_category_pie_chart() -> None:
    """Validator catches missing fields, bad scatter dtypes, and 50-category pie charts."""
    high_card_df = _high_cardinality_df(50)

    bad_pie_spec = ReportSpec(
        title="Bad Pie Report",
        visuals=[
            VisualSpec(
                visual_id="pie_50",
                title="Revenue by SKU",
                type="pie",
                query_id="sales",
                x="sku",
                y="revenue",
            )
        ],
    )
    errors = collect_report_validation_errors(bad_pie_spec, {"sales": high_card_df})
    assert any("50 categories" in err for err in errors)

    with pytest.raises(ReportValidationError, match="50 categories"):
        validate_report_spec(bad_pie_spec, {"sales": high_card_df})

    # Bounding pie with top_n <= 12 passes cleanly
    bounded_pie_spec = ReportSpec(
        title="Top 8 SKUs",
        visuals=[
            VisualSpec(
                visual_id="pie_8",
                title="Top 8 SKUs",
                type="pie",
                query_id="sales",
                x="sku",
                y="revenue",
                sort="desc",
                top_n=8,
            )
        ],
    )
    validated = validate_report_spec(bounded_pie_spec, {"sales": high_card_df})
    assert validated.visuals[0].top_n == 8

    # Missing field & unsuitable scatter axis type
    df = _sample_sales_df()
    bad_fields_spec = ReportSpec(
        title="Invalid Fields",
        filters=["nonexistent_filter"],
        pages=[ReportPage(page_id="p1", title="Main", visual_ids=["missing_vid"])],
        visuals=[
            VisualSpec(
                visual_id="v_scatter",
                title="Bad Scatter",
                type="scatter",
                query_id="sales",
                x="region",
                y="revenue",
            ),
            VisualSpec(
                visual_id="v_missing",
                title="Missing Col",
                type="bar",
                query_id="sales",
                x="ghost_col",
                y="revenue",
            ),
        ],
    )
    field_errors = collect_report_validation_errors(bad_fields_spec, {"sales": df})
    assert any("nonexistent_filter" in e for e in field_errors)
    assert any("missing_vid" in e for e in field_errors)
    assert any("must be numeric" in e for e in field_errors)
    assert any("ghost_col" in e for e in field_errors)


def test_layout_ordering_rule_cards_trend_breakdown_table() -> None:
    """Layout rule places KPI cards first, then trends, breakdowns, and detail table last."""
    visuals = [
        VisualSpec(visual_id="tbl", title="Details", type="table", y=["revenue"]),
        VisualSpec(visual_id="bar", title="By Region", type="bar", x="region", y="revenue"),
        VisualSpec(visual_id="trend", title="Trend", type="line", x="order_date", y="revenue"),
        VisualSpec(visual_id="kpi", title="Total Revenue", type="card", y="revenue"),
    ]
    ordered = enforce_layout_order(visuals)
    assert [v.visual_id for v in ordered] == ["kpi", "trend", "bar", "tbl"]


def test_design_report_falls_back_deterministically_when_ai_spec_is_invalid() -> None:
    """If the AI returns an invalid ReportSpec, design_report returns the fallback layout."""
    df = _sample_sales_df()
    kpis = [
        SuggestedKPI(
            name="total_revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="monthly",
        )
    ]

    invalid_ai_spec = ReportSpec(
        title="Broken AI Report",
        visuals=[
            VisualSpec(
                visual_id="bad_vis",
                title="Hallucinated Column",
                type="bar",
                query_id="main_query",
                x="nonexistent_column",
                y="revenue",
            )
        ],
    )
    mock_llm = MockLLM(responses=[invalid_ai_spec])

    report_spec, used_fallback = design_report(
        kpis=kpis,
        query_results={"main_query": df},
        user_goal="Analyze revenue by region and over time",
        dataset_name="sales",
        llm_client=mock_llm,
    )

    assert used_fallback is True
    assert report_spec.report_id == "rep_fallback"
    chart_types = [v.chart_type for v in report_spec.visuals]
    assert chart_types[0] == "card"
    assert "line" in chart_types
    assert chart_types[-1] == "table"
    assert len(report_spec.pages) == 1

    # Offline MockLLM demo mode produces a valid non-fallback ReportSpec
    demo_spec, demo_fallback = design_report(
        kpis=kpis,
        query_results={"main_query": df},
        user_goal="Executive sales dashboard",
        dataset_name="sales",
        llm_client=MockLLM(),
    )
    assert demo_fallback is False
    assert demo_spec.visuals[0].chart_type == "card"
    assert demo_spec.visuals[-1].chart_type == "table"


def test_plotly_renderer_renders_all_eight_visual_types() -> None:
    """Renderer converts card, line, bar, stacked_bar, pie, table, scatter, heatmap to Plotly."""
    df = _sample_sales_df()
    visuals = [
        VisualSpec(
            visual_id="v_card",
            title="Total Revenue",
            type="card",
            query_id="sales",
            y="revenue",
            aggregation="sum",
        ),
        VisualSpec(
            visual_id="v_line",
            title="Revenue Trend",
            type="line",
            query_id="sales",
            x="order_date",
            y="revenue",
            aggregation="sum",
            sort="asc",
        ),
        VisualSpec(
            visual_id="v_bar",
            title="Revenue by Region",
            type="bar",
            query_id="sales",
            x="region",
            y="revenue",
            aggregation="sum",
            sort="desc",
            top_n=3,
        ),
        VisualSpec(
            visual_id="v_stacked",
            title="Revenue by Region & Channel",
            type="stacked_bar",
            query_id="sales",
            x="region",
            y="revenue",
            group_by="channel",
            aggregation="sum",
        ),
        VisualSpec(
            visual_id="v_pie",
            title="Channel Share",
            type="pie",
            query_id="sales",
            x="channel",
            y="revenue",
            aggregation="sum",
        ),
        VisualSpec(
            visual_id="v_scatter",
            title="Units vs Revenue",
            type="scatter",
            query_id="sales",
            x="units",
            y="revenue",
            group_by="region",
        ),
        VisualSpec(
            visual_id="v_heatmap",
            title="Region x Channel Heatmap",
            type="heatmap",
            query_id="sales",
            x="region",
            y="revenue",
            group_by="channel",
            aggregation="sum",
        ),
        VisualSpec(
            visual_id="v_table",
            title="Sales Detail",
            type="table",
            query_id="sales",
            y=["order_date", "region", "revenue"],
            top_n=10,
        ),
    ]

    spec = validate_report_spec(
        ReportSpec(title="Full Gallery", visuals=visuals),
        {"sales": df},
    )
    rendered = render_report(spec, {"sales": df})

    assert len(rendered) == 8
    assert rendered[0].spec.chart_type == "card"
    assert rendered[-1].spec.chart_type == "table"
    for item in rendered:
        assert isinstance(item.figure, go.Figure)
        assert len(item.figure.data) >= 1

    # Direct single visual rendering also works for fallback specs
    fb = build_fallback_report_spec([], {"sales": df}, "Overview")
    fig = render_visual(fb.visuals[0], df)
    assert isinstance(fig, go.Figure)


def test_treemap_and_sunburst_handle_empty_and_null_path_labels() -> None:
    """Treemap and sunburst normalize empty/null/zero rows without Plotly leaf errors."""
    df = pd.DataFrame(
        {
            "category": ["", "   ", None, "Laptop", "Laptop"],
            "sub_cat": ["Budget", None, "Gaming", "Pro", ""],
            "price": [400.0, 250.0, 1200.0, 2000.0, 0.0],
        }
    )
    for ctype in ("treemap", "sunburst"):
        vis = VisualSpec(
            visual_id=f"v_{ctype}",
            title=f"Price {ctype}",
            type=ctype,
            query_id="main",
            x="category",
            y="price",
            group_by="sub_cat",
            aggregation="sum",
        )
        fig = render_visual(vis, df)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1

    # Zero-only values cleanly fall back to empty-notice placeholder figure
    zero_df = pd.DataFrame({"category": ["", "A"], "price": [0.0, -10.0]})
    vis_zero = VisualSpec(
        visual_id="v_treemap_zero",
        title="Zero Treemap",
        type="treemap",
        query_id="main",
        x="category",
        y="price",
        aggregation="sum",
    )
    zero_fig = render_visual(vis_zero, zero_df)
    assert isinstance(zero_fig, go.Figure)
    assert len(zero_fig.data) == 0
