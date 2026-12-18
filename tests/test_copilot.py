"""Tests for Dashboard Copilot: 30+ NL commands, applier safety, SQL QA, and UI panel."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datavora.copilot import (
    CopilotPlan,
    ExplainOp,
    apply_copilot_plan,
    parse_copilot_command_offline,
    plan_dashboard_edit,
)
from datavora.llm import MockLLM
from datavora.profiling import profile_dataframe
from datavora.report import (
    DashboardSpec,
    FilterState,
    ReportPage,
    VisualPosition,
    VisualSpec,
    apply_template,
)


def _sample_sales_df() -> pd.DataFrame:
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Software", "Services"]
    channels = ["Online", "Direct", "Partner"]
    rows = []
    for idx in range(36):
        rows.append(
            {
                "order_id": f"ORD-{idx:04d}",
                "order_date": f"2026-{(idx % 12) + 1:02d}-{(idx % 25) + 1:02d}",
                "region": regions[idx % len(regions)],
                "category": categories[idx % len(categories)],
                "channel": channels[idx % len(channels)],
                "product": f"Item-{idx % 8:02d}",
                "units": int(2 + (idx % 10)),
                "revenue": float(
                    300 + idx * 55 + (400 if regions[idx % len(regions)] == "North" else 0)
                ),
                "profit": float(75 + idx * 15),
            }
        )
    return pd.DataFrame(rows)


def _base_spec() -> DashboardSpec:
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
            visual_id="line_rev",
            title="Revenue Over Time",
            chart_type="line",
            query_id="main",
            x_column="order_date",
            y_columns=["revenue"],
            aggregation="sum",
            date_grain="month",
            sort="asc",
            size="md",
            layout_width="half",
            position=VisualPosition(row=1, col=0, width=6, height=4),
        ),
        VisualSpec(
            visual_id="bar_reg",
            title="Revenue by Region",
            chart_type="bar",
            query_id="main",
            x_column="region",
            y_columns=["revenue"],
            aggregation="sum",
            sort="desc",
            size="md",
            layout_width="half",
            position=VisualPosition(row=1, col=6, width=6, height=4),
        ),
        VisualSpec(
            visual_id="tbl_detail",
            title="Detail Table",
            chart_type="table",
            query_id="main",
            y_columns=["order_id", "region", "category", "revenue", "profit"],
            top_n=25,
            size="full",
            layout_width="full",
            position=VisualPosition(row=2, col=0, width=12, height=4),
        ),
    ]
    return DashboardSpec(
        report_id="dash_test",
        title="Sales Overview",
        dataset_name="sales",
        theme_id="powerbi_classic",
        template_id="executive_summary",
        pages=[
            ReportPage(
                page_id="overview",
                title="Overview",
                visual_ids=[v.visual_id for v in visuals],
            )
        ],
        visuals=visuals,
    )


def _schema_from_df(df: pd.DataFrame) -> dict[str, str]:
    return {str(c): str(df[c].dtype) for c in df.columns}


COMMAND_CASES: list[tuple[str, str, dict[str, object]]] = [
    (
        "Add a pie chart of sales by region",
        "add_visual",
        {"chart_type": "pie", "x_column": "region"},
    ),
    (
        "Add a bar chart of profit by category",
        "add_visual",
        {"chart_type": "bar", "x_column": "category"},
    ),
    (
        "Add a donut chart of revenue by channel",
        "add_visual",
        {"chart_type": "donut", "x_column": "channel"},
    ),
    (
        "Add a scatter plot of revenue vs profit",
        "add_visual",
        {"chart_type": "scatter", "x_column": "profit"},
    ),
    ("Add a histogram of revenue", "add_visual", {"chart_type": "histogram"}),
    ("Add a correlation heatmap", "add_visual", {"chart_type": "correlation_heatmap"}),
    ("Add a table", "add_visual", {"chart_type": "table"}),
    ("Add a kpi card of profit", "add_visual", {"chart_type": "card"}),
    ("Make it dark theme", "set_theme", {"theme_id": "dark_mode"}),
    ("Switch to corporate blue theme", "set_theme", {"theme_id": "corporate_blue"}),
    ("Use sunset theme", "set_theme", {"theme_id": "sunset"}),
    ("Make layout compact", "set_theme", {"density": "compact"}),
    ("Use sales performance template", "set_template", {"template_id": "sales_performance"}),
    ("Change revenue chart to area", "change_chart_type", {"chart_type": "area"}),
    ("Convert bar chart to treemap", "change_chart_type", {"chart_type": "treemap"}),
    (
        "Filter to 2025 only",
        "add_filter",
        {"filter_kind": "date_range", "date_start": "2025-01-01"},
    ),
    (
        "Filter region to North",
        "add_filter",
        {"filter_kind": "category", "column": "region", "values": ["North"]},
    ),
    ("Search Electronics", "add_filter", {"filter_kind": "search", "search_query": "Electronics"}),
    ("Remove region filter", "remove_filter", {"column": "region"}),
    ("Clear all filters", "clear_filters", {}),
    ("Remove the table", "remove_visual", {}),
    ("Show top 5 products", "set_top_n", {"top_n": 5}),
    ("Limit bar chart to top 3", "set_top_n", {"top_n": 3}),
    ("Sort bar chart ascending", "set_sort", {"sort": "asc"}),
    ("Change aggregation to average", "set_aggregation", {"aggregation": "avg"}),
    ("Show trend by quarter", "set_date_grain", {"date_grain": "quarter"}),
    ("Set date grain to week", "set_date_grain", {"date_grain": "week"}),
    ("Rename title to Q4 Review", "set_title", {"title": "Q4 Review"}),
    ("Set subtitle to Executive Briefing", "set_title", {"subtitle": "Executive Briefing"}),
    ("Make the line chart bigger", "resize_visual", {"scale_direction": "bigger"}),
    ("Make the bar chart smaller", "resize_visual", {"scale_direction": "smaller"}),
    ("Resize the bar chart to full width", "resize_visual", {"size": "full"}),
    ("Move the bar chart to row 1", "move_visual", {"row": 1}),
    ("Add a new page called Regional Deep Dive", "add_page", {"title": "Regional Deep Dive"}),
    ("Undo", "undo", {}),
    ("Redo", "redo", {}),
    (
        "Which region had highest revenue?",
        "explain",
        {"group_column": "region", "metric_column": "revenue"},
    ),
]


@pytest.mark.parametrize(("command", "expected_op", "expected_attrs"), COMMAND_CASES)
def test_thirty_plus_english_commands_parse_and_execute(
    command: str,
    expected_op: str,
    expected_attrs: dict[str, object],
) -> None:
    df = _sample_sales_df()
    spec = _base_spec()
    schema = _schema_from_df(df)
    llm = MockLLM()

    plan = plan_dashboard_edit(command, spec, schema, llm_client=llm)
    assert plan.status == "ready"
    assert len(plan.operations) == 1

    op = plan.operations[0]
    assert op.op == expected_op
    for attr_name, expected_val in expected_attrs.items():
        assert getattr(op, attr_name) == expected_val

    res = apply_copilot_plan(plan, spec, FilterState(), df)
    assert res.errors == []
    assert res.applied is True


def test_ambiguous_column_asks_one_clarifying_question() -> None:
    df = pd.DataFrame(
        {
            "region": ["North", "South"],
            "gross_sales": [100.0, 200.0],
            "net_sales": [90.0, 180.0],
            "sales_tax": [10.0, 20.0],
        }
    )
    spec = DashboardSpec(
        title="Ambiguous Test",
        visuals=[
            VisualSpec(
                visual_id="v1",
                title="Gross Sales",
                chart_type="card",
                query_id="main",
                y_columns=["gross_sales"],
                aggregation="sum",
            )
        ],
    )
    plan = parse_copilot_command_offline("show sales", spec=spec, schema=_schema_from_df(df))
    assert plan.status == "clarify"
    assert plan.clarifying_question is not None
    assert "gross_sales" in plan.clarifying_question
    assert set(plan.suggested_columns) == {"gross_sales", "net_sales", "sales_tax"}

    res = apply_copilot_plan(plan, spec, FilterState(), df)
    assert res.applied is False
    assert res.new_spec == spec


def test_unknown_column_suggests_closest_match_and_fails_safely() -> None:
    df = _sample_sales_df()
    spec = _base_spec()
    plan = parse_copilot_command_offline(
        "Add a bar chart of revenu by region",
        spec=spec,
        schema=_schema_from_df(df),
    )
    assert plan.status == "invalid"
    assert "revenue" in plan.suggested_columns

    res = apply_copilot_plan(plan, spec, FilterState(), df)
    assert res.applied is False
    assert res.new_spec == spec


def test_invalid_commands_and_incompatible_charts_fail_safely() -> None:
    df_high_card = pd.DataFrame(
        {
            "sku": [f"SKU-{i:03d}" for i in range(30)],
            "revenue": [float(i * 10) for i in range(30)],
        }
    )
    spec = DashboardSpec(
        title="High Card",
        visuals=[
            VisualSpec(
                visual_id="bar_sku",
                title="Revenue by SKU",
                chart_type="bar",
                query_id="main",
                x_column="sku",
                y_columns=["revenue"],
                aggregation="sum",
            )
        ],
    )
    # Gibberish fails safely
    bad_plan = parse_copilot_command_offline(
        "xyzzy abracadabra", spec=spec, schema=_schema_from_df(df_high_card)
    )
    bad_res = apply_copilot_plan(bad_plan, spec, FilterState(), df_high_card)
    assert bad_res.applied is False
    assert bad_res.new_spec == spec

    # Converting 30-category bar chart to pie fails validation safely
    pie_plan = CopilotPlan.model_validate(
        {
            "status": "ready",
            "operations": [
                {"op": "change_chart_type", "visual_id": "bar_sku", "chart_type": "pie"}
            ],
        }
    )
    pie_res = apply_copilot_plan(pie_plan, spec, FilterState(), df_high_card)
    assert pie_res.applied is False
    assert pie_res.new_spec == spec
    assert pie_res.errors


def test_explain_question_executes_validated_select_sql() -> None:
    df = _sample_sales_df()
    spec = _base_spec()
    plan = CopilotPlan(
        status="ready",
        operations=[
            ExplainOp(
                question="Which region had highest revenue?",
                metric_column="revenue",
                group_column="region",
                aggregation="sum",
            )
        ],
    )
    res = apply_copilot_plan(plan, spec, FilterState(), df)
    assert res.applied is True
    assert res.executed_sql is not None
    assert res.executed_sql.lstrip().upper().startswith("SELECT")
    assert res.explanation_text is not None and "North" in res.explanation_text
    assert res.result_df is not None and not res.result_df.empty


def test_ui_copilot_docked_panel_chips_confirmation_and_undo() -> None:
    df = _sample_sales_df()
    profile = profile_dataframe(df, dataset_name="sales")
    spec = apply_template("executive_summary", profile, theme_id="powerbi_classic")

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
    at.session_state["dashboard_query_data"] = {"main": df}
    at.run()
    assert not at.exception

    # Click example chip "Make it dark theme" (index 1)
    next(b for b in at.button if b.key == "copilot_chip_1").click().run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].theme_id == "dark_mode"
    assert len(at.session_state["copilot_history"]) == 2
    assert any((b.key or "").startswith("copilot_undo_") for b in at.button)

    # Click inline Undo button from Copilot confirmation
    next(b for b in at.button if (b.key or "").startswith("copilot_undo_")).click().run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].theme_id == "powerbi_classic"

    # Submit custom plain-English rename via Copilot form
    next(t for t in at.text_input if t.key == "copilot_prompt_input").set_value(
        "Rename title to Q4 Review"
    )
    next(b for b in at.button if b.key == "copilot_send_btn").click().run()
    assert not at.exception
    assert at.session_state["dashboard_spec"].title == "Q4 Review"
