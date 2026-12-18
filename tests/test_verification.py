"""Tests verifying DuckDB results against independent plain-Pandas computations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datavora.copilot import ExplainOp, apply_copilot_plan
from datavora.copilot.models import CopilotPlan
from datavora.ingestion import ingest_file
from datavora.profiling import profile_dataframe
from datavora.report import (
    DashboardSpec,
    FilterState,
    ReportPage,
    VisualPosition,
    VisualSpec,
)
from datavora.ui.state import build_demo_sales_dataframe
from datavora.verification import (
    VerificationResult,
    verify_chart_visual,
    verify_copilot_answer,
    verify_kpi_template,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _synthetic_hr_df() -> pd.DataFrame:
    """SYNTHETIC HR dataset across multiple departments, years, and salaries."""
    depts = ["Engineering", "Sales", "Finance", "Operations"]
    rows = []
    for idx in range(48):
        year = 2024 + (idx // 24)
        month = (idx % 12) + 1
        rows.append(
            {
                "employee_id": f"SYN-HR-{idx:04d}",
                "hire_date": f"{year}-{month:02d}-15",
                "department": depts[idx % len(depts)],
                "salary": float(60_000 + (idx % 6) * 12_500),
                "bonus": float(2_500 + (idx % 4) * 1_500),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_healthcare_df() -> pd.DataFrame:
    """SYNTHETIC Healthcare encounter dataset with clinics, dates, costs, and stay days."""
    clinics = ["Cardiology", "Oncology", "Pediatrics", "Orthopedics"]
    rows = []
    for idx in range(60):
        year = 2024 + (idx // 24)
        month = (idx % 12) + 1
        rows.append(
            {
                "visit_id": f"SYN-HC-{idx:04d}",
                "visit_date": f"{year}-{month:02d}-{(idx % 25) + 1:02d}",
                "clinic": clinics[idx % len(clinics)],
                "billing_amount": round(450.0 + (idx % 9) * 135.25, 2),
                "length_of_stay": int(1 + (idx % 7)),
            }
        )
    return pd.DataFrame(rows)


def test_every_kpi_template_verified_across_four_datasets(tmp_path: Path) -> None:
    """Verify all 8 SQL KPI templates against plain Pandas on 4 datasets."""
    demo_df = build_demo_sales_dataframe()
    demo_df["region"] = demo_df["region"].astype(str).str.strip()
    ing = ingest_file(
        FIXTURES_DIR / "messy_sales.csv", dataset_id="messy_ver", raw_root=tmp_path / "raw"
    )
    messy_df = pd.read_parquet(ing.tables["data"]).dropna(subset=["revenue", "order_date"])
    hr_df = _synthetic_hr_df()  # SYNTHETIC
    hc_df = _synthetic_healthcare_df()  # SYNTHETIC

    datasets = [
        ("demo_sales", demo_df, "order_date", "revenue", "region", "order_id"),
        ("messy_sales", messy_df, "order_date", "revenue", "customer_segment", "order_id"),
        ("synthetic_hr", hr_df, "hire_date", "salary", "department", "employee_id"),
        ("synthetic_healthcare", hc_df, "visit_date", "billing_amount", "clinic", "visit_id"),
    ]

    for ds_name, df, date_col, metric_col, group_col, id_col in datasets:
        for tpl in ("sum", "avg"):
            res = verify_kpi_template(tpl, df, metric_column=metric_col)
            assert res.matches, f"{ds_name} {tpl}: {res.reason}"
            res_grp = verify_kpi_template(tpl, df, metric_column=metric_col, group_by=[group_col])
            assert res_grp.matches, f"{ds_name} {tpl} grouped: {res_grp.reason}"

        res_cd = verify_kpi_template(
            "count_distinct", df, metric_column=id_col, group_by=[group_col]
        )
        assert res_cd.matches, f"{ds_name} count_distinct: {res_cd.reason}"

        res_top = verify_kpi_template(
            "top_n", df, metric_column=metric_col, group_by=[group_col], n=3
        )
        assert res_top.matches, f"{ds_name} top_n: {res_top.reason}"

        for grain in ("month", "quarter", "year"):
            res_trend = verify_kpi_template(
                "trend_by_date_grain",
                df,
                metric_column=metric_col,
                date_column=date_col,
                grain=grain,
            )
            assert res_trend.matches, f"{ds_name} trend {grain}: {res_trend.reason}"

        res_g = verify_kpi_template(
            "growth_pct", df, metric_column=metric_col, date_column=date_col, grain="month"
        )
        assert res_g.matches, f"{ds_name} growth_pct: {res_g.reason}"

        res_mom = verify_kpi_template("mom", df, metric_column=metric_col, date_column=date_col)
        assert res_mom.matches, f"{ds_name} mom: {res_mom.reason}"

        res_yoy = verify_kpi_template(
            "yoy", df, metric_column=metric_col, date_column=date_col, grain="month"
        )
        assert res_yoy.matches, f"{ds_name} yoy: {res_yoy.reason}"


def test_chart_visuals_and_filtered_cross_filtered_visuals_verify_against_pandas() -> None:
    """Chart aggregations, slicers, search, and cross-filters all match plain Pandas."""
    hr_df = _synthetic_hr_df()  # SYNTHETIC
    state = FilterState(
        date_ranges={"hire_date": ("2024-01-01", "2025-06-30")},
        categories={"department": ["Engineering", "Sales"]},
        numeric_ranges={"bonus": (2500.0, 5500.0)},
        cross_filters={"other_vis": ("hire_date", ["2024-03"])},
    )

    visuals = [
        VisualSpec(
            visual_id="kpi_sal",
            title="Total Salary",
            chart_type="card",
            query_id="main",
            y_columns=["salary"],
            aggregation="sum",
        ),
        VisualSpec(
            visual_id="bar_dept",
            title="Avg Salary by Dept",
            chart_type="bar",
            query_id="main",
            x_column="department",
            y_columns=["salary"],
            aggregation="avg",
            sort="desc",
            top_n=3,
        ),
        VisualSpec(
            visual_id="line_hire",
            title="Salary Trend",
            chart_type="line",
            query_id="main",
            x_column="hire_date",
            y_columns=["salary"],
            aggregation="sum",
            date_grain="month",
            sort="asc",
        ),
        VisualSpec(
            visual_id="other_vis",
            title="Pie by Dept",
            chart_type="pie",
            query_id="main",
            x_column="department",
            y_columns=["bonus"],
            aggregation="sum",
        ),
    ]

    for vis in visuals:
        res = verify_chart_visual(vis, hr_df, state)
        assert res.matches, f"{vis.visual_id}: {res.reason}"
        assert res.sql_used and res.sql_used.startswith("SELECT")


def test_copilot_sql_answer_verifies_and_mismatch_is_caught() -> None:
    """Copilot ExplainOp results match plain Pandas, and tampered actuals fail cleanly."""
    hc_df = _synthetic_healthcare_df()  # SYNTHETIC
    spec = DashboardSpec(
        title="Healthcare Verification",
        visuals=[
            VisualSpec(
                visual_id="kpi_bill",
                title="Total Billing",
                chart_type="card",
                query_id="main",
                y_columns=["billing_amount"],
                aggregation="sum",
            )
        ],
    )
    op = ExplainOp(
        question="Which clinic had highest billing_amount?",
        metric_column="billing_amount",
        group_column="clinic",
        aggregation="sum",
    )
    plan = CopilotPlan(status="ready", operations=[op])
    res = apply_copilot_plan(plan, spec, FilterState(), hc_df)
    assert res.applied and res.result_df is not None

    ver = verify_copilot_answer(op, hc_df, res.result_df, FilterState(), sql_used=res.executed_sql)
    assert isinstance(ver, VerificationResult)
    assert ver.matches is True

    # Tampered actual value triggers VerificationResult(matches=False)
    tampered = res.result_df.copy()
    tampered.loc[0, "metric_value"] = float(tampered.loc[0, "metric_value"]) + 999.0
    ver_bad = verify_copilot_answer(op, hc_df, tampered, FilterState())
    assert ver_bad.matches is False
    assert ver_bad.max_abs_diff >= 999.0


@pytest.mark.slow
def test_slow_200k_row_synthetic_verification() -> None:
    """SYNTHETIC 200k-row benchmark verifying DuckDB vs plain Pandas stays consistent."""
    rng = np.random.default_rng(42)
    n_rows = 200_000
    df = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East", "West"], size=n_rows),
            "order_date": rng.choice(
                ["2025-01-15", "2025-02-15", "2025-03-15", "2025-04-15"], size=n_rows
            ),
            "revenue": np.round(rng.uniform(10.0, 500.0, size=n_rows), 2),
        }
    )
    res_kpi = verify_kpi_template(
        "sum", df, metric_column="revenue", group_by=["region"], tolerance=1e-2
    )
    assert res_kpi.matches, res_kpi.reason

    vis = VisualSpec(
        visual_id="bar_200k",
        title="200k Revenue by Region",
        chart_type="bar",
        query_id="main",
        x_column="region",
        y_columns=["revenue"],
        aggregation="sum",
        sort="desc",
    )
    res_vis = verify_chart_visual(vis, df, FilterState(), tolerance=1e-2)
    assert res_vis.matches, res_vis.reason


def test_dashboard_on_demand_verify_vs_pandas_button() -> None:
    """Clicking 'Verify vs Pandas' in Dashboard 'Under the hood' shows Verified indicator + SQL."""
    df = _synthetic_hr_df()  # SYNTHETIC
    profile = profile_dataframe(df, dataset_name="hr_verify")
    vis = VisualSpec(
        visual_id="bar_dept",
        title="Salary by Department",
        chart_type="bar",
        query_id="main",
        x_column="department",
        y_columns=["salary"],
        aggregation="sum",
        position=VisualPosition(row=0, col=0, width=12, height=4),
    )
    spec = DashboardSpec(
        report_id="dash_ver",
        title="Verification UI",
        pages=[ReportPage(page_id="p1", title="P1", visual_ids=["bar_dept"])],
        visuals=[vis],
    )

    at = AppTest.from_string(
        """
from datavora.ui.state import init_session_state
from datavora.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
        """,
        default_timeout=25,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_query_data"] = {"main": df}
    at.session_state["dashboard_show_data"] = {"bar_dept"}
    at.run()
    assert not at.exception

    # Before clicking, verification hasn't run automatically
    assert "bar_dept" not in at.session_state["dashboard_verifications"]

    # Click on-demand Verify vs Pandas button
    next(b for b in at.button if b.key == "verify_bar_dept").click().run()
    assert not at.exception
    assert any("Verified against Pandas" in s.value for s in at.success)
    assert len(at.code) >= 1
