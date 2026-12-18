"""Tests for DrishtiIQ's core Pydantic v2 models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from drishtiiq.models import (
    KPI,
    ColumnProfile,
    DatasetProfile,
    QueryPlan,
    QuerySpec,
    ReportSpec,
    TransformPlan,
    TransformStep,
    VisualSpec,
)


def test_dataset_profile_round_trip() -> None:
    """DatasetProfile validates and round-trips through JSON."""
    profile = DatasetProfile(
        dataset_name="sales_2026",
        source_type="csv",
        row_count=100,
        column_count=2,
        columns=[
            ColumnProfile(
                name="order_id",
                dtype="int64",
                nullable=False,
                null_count=0,
                unique_count=100,
                sample_values=[1, 2, 3],
            ),
            ColumnProfile(
                name="revenue",
                dtype="float64",
                nullable=True,
                null_count=2,
                unique_count=95,
                sample_values=[49.99, 120.0],
                description="Net order revenue in USD.",
            ),
        ],
        business_context="E-commerce order transactions.",
        detected_domain="retail",
    )

    payload = profile.model_dump_json()
    restored = DatasetProfile.model_validate_json(payload)
    assert restored == profile


def test_kpi_and_transform_plan_validation() -> None:
    """KPI and TransformPlan enforce structured field contracts."""
    kpi = KPI(
        name="total_revenue",
        label="Total Revenue",
        description="Sum of net order revenue.",
        formula="SUM(revenue)",
        target_column="revenue",
        aggregation="sum",
        unit="USD",
        format_hint="$,.2f",
    )
    plan = TransformPlan(
        dataset_name="sales_2026",
        steps=[
            TransformStep(
                step_id="step_1",
                operation="drop_duplicates",
                target_columns=["order_id"],
                rationale="Remove duplicate order records.",
            )
        ],
    )

    assert kpi.aggregation == "sum"
    assert len(plan.steps) == 1


def test_query_plan_and_report_spec_round_trip() -> None:
    """QueryPlan, VisualSpec, and ReportSpec serialize and validate cleanly."""
    query_plan = QueryPlan(
        dataset_name="sales_2026",
        queries=[
            QuerySpec(
                query_id="q_monthly_rev",
                purpose="Monthly revenue trend",
                sql="SELECT month, SUM(revenue) AS total_revenue FROM sales_2026 GROUP BY month",
                source_tables=["sales_2026"],
                expected_columns=["month", "total_revenue"],
                row_limit=500,
            )
        ],
    )
    visual = VisualSpec(
        visual_id="v_rev_trend",
        title="Monthly Revenue",
        chart_type="line",
        query_id="q_monthly_rev",
        x_column="month",
        y_columns=["total_revenue"],
        layout_width="full",
    )
    report = ReportSpec(
        report_id="rep_001",
        title="Sales Performance Report",
        dataset_name="sales_2026",
        visuals=[visual],
        filters=["region"],
    )

    assert len(query_plan.queries) == 1
    assert ReportSpec.model_validate_json(report.model_dump_json()) == report


def test_models_reject_extra_fields_and_invalid_bounds() -> None:
    """Models with extra='forbid' and numeric bounds reject invalid payloads."""
    with pytest.raises(ValidationError):
        DatasetProfile(
            dataset_name="sales",
            source_type="csv",
            row_count=-1,
            column_count=1,
        )

    with pytest.raises(ValidationError):
        VisualSpec(
            visual_id="v1",
            title="Invalid Chart",
            chart_type="bar",
            query_id="q1",
            unexpected_field="nope",  # type: ignore[call-arg]
        )
