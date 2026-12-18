"""Tests for AI dataset understanding and KPI review using MockLLM."""

from __future__ import annotations

import pandas as pd
import pytest

from datavora.ai import (
    ColumnDescription,
    DatasetUnderstanding,
    KPIEdit,
    SuggestedKPI,
    get_approved_kpis,
    load_prompt_template,
    review_kpis,
    understand_dataset,
)
from datavora.llm import MockLLM
from datavora.profiling import profile_dataframe


def _sample_orders_df() -> pd.DataFrame:
    """Build a 30-row orders DataFrame with a sentinel value beyond row 5."""
    rows = []
    for i in range(1, 31):
        rows.append(
            {
                "order_id": f"ORD-{i:03d}",
                "order_date": f"2026-01-{(i % 28) + 1:02d}",
                "region": "North" if i % 2 == 0 else "South",
                "revenue": float(i * 100),
                "notes": "SECRET_ROW_25_VALUE" if i == 25 else f"Order note {i}",
            }
        )
    return pd.DataFrame(rows)


def test_prompt_templates_exist_as_markdown_files() -> None:
    """Prompt templates are stored in `src/datavora/ai/prompts/*.md`."""
    system_tpl = load_prompt_template("understanding_system.md")
    user_tpl = load_prompt_template("understanding_user.md")
    assert "ONLY plan and interpret" in system_tpl
    assert "{user_prompt}" in user_tpl
    assert "{dataset_summary}" in user_tpl


def test_understand_dataset_sends_only_compact_summary_not_full_data() -> None:
    """understand_dataset sends only schema, stats, and <=5 samples to the LLM."""
    df = _sample_orders_df()
    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")
    mock_llm = MockLLM()

    understanding = understand_dataset(
        profile=profile,
        user_prompt="Analyze regional revenue trends and order volume.",
        llm_client=mock_llm,
        max_samples=5,
    )

    assert isinstance(understanding, DatasetUnderstanding)
    assert len(mock_llm.calls) == 1
    sent_prompt = mock_llm.calls[0].user_prompt
    assert "SECRET_ROW_25_VALUE" not in sent_prompt
    assert understanding.recommended_date_column == "order_date"
    assert "region" in understanding.recommended_dimensions
    assert len(understanding.suggested_kpis) >= 1


def test_understand_dataset_validates_and_drops_hallucinated_columns() -> None:
    """Unknown columns returned by an LLM are filtered out against DatasetProfile."""
    df = _sample_orders_df()
    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")

    canned = DatasetUnderstanding(
        business_domain="e-commerce",
        column_descriptions=[
            ColumnDescription(column_name="revenue", description="Order revenue."),
            ColumnDescription(column_name="ghost_col", description="Does not exist."),
        ],
        suggested_kpis=[
            SuggestedKPI(
                name="total_revenue",
                formula="Sum of revenue",
                required_columns=["revenue", "ghost_col"],
                grain="per region",
            )
        ],
        recommended_dimensions=["region", "nonexistent_dim"],
        recommended_date_column="fake_date_col",
        data_quality_warnings=["No major nulls detected."],
        clarifying_questions=["Should cancelled orders be excluded?"],
    )
    mock_llm = MockLLM(responses=[canned])

    result = understand_dataset(profile, "Show revenue KPIs", llm_client=mock_llm)
    assert result.business_domain == "e-commerce"
    assert [c.column_name for c in result.column_descriptions] == ["revenue"]
    assert result.recommended_dimensions == ["region"]
    assert result.recommended_date_column is None
    assert result.suggested_kpis[0].required_columns == ["revenue"]
    assert result.clarifying_questions == ["Should cancelled orders be excluded?"]


def test_user_can_approve_reject_edit_and_add_kpis_before_next_step() -> None:
    """review_kpis allows interactive approval, rejection, editing, and adding KPIs."""
    df = _sample_orders_df()
    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")
    understanding = understand_dataset(profile, "Analyze sales", llm_client=MockLLM())

    initial_kpi = understanding.suggested_kpis[0].name
    reviewed = review_kpis(
        understanding,
        edits=[
            KPIEdit(
                action="edit",
                target_name=initial_kpi,
                formula="Sum of revenue excluding test orders",
                grain="monthly by region",
            ),
            KPIEdit(
                action="add",
                name="order_count",
                formula="Count of distinct order_id",
                required_columns=["order_id"],
                grain="monthly",
            ),
            KPIEdit(action="reject", target_name=initial_kpi),
            KPIEdit(action="approve", target_name=initial_kpi),
        ],
        valid_columns={c.name for c in profile.columns},
    )

    approved = get_approved_kpis(reviewed)
    assert [k.name for k in approved] == [initial_kpi, "order_count"]
    assert approved[0].formula == "Sum of revenue excluding test orders"
    assert approved[0].grain == "monthly by region"

    with pytest.raises(ValueError, match="unknown columns"):
        review_kpis(
            reviewed,
            edits=[
                KPIEdit(
                    action="add",
                    name="bad_kpi",
                    formula="Sum of missing_col",
                    required_columns=["missing_col"],
                    grain="overall",
                )
            ],
            valid_columns={c.name for c in profile.columns},
        )


def test_understand_dataset_rejects_empty_prompt_or_excess_samples() -> None:
    """Input validation prevents empty prompts or leaking >5 sample rows."""
    df = _sample_orders_df()
    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")

    with pytest.raises(ValueError, match="user_prompt"):
        understand_dataset(profile, "   ", llm_client=MockLLM())

    with pytest.raises(ValueError, match="max_samples"):
        understand_dataset(profile, "Analyze revenue", llm_client=MockLLM(), max_samples=10)
