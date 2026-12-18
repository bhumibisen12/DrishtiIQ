"""End-to-end integration test from CSV upload through report & Power BI export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from drishtiiq.ai import (
    KPIEdit,
    MockLLM,
    get_approved_kpis,
    plan_transforms,
    review_kpis,
    understand_dataset,
)
from drishtiiq.data import ValidationRuleConfig, ingest_file, profile_parquet, run_pipeline
from drishtiiq.export import (
    export_html_report,
    export_pdf_report,
    export_powerbi_package_dir,
)
from drishtiiq.report import design_report, render_report
from drishtiiq.sql_engine import SQLEngine, sum_kpi_sql

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_end_to_end_csv_to_report_and_exports(tmp_path: Path) -> None:
    """Full flow: CSV ingest -> profile -> AI plan -> ETL -> DuckDB SQL -> ReportSpec -> Export."""
    mock_llm = MockLLM()

    # 1. Ingest messy sample CSV into immutable raw Parquet
    ingestion = ingest_file(
        FIXTURES_DIR / "messy_sales.csv",
        dataset_id="e2e_sales",
        raw_root=tmp_path / "raw",
    )
    raw_parquet = ingestion.tables["data"]
    assert raw_parquet.is_file()

    # 2. Deterministic profiling (no LLM)
    profile = profile_parquet(
        raw_parquet,
        dataset_name=ingestion.dataset_id,
        source_type="csv",
    )
    assert profile.row_count == 6
    assert profile.duplicate_row_count == 1

    # 3. AI Understanding + human KPI approval
    understanding = understand_dataset(
        profile,
        user_prompt="Analyze revenue by customer_segment and monthly trends.",
        llm_client=mock_llm,
    )
    reviewed = review_kpis(
        understanding,
        edits=[
            KPIEdit(
                action="add",
                name="Total Revenue",
                formula="Sum of revenue",
                required_columns=["revenue"],
                grain="by customer_segment",
            )
        ],
        valid_columns={c.name for c in profile.columns},
    )
    approved_kpis = get_approved_kpis(reviewed)
    assert any(k.name == "Total Revenue" for k in approved_kpis)

    # 4. AI TransformPlan + deterministic ETL -> DuckDB + Pandera validation
    transform_plan = plan_transforms(profile, approved_kpis=approved_kpis, llm_client=mock_llm)
    db_path = tmp_path / "drishtiiq.duckdb"
    audit_path = tmp_path / "audit.db"
    etl_result = run_pipeline(
        dataset_id=ingestion.dataset_id,
        raw_parquet_path=raw_parquet,
        transform_plan=transform_plan,
        clean_validation=ValidationRuleConfig(
            required_columns=["order_id", "order_date", "customer_segment", "revenue"],
            non_negative_columns=["revenue"],
            unique_key_columns=["order_id"],
        ),
        clean_root=tmp_path / "clean",
        analytics_root=tmp_path / "analytics",
        duckdb_path=db_path,
    )
    assert etl_result.validation_passed is True
    assert len(etl_result.transformation_log) >= 1

    # 5. DuckDB SQL analytics (deterministic template + AI ask_and_execute)
    engine = SQLEngine(duckdb_path=db_path, audit_db_path=audit_path)
    analytics_table = etl_result.duckdb_tables["analytics"]
    allowlist = engine.get_allowed_tables(analytics_only=True, dataset_id=ingestion.dataset_id)

    tmpl_sql = sum_kpi_sql(
        analytics_table,
        "revenue",
        group_by=["customer_segment"],
        allowed_tables=allowlist,
    )
    tmpl_res = engine.run_template_sql(
        tmpl_sql,
        allowed_tables=allowlist,
        dataset_id=ingestion.dataset_id,
    )
    assert tmpl_res.row_count == 3

    ai_sql_res = engine.ask_and_execute(
        "Show sample revenue records by customer segment",
        kpis=approved_kpis,
        llm_client=mock_llm,
        dataset_id=ingestion.dataset_id,
    )
    assert ai_sql_res.row_count >= 1
    assert len(engine.audit_logger.list_entries(dataset_id=ingestion.dataset_id)) == 2

    # 6. AI Report Designer -> validated ReportSpec -> Plotly figures
    analytics_df = pd.read_parquet(etl_result.analytics_parquet_path)
    report_spec, used_fallback = design_report(
        kpis=approved_kpis,
        query_results={"main": analytics_df},
        user_goal="Executive sales report by segment",
        dataset_name=ingestion.dataset_id,
        llm_client=mock_llm,
    )
    assert used_fallback is False
    rendered = render_report(report_spec, {"main": analytics_df})
    assert len(rendered) >= 2

    # 7. Export HTML and Power BI package folder (PDF tested under `@pytest.mark.pdf_browser`)
    html_bytes = export_html_report(report_spec, rendered)
    pbi_res = export_powerbi_package_dir(
        tmp_path / "exports",
        tables={ingestion.dataset_id: analytics_df},
        spec=report_spec,
        kpis=approved_kpis,
        profile=profile,
        understanding=reviewed,
    )
    assert b"<!DOCTYPE html>" in html_bytes
    assert pbi_res.measures_path.is_file()
    assert pbi_res.report_spec_path.is_file()


@pytest.mark.pdf_browser
def test_end_to_end_pdf_export_browser(tmp_path: Path) -> None:
    """Verify full E2E pipeline outputs open cleanly when headless browser PDF is run."""
    ingestion = ingest_file(
        FIXTURES_DIR / "messy_sales.csv",
        dataset_id="messy_sales_pdf_e2e",
    )
    analytics_df = pd.read_parquet(ingestion.tables["data"])
    report_spec = design_report(
        kpis=[],
        query_results={"main": analytics_df},
        user_goal="Executive sales PDF overview",
        dataset_name=ingestion.dataset_id,
        llm_client=MockLLM(),
    )[0]
    pdf_bytes = export_pdf_report(report_spec, analytics_df)
    assert pdf_bytes.startswith(b"%PDF")
