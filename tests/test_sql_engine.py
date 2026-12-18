"""Security and functional tests for DrishtiIQ's DuckDB SQL engine."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from drishtiiq.ai import MockLLM
from drishtiiq.ai.models import SuggestedKPI
from drishtiiq.sql_engine import (
    GeneratedSQL,
    SQLEngine,
    SQLTimeoutError,
    SQLValidationError,
    avg_kpi_sql,
    count_distinct_kpi_sql,
    growth_pct_kpi_sql,
    mom_kpi_sql,
    sum_kpi_sql,
    top_n_kpi_sql,
    trend_by_date_grain_sql,
    validate_sql,
    yoy_kpi_sql,
)


def _setup_analytics_duckdb(tmp_path: Path) -> tuple[SQLEngine, dict[str, set[str]]]:
    """Create a DuckDB database with an analytics table and a non-analytics raw table."""
    db_path = tmp_path / "drishtiiq.duckdb"
    audit_path = tmp_path / "audit.db"

    rows = []
    for month in range(1, 15):
        year = 2025 if month <= 12 else 2026
        m_num = month if month <= 12 else month - 12
        for idx, region in enumerate(("North", "South"), start=1):
            rows.append(
                {
                    "order_id": f"ORD-{year}-{m_num:02d}-{idx}",
                    "order_date": f"{year}-{m_num:02d}-15",
                    "region": region,
                    "revenue": float(100 * month + idx * 10),
                }
            )
    analytics_df = pd.DataFrame(rows)
    raw_secret_df = pd.DataFrame({"secret_token": ["tok-1", "tok-2"]})

    conn = duckdb.connect(str(db_path))
    try:
        conn.register("analytics_df", analytics_df)
        conn.register("raw_secret_df", raw_secret_df)
        conn.execute("CREATE TABLE analytics_sales AS SELECT * FROM analytics_df")
        conn.execute("CREATE TABLE raw_sales AS SELECT * FROM raw_secret_df")
    finally:
        conn.close()

    engine = SQLEngine(
        duckdb_path=db_path,
        audit_db_path=audit_path,
        max_rows=500,
        timeout_seconds=5.0,
    )
    allowlist = {"analytics_sales": {"order_id", "order_date", "region", "revenue"}}
    return engine, allowlist


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE analytics_sales",
        "DELETE FROM analytics_sales WHERE region = 'North'",
        "INSERT INTO analytics_sales VALUES ('x', '2026-01-01', 'East', 10.0)",
        "UPDATE analytics_sales SET revenue = 0",
        "CREATE TABLE evil (id INT)",
        "ALTER TABLE analytics_sales ADD COLUMN hacked INT",
        "SELECT region FROM analytics_sales; DROP TABLE analytics_sales",
        "SELECT region FROM analytics_sales -- comment injection",
        "SELECT /* block comment */ region FROM analytics_sales",
        "SELECT * FROM read_csv('etc_passwd.csv')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * FROM 'secret.parquet'",
        "COPY analytics_sales TO 'dump.parquet'",
        "ATTACH 'other.db' AS ext",
        "PRAGMA table_info('analytics_sales')",
        "SELECT duckdb_secrets() FROM analytics_sales",
        "SELECT secret_token FROM raw_sales",
        "SELECT unknown_col FROM analytics_sales",
        "SELECT s.nonexistent FROM analytics_sales AS s",
        "SELECT region INTO evil_copy FROM analytics_sales",
    ],
)
def test_security_guardrails_reject_unsafe_sql(tmp_path: Path, malicious_sql: str) -> None:
    """Malicious, DDL/DML, multi-statement, comment, file-read, and unknown queries fail."""
    engine, allowlist = _setup_analytics_duckdb(tmp_path)

    with pytest.raises(SQLValidationError):
        validate_sql(malicious_sql, allowed_tables=allowlist, max_rows=500)

    with pytest.raises(SQLValidationError):
        engine.execute_sql(malicious_sql, allowed_tables=allowlist)

    entries = engine.audit_logger.list_entries(limit=10)
    assert entries[0].status == "validation_failed"
    assert entries[0].raw_sql == malicious_sql


def test_auto_limit_and_valid_cte_execution_returns_result_and_audit(tmp_path: Path) -> None:
    """Valid WITH/SELECT query gets bounded LIMIT, executes on DuckDB, and writes audit log."""
    engine, _ = _setup_analytics_duckdb(tmp_path)

    sql = (
        "WITH regional AS ("
        "SELECT region, SUM(revenue) AS total_rev FROM analytics_sales GROUP BY region"
        ") SELECT region, total_rev FROM regional ORDER BY total_rev DESC"
    )
    result = engine.execute_sql(sql, dataset_id="sales")

    assert "LIMIT 500" in result.executed_sql.upper()
    assert result.row_count == 2
    assert result.execution_time_ms >= 0.0
    assert list(result.dataframe["region"]) == ["South", "North"]

    capped = validate_sql(
        "SELECT region FROM analytics_sales LIMIT 999999",
        allowed_tables={"analytics_sales": {"region"}},
        max_rows=50,
    )
    assert "LIMIT 50" in capped.upper()

    audit_entries = engine.audit_logger.list_entries(dataset_id="sales")
    assert len(audit_entries) == 1
    assert audit_entries[0].status == "success"
    assert audit_entries[0].row_count == 2


def test_prebuilt_deterministic_kpi_templates_execute_cleanly(tmp_path: Path) -> None:
    """All 8 deterministic KPI SQL templates validate and execute without LLM calls."""
    engine, allowlist = _setup_analytics_duckdb(tmp_path)
    tbl = "analytics_sales"

    queries = [
        sum_kpi_sql(tbl, "revenue", group_by=["region"], allowed_tables=allowlist),
        avg_kpi_sql(tbl, "revenue", allowed_tables=allowlist),
        count_distinct_kpi_sql(tbl, "order_id", allowed_tables=allowlist),
        growth_pct_kpi_sql(tbl, "order_date", "revenue", grain="month", allowed_tables=allowlist),
        mom_kpi_sql(tbl, "order_date", "revenue", allowed_tables=allowlist),
        yoy_kpi_sql(tbl, "order_date", "revenue", grain="month", allowed_tables=allowlist),
        top_n_kpi_sql(tbl, "region", "revenue", agg="sum", n=1, allowed_tables=allowlist),
        trend_by_date_grain_sql(
            tbl, "order_date", "revenue", grain="month", agg="sum", allowed_tables=allowlist
        ),
    ]

    for sql in queries:
        res = engine.run_template_sql(sql, allowed_tables=allowlist)
        assert res.source == "template"
        assert res.row_count >= 1


def test_llm_sql_generation_and_max_two_repair_attempts(tmp_path: Path) -> None:
    """Failed SQL sends error back to LLM and succeeds within max 2 repair attempts."""
    engine, allowlist = _setup_analytics_duckdb(tmp_path)
    kpis = [
        SuggestedKPI(
            name="total_revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="by region",
        )
    ]

    repaired_llm = MockLLM(
        responses=[
            GeneratedSQL(
                sql="SELECT region, SUM(bad_col) AS rev FROM analytics_sales GROUP BY region",
                explanation="Initial bad guess",
                source_tables=["analytics_sales"],
            ),
            GeneratedSQL(
                sql="SELECT region, SUM(revenue) AS rev FROM analytics_sales GROUP BY region",
                explanation="Fixed column name",
                source_tables=["analytics_sales"],
            ),
        ]
    )

    result = engine.ask_and_execute(
        "What is total revenue by region?",
        kpis=kpis,
        allowed_tables=allowlist,
        llm_client=repaired_llm,
        max_repairs=2,
    )
    assert result.repaired is True
    assert result.attempts == 2
    assert result.source == "llm"
    assert result.row_count == 2
    assert "bad_col" in repaired_llm.calls[1].user_prompt

    # Exhausting all 2 repair attempts (3 total failed attempts) stops and raises
    failing_llm = MockLLM(
        responses=[
            GeneratedSQL(sql="SELECT ghost_1 FROM analytics_sales", explanation="try 1"),
            GeneratedSQL(sql="SELECT ghost_2 FROM analytics_sales", explanation="try 2"),
            GeneratedSQL(sql="SELECT ghost_3 FROM analytics_sales", explanation="try 3"),
            GeneratedSQL(sql="SELECT region FROM analytics_sales", explanation="should not run"),
        ]
    )
    with pytest.raises(SQLValidationError):
        engine.ask_and_execute(
            "Show invalid column",
            allowed_tables=allowlist,
            llm_client=failing_llm,
            max_repairs=2,
        )
    assert len(failing_llm.calls) == 3

    # Offline demo mode works too
    demo_res = engine.ask_and_execute(
        "Preview analytics sales",
        llm_client=MockLLM(),
        dataset_id="sales",
    )
    assert demo_res.row_count >= 1


def test_query_timeout_interrupts_long_running_query(tmp_path: Path) -> None:
    """Long-running DuckDB queries are interrupted cleanly and logged as execution_failed."""
    engine, allowlist = _setup_analytics_duckdb(tmp_path)

    heavy_sql = (
        "SELECT COUNT(*) AS cnt "
        "FROM analytics_sales a "
        "CROSS JOIN analytics_sales b "
        "CROSS JOIN analytics_sales c "
        "CROSS JOIN analytics_sales d "
        "CROSS JOIN analytics_sales e "
        "CROSS JOIN analytics_sales f"
    )
    with pytest.raises(SQLTimeoutError, match="exceeded timeout"):
        engine.execute_sql(heavy_sql, allowed_tables=allowlist, timeout_seconds=0.02)

    latest = engine.audit_logger.list_entries(limit=1)[0]
    assert latest.status == "execution_failed"
