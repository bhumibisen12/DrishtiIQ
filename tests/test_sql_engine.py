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


def test_offline_chatbot_sql_answers_varied_dataset_questions(tmp_path: Path) -> None:
    """Offline MockLLM SQL planner answers counts, sums, breakdowns, filters, trends, and nulls."""
    engine, _ = _setup_analytics_duckdb(tmp_path)
    llm = MockLLM()

    # 1. Row count (14 months x 2 regions = 28 rows)
    res_count = engine.ask_and_execute(
        "How many total rows are in this dataset?", llm_client=llm, dataset_id="sales"
    )
    assert len(res_count.dataframe) == 1
    assert int(res_count.dataframe.iloc[0, 0]) == 28

    # 2. Scalar sum & average
    res_sum = engine.ask_and_execute("What is total revenue?", llm_client=llm, dataset_id="sales")
    assert len(res_sum.dataframe) == 1
    assert float(res_sum.dataframe.iloc[0]["revenue_sum"]) == pytest.approx(21420.0)

    res_avg = engine.ask_and_execute("What is average revenue?", llm_client=llm, dataset_id="sales")
    assert float(res_avg.dataframe.iloc[0]["revenue_avg"]) == pytest.approx(765.0)

    # 3. Grouped breakdown by dimension
    res_group = engine.ask_and_execute(
        "Show total revenue by region", llm_client=llm, dataset_id="sales"
    )
    assert set(res_group.dataframe["region"].tolist()) == {"North", "South"}
    assert "GROUP BY" in res_group.executed_sql.upper()

    # 4. Filtered count & sum
    res_flt = engine.ask_and_execute(
        "Total revenue where region = North", llm_client=llm, dataset_id="sales"
    )
    assert float(res_flt.dataframe.iloc[0]["revenue_sum"]) == pytest.approx(10640.0)

    # 5. Missing values check
    res_nulls = engine.ask_and_execute(
        "Check missing values across columns", llm_client=llm, dataset_id="sales"
    )
    assert int(res_nulls.dataframe.iloc[0]["total_rows"]) == 28

    # 6. Monthly trend
    res_trend = engine.ask_and_execute("Monthly revenue trend", llm_client=llm, dataset_id="sales")
    assert "DATE_TRUNC" in res_trend.executed_sql.upper()
    assert len(res_trend.dataframe) == 14


def test_ask_analyze_interactive_chatbot_flow(tmp_path: Path) -> None:
    """Ask & Analyze renders conversational answer, starter chips, schema Q&A, and Clear Chat."""
    from streamlit.testing.v1 import AppTest

    from drishtiiq.data import ETLResult, TransformPlan, profile_dataframe
    from drishtiiq.ui.state import build_demo_sales_dataframe

    df = build_demo_sales_dataframe()
    raw_pq = tmp_path / "demo.parquet"
    df.to_parquet(raw_pq, index=False)
    profile = profile_dataframe(df, dataset_name="demo_sales")
    duckdb_path = tmp_path / "drishtiiq.duckdb"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(TransformPlan(dataset_name="demo_sales", steps=[]).model_dump_json())

    import duckdb

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.register("_tmp_df", df)
        conn.execute("CREATE TABLE analytics_demo_sales AS SELECT * FROM _tmp_df")

    etl_res = ETLResult(
        dataset_id="demo_sales",
        raw_parquet_path=raw_pq,
        clean_parquet_path=raw_pq,
        analytics_parquet_path=raw_pq,
        duckdb_path=duckdb_path,
        duckdb_tables={"analytics": "analytics_demo_sales"},
        transform_plan_path=plan_path,
        transformation_log=[],
        validation_passed=True,
    )

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.ask_analyze import render_ask_page
init_session_state()
render_ask_page()
        """,
        default_timeout=20,
    )
    at.session_state["profile"] = profile
    at.session_state["raw_parquet_path"] = raw_pq
    at.session_state["analytics_df"] = df
    at.session_state["etl_result"] = etl_res
    at.run()
    assert not at.exception

    # Click first starter chip -> computes statistical summary (not 100 sample rows)
    chip0 = next(b for b in at.button if b.key == "btn_ask_chip_0")
    chip0.click().run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 1
    assert len(at.session_state["chat_history"][0]["df"]) == 1
    assert "total_rows" in at.session_state["chat_history"][0]["df"].columns

    # Ask a column-list question via chat_input
    at.chat_input[0].set_value("What columns are in this dataset?").run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 2
    assert "column" in at.session_state["chat_history"][1]["df"].columns

    # Clear chat button resets chat_history cleanly
    clear_btn = next(b for b in at.button if b.key == "btn_ask_clear")
    clear_btn.click().run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 0


def test_ask_analyze_handles_columns_name_and_skips_column_0_as_metric(tmp_path: Path) -> None:
    """`give me all columns name` returns schema even with a `Name` col and skips `column_0`."""
    import duckdb
    from streamlit.testing.v1 import AppTest

    from drishtiiq.data import ETLResult, TransformPlan, profile_dataframe

    df = pd.DataFrame(
        {
            "column_0": [0, 1, 2],
            "Brand": ["Dell", "Lenovo", "HP"],
            "Name": ["Dell Inspiron 15", "Lenovo Ideapad 3", "HP Pavilion 15"],
            "Price": [55000.0, 49900.0, 62000.0],
        }
    )
    raw_pq = tmp_path / "laptops.parquet"
    df.to_parquet(raw_pq, index=False)
    profile = profile_dataframe(df, dataset_name="laptops")
    duckdb_path = tmp_path / "laptops.duckdb"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(TransformPlan(dataset_name="laptops", steps=[]).model_dump_json())

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.register("_tmp_df", df)
        conn.execute("CREATE TABLE analytics_laptops AS SELECT * FROM _tmp_df")

    etl_res = ETLResult(
        dataset_id="laptops",
        raw_parquet_path=raw_pq,
        clean_parquet_path=raw_pq,
        analytics_parquet_path=raw_pq,
        duckdb_path=duckdb_path,
        duckdb_tables={"analytics": "analytics_laptops"},
        transform_plan_path=plan_path,
        transformation_log=[],
        validation_passed=True,
    )

    at = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.ask_analyze import render_ask_page
init_session_state()
render_ask_page()
        """,
        default_timeout=20,
    )
    at.session_state["profile"] = profile
    at.session_state["raw_parquet_path"] = raw_pq
    at.session_state["analytics_df"] = df
    at.session_state["etl_result"] = etl_res
    at.run()

    # Exact user phrasing that previously grouped by `Name` and summed `column_0`:
    at.chat_input[0].set_value("give me all columns name").run()
    assert not at.exception
    col_df = at.session_state["chat_history"][0]["df"]
    assert list(col_df["column"]) == ["column_0", "Brand", "Name", "Price"]

    # Combined categorical + numeric filter uses `Price`, NOT `column_0`
    at.chat_input[0].set_value("average price for brand lenovo under 60000").run()
    assert not at.exception
    sql_used = at.session_state["chat_history"][1]["sql"]
    assert '"Price"' in sql_used
    assert '"column_0"' not in sql_used
    ans_df = at.session_state["chat_history"][1]["df"]
    assert float(ans_df.iloc[0]["Price_avg"]) == pytest.approx(49900.0)
