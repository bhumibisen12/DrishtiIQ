"""Security tests covering secrets handling, path traversal, upload limits, and SQL."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from datavora.config.settings import Settings
from datavora.etl import TransformPlan, run_pipeline
from datavora.export.powerbi import FolderPowerBIExporter
from datavora.ingestion import IngestionError, ingest_file
from datavora.report import ReportSpec
from datavora.sql_engine import SQLEngine, SQLValidationError, validate_sql


def test_settings_hides_api_key_in_repr() -> None:
    """API keys must never appear in Settings string representation."""
    settings = Settings(llm_api_key="sk-super-secret-value-12345")
    assert "sk-super-secret-value-12345" not in repr(settings)


def test_path_traversal_identifiers_stay_confined_to_root(tmp_path: Path) -> None:
    """Traversal strings like `../../evil` are sanitized and contained inside root dirs."""
    src_csv = tmp_path / "sample.csv"
    src_csv.write_text("id,val\n1,10\n", encoding="utf-8")

    raw_root = tmp_path / "raw"
    res = ingest_file(src_csv, dataset_id="../../etc/passwd", raw_root=raw_root)
    assert res.raw_dir.is_relative_to(raw_root.resolve())

    etl_res = run_pipeline(
        dataset_id="../../escape_ds",
        raw_parquet_path=res.tables["data"],
        transform_plan=TransformPlan(dataset_name="ds", steps=[]),
        clean_root=tmp_path / "clean",
        analytics_root=tmp_path / "analytics",
        duckdb_path=tmp_path / "datavora.duckdb",
    )
    assert etl_res.clean_parquet_path.is_relative_to((tmp_path / "clean").resolve())
    assert etl_res.analytics_parquet_path.is_relative_to((tmp_path / "analytics").resolve())

    exporter = FolderPowerBIExporter(folder_name="../../escape_pkg")
    pbi_res = exporter.export(
        tmp_path / "exports",
        {"../../evil_tbl": pd.DataFrame({"id": [1]})},
        ReportSpec(title="Safe", dataset_name="safe", visuals=[]),
    )
    assert pbi_res.package_dir.is_relative_to((tmp_path / "exports").resolve())


def test_upload_extension_and_size_guardrails(tmp_path: Path) -> None:
    """Disallowed extensions and oversized files are rejected."""
    exe_file = tmp_path / "payload.exe"
    exe_file.write_bytes(b"MZ1234")
    with pytest.raises(IngestionError, match="Unsupported file extension"):
        ingest_file(exe_file, raw_root=tmp_path / "raw")

    big_csv = tmp_path / "oversized.csv"
    big_csv.write_text("a,b\n" + ("1,2\n" * 50), encoding="utf-8")
    with pytest.raises(IngestionError, match="exceeds limit"):
        ingest_file(big_csv, raw_root=tmp_path / "raw", max_size_bytes=32)


@pytest.mark.parametrize(
    "bypass_sql",
    [
        "CALL pragma_database_list()",
        "EXPLAIN SELECT region FROM analytics_sales",
        "SUMMARIZE analytics_sales",
        "VALUES (1, 2)",
        "SELECT region FROM analytics_sales UNION SELECT secret_token FROM raw_sales",
        "SELECT (SELECT secret_token FROM raw_sales LIMIT 1) FROM analytics_sales",
        "SELECT region FROM analytics_sales WHERE secret_token = 'x'",
        "SELECT * FROM analytics_sales LIMIT -5",
    ],
)
def test_additional_sql_bypass_attempts_rejected(tmp_path: Path, bypass_sql: str) -> None:
    """Additional DuckDB command, scalar subquery, UNION, and LIMIT bypasses fail."""
    db_path = tmp_path / "sec.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE analytics_sales (region VARCHAR, revenue DOUBLE)")
        conn.execute("CREATE TABLE raw_sales (secret_token VARCHAR)")
    finally:
        conn.close()

    allowlist = {"analytics_sales": {"region", "revenue"}}
    with pytest.raises(SQLValidationError):
        validate_sql(bypass_sql, allowed_tables=allowlist, max_rows=100)

    engine = SQLEngine(duckdb_path=db_path, audit_db_path=tmp_path / "audit.db")
    with pytest.raises(SQLValidationError):
        engine.execute_sql(bypass_sql, allowed_tables=allowlist)
