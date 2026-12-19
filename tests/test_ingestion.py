"""Tests for DrishtiIQ's ingestion module."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from sqlalchemy import create_engine

from drishtiiq.data import IngestionError, ingest_database, ingest_file

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _create_multisheet_excel(target_path: Path) -> Path:
    """Create a multi-sheet Excel fixture with a banner row and an empty sheet."""
    wb = openpyxl.Workbook()
    ws_sales = wb.active
    assert ws_sales is not None
    ws_sales.title = "Monthly Sales"
    ws_sales.append(["ACME Corp Revenue Report"])
    ws_sales.append([])
    ws_sales.append(["order_id", "region", "amount"])
    ws_sales.append([1, "North", 100.0])
    ws_sales.append([2, "South", 250.5])

    ws_cust = wb.create_sheet("Customers")
    ws_cust.append(["customer_id", "segment"])
    ws_cust.append(["C01", "Enterprise"])
    ws_cust.append(["C02", "SMB"])

    wb.create_sheet("EmptyNotes")
    wb.save(target_path)
    return target_path


def test_ingest_messy_csv_autodetects_delimiter_header_and_writes_parquet(tmp_path: Path) -> None:
    """Messy CSV with banner lines and semicolon delimiter ingests cleanly to immutable Parquet."""
    raw_root = tmp_path / "data" / "raw"
    result = ingest_file(
        FIXTURES_DIR / "messy_sales.csv",
        dataset_id="messy_sales_01",
        raw_root=raw_root,
    )

    assert result.dataset_id == "messy_sales_01"
    assert result.source_type == "csv"
    assert result.metadata["delimiter"] == ";"
    assert result.metadata["header_row"] == 3
    parquet_path = result.tables["data"]
    assert parquet_path.exists()
    assert parquet_path.parent == raw_root.resolve() / "messy_sales_01"

    loaded = pd.read_parquet(parquet_path)
    assert list(loaded.columns) == [
        "order_id",
        "order_date",
        "customer_segment",
        "revenue",
        "notes",
    ]
    assert len(loaded) == 6


def test_ingest_cp1252_csv_autodetects_encoding(tmp_path: Path) -> None:
    """Non-UTF8 CSV encoded in cp1252 is decoded without errors."""
    csv_path = tmp_path / "latin_customers.csv"
    content = "id,city,spend\n1,São Paulo,120.5\n2,Zürich,85.0\n3,München,99.0\n"
    csv_path.write_bytes(content.encode("cp1252"))

    result = ingest_file(csv_path, dataset_id="cp1252_test", raw_root=tmp_path / "raw")
    df = pd.read_parquet(result.tables["data"])
    assert len(df) == 3
    assert "Zürich" in df["city"].tolist()


def test_ingest_multisheet_excel_and_skip_empty_sheets(tmp_path: Path) -> None:
    """Multi-sheet XLSX creates separate Parquet files per non-empty sheet."""
    xlsx_path = _create_multisheet_excel(tmp_path / "workbook.xlsx")
    result = ingest_file(xlsx_path, dataset_id="excel_multi", raw_root=tmp_path / "raw")

    assert result.source_type == "excel"
    assert set(result.tables.keys()) == {"Monthly_Sales", "Customers"}
    sales_df = pd.read_parquet(result.tables["Monthly_Sales"])
    cust_df = pd.read_parquet(result.tables["Customers"])
    assert list(sales_df.columns) == ["order_id", "region", "amount"]
    assert len(sales_df) == 2
    assert len(cust_df) == 2


def test_ingest_parquet_and_immutability_guard(tmp_path: Path) -> None:
    """Parquet ingestion writes raw copy and refuses overwriting an existing dataset_id."""
    src_parquet = tmp_path / "source.parquet"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_parquet(src_parquet, index=False)

    raw_root = tmp_path / "raw"
    result = ingest_file(src_parquet, dataset_id="immutable_ds", raw_root=raw_root)
    assert result.source_type == "parquet"
    assert result.tables["data"].exists()

    with pytest.raises(IngestionError, match="immutable"):
        ingest_file(src_parquet, dataset_id="immutable_ds", raw_root=raw_root)


def test_ingest_enforces_extension_allowlist_and_size_limit(tmp_path: Path) -> None:
    """Unsupported extensions and oversized files are rejected before ingestion."""
    bad_file = tmp_path / "script.txt"
    bad_file.write_text("hello,world\n1,2\n", encoding="utf-8")

    with pytest.raises(IngestionError, match="Unsupported file extension"):
        ingest_file(bad_file, raw_root=tmp_path / "raw")

    big_csv = tmp_path / "large.csv"
    big_csv.write_text("a,b\n" + ("1,2\n" * 100), encoding="utf-8")

    with pytest.raises(IngestionError, match="exceeds limit"):
        ingest_file(big_csv, raw_root=tmp_path / "raw", max_size_bytes=50)


def test_ingest_database_via_sqlalchemy(tmp_path: Path) -> None:
    """SQLAlchemy ingestion reflects tables and persists them as immutable Parquet."""
    db_path = tmp_path / "sample.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url)
    try:
        pd.DataFrame({"id": [1, 2, 3], "val": [10.0, 20.0, 30.0]}).to_sql(
            "metrics", con=engine, index=False
        )
    finally:
        engine.dispose()

    result = ingest_database(
        db_url, tables=["metrics"], dataset_id="sqlite_ds", raw_root=tmp_path / "raw"
    )
    assert result.source_type == "database"
    assert "metrics" in result.tables
    df = pd.read_parquet(result.tables["metrics"])
    assert len(df) == 3

    with pytest.raises(IngestionError, match="not found"):
        ingest_database(
            db_url,
            tables=["nonexistent_table"],
            dataset_id="sqlite_missing",
            raw_root=tmp_path / "raw",
        )


def test_ingest_headerless_csv_with_numeric_and_long_text_rows(tmp_path: Path) -> None:
    """Headerless CSV (row 0 has numbers/descriptions) generates column_0..N and keeps row 0."""
    csv_path = tmp_path / "laptops_no_header.csv"
    row0 = (
        "22,Lenovo,Lenovo Ideapad Gaming 3 15IHU6 (82K101PCIN) Laptop "
        "(15.6 Inch | Core i5 11th Gen),49900,Intel Core i5 (11th Gen),"
        "Intel,16 GB Expandable,8 GB,DDR4 RAM"
    )
    row1 = (
        "23,HP,HP Pavilion 15-eg2009TU Laptop,58990,Intel Core i5 (12th Gen),"
        "Intel,16 GB Expandable,8 GB,DDR4 RAM"
    )
    csv_path.write_text("\n".join([row0, row1]) + "\n", encoding="utf-8")

    result = ingest_file(csv_path, dataset_id="headerless_laptops", raw_root=tmp_path / "raw")
    assert result.metadata["has_header"] is False
    assert result.metadata["header_row"] is None

    df = pd.read_parquet(result.tables["data"])
    assert list(df.columns) == [f"column_{i}" for i in range(9)]
    assert len(df) == 2
    assert int(df.loc[0, "column_0"]) == 22
    assert df.loc[0, "column_1"] == "Lenovo"
    assert int(df.loc[0, "column_3"]) == 49900


def test_ingest_headerless_excel_and_explicit_header_override(tmp_path: Path) -> None:
    """Headerless XLSX generates column_0..N and explicit `has_header` overrides work."""
    xlsx_path = tmp_path / "headerless.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append([101, "North", 500.0])
    ws.append([102, "South", 750.0])
    wb.save(xlsx_path)

    res_auto = ingest_file(xlsx_path, dataset_id="xlsx_no_hdr", raw_root=tmp_path / "raw")
    assert res_auto.metadata["sheets"]["Sheet"]["has_header"] is False
    df_auto = pd.read_parquet(res_auto.tables["Sheet"])
    assert list(df_auto.columns) == ["column_0", "column_1", "column_2"]
    assert len(df_auto) == 2

    csv_text = tmp_path / "text_only_no_header.csv"
    csv_text.write_text("North,Electronics\nSouth,Software\n", encoding="utf-8")
    res_forced_none = ingest_file(
        csv_text, dataset_id="forced_no_hdr", raw_root=tmp_path / "raw", has_header=False
    )
    df_forced_none = pd.read_parquet(res_forced_none.tables["data"])
    assert list(df_forced_none.columns) == ["column_0", "column_1"]
    assert len(df_forced_none) == 2
