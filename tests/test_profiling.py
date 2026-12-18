"""Tests for Datavora's deterministic profiling module."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from datavora.ingestion import ingest_file
from datavora.profiling import DatasetProfile, build_llm_summary, profile_dataframe, profile_parquet

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_profile_dataframe_metrics_outliers_and_primary_keys() -> None:
    """Profiling computes semantic types, stats, IQR outliers, duplicates, and PKs."""
    df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4", "ORD-5", "ORD-6"],
            "order_date": [
                "2026-01-01",
                "2026-01-05",
                "2026-01-10",
                "2026-01-15",
                "2026-01-20",
                "2026-02-01",
            ],
            "region": ["East", "East", "West", "West", "East", None],
            "revenue": [100.0, 105.0, 98.0, 102.0, 110.0, 9500.0],
            "notes": [
                "First standard order placed online",
                "Repeat customer order from portal",
                "Expedited shipping requested by buyer",
                "Discount coupon applied at checkout",
                "Normal fulfillment without any issues",
                "Large enterprise bulk purchase order",
            ],
        }
    )

    profile = profile_dataframe(df, dataset_name="orders", source_type="csv")
    assert isinstance(profile, DatasetProfile)
    assert profile.row_count == 6
    assert profile.column_count == 5
    assert profile.duplicate_row_count == 0
    assert "order_id" in profile.candidate_primary_keys
    assert "revenue" in profile.outlier_columns

    col_map = {c.name: c for c in profile.columns}
    assert col_map["order_id"].semantic_type == "id"
    assert col_map["order_date"].semantic_type == "date"
    assert col_map["order_date"].date_min is not None
    assert col_map["order_date"].date_max is not None
    assert col_map["region"].semantic_type == "category"
    assert col_map["region"].null_count == 1
    assert col_map["region"].null_pct == 16.67
    assert col_map["revenue"].semantic_type == "measure"
    assert col_map["revenue"].outlier_count == 1
    assert col_map["revenue"].mean is not None
    assert col_map["revenue"].std is not None
    assert col_map["notes"].semantic_type == "text"


def test_profile_messy_csv_via_ingestion_and_llm_summary(tmp_path: Path) -> None:
    """Ingesting and profiling messy CSV detects duplicates and produces compact LLM JSON."""
    ingestion = ingest_file(
        FIXTURES_DIR / "messy_sales.csv",
        dataset_id="messy_profile",
        raw_root=tmp_path / "raw",
    )
    profile = profile_parquet(
        ingestion.tables["data"],
        dataset_name=ingestion.dataset_id,
        source_type="csv",
    )

    assert profile.row_count == 6
    assert profile.duplicate_row_count == 1
    assert profile.duplicate_row_pct == 16.67
    assert profile.candidate_primary_keys == []

    summary_json = build_llm_summary(profile)
    parsed = json.loads(summary_json)
    assert parsed["dataset"] == "messy_profile"
    assert parsed["rows"] == 6
    assert parsed["dup_rows"] == 1
    assert len(parsed["columns"]) == 5
