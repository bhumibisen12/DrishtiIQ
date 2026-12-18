"""Tests for DrishtiIQ's modular Power BI package exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from drishtiiq.ai.models import ColumnDescription, DatasetUnderstanding, SuggestedKPI
from drishtiiq.data import profile_dataframe
from drishtiiq.export.powerbi import (
    FolderPowerBIExporter,
    PowerBIPackageResult,
    export_powerbi_package_dir,
)
from drishtiiq.report import ReportSpec, build_fallback_report_spec


def test_export_powerbi_package_dir_creates_full_structure(tmp_path: Path) -> None:
    """Folder exporter creates powerbi_package/ with tables, dictionary, DAX, spec, and README."""
    orders_df = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-02-01"]),
            "region": ["North", "South", "North"],
            "revenue": [500.0, 750.0, 300.0],
            "cost": [200.0, 350.0, 120.0],
        }
    )
    customers_df = pd.DataFrame(
        {
            "customer_id": ["C1", "C2"],
            "segment": ["Enterprise", "SMB"],
        }
    )

    profile = profile_dataframe(orders_df, dataset_name="orders", source_type="csv")
    understanding = DatasetUnderstanding(
        business_domain="retail",
        column_descriptions=[
            ColumnDescription(column_name="revenue", description="Gross order revenue in USD."),
            ColumnDescription(column_name="region", description="Sales territory."),
        ],
    )
    kpis = [
        SuggestedKPI(
            name="Total Revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="overall",
        ),
        SuggestedKPI(
            name="Unique Orders",
            formula="Count distinct order_id",
            required_columns=["order_id"],
            grain="overall",
        ),
        SuggestedKPI(
            name="Margin Ratio",
            formula="Ratio of cost per revenue",
            required_columns=["cost", "revenue"],
            grain="overall",
        ),
    ]
    spec = build_fallback_report_spec(
        kpis, {"orders": orders_df}, "Revenue overview", dataset_name="orders"
    )

    result = export_powerbi_package_dir(
        tmp_path,
        tables={"orders": orders_df, "customers": customers_df},
        spec=spec,
        kpis=kpis,
        profile=profile,
        understanding=understanding,
    )

    assert isinstance(result, PowerBIPackageResult)
    assert result.package_dir == (tmp_path / "powerbi_package").resolve()
    assert not any(p.suffix == ".pbix" for p in result.package_dir.rglob("*"))

    # Parquet & CSV round-trips for both tables
    for tbl, expected_len in (("orders", 3), ("customers", 2)):
        pq = result.table_files[tbl]["parquet"]
        cs = result.table_files[tbl]["csv"]
        assert pq.is_file() and cs.is_file()
        assert len(pd.read_parquet(pq)) == expected_len
        assert len(pd.read_csv(cs)) == expected_len

    # Data dictionary enriched with descriptions & semantic types
    dict_entries = json.loads(result.data_dictionary_json_path.read_text(encoding="utf-8"))
    rev_entry = next(e for e in dict_entries if e["table"] == "orders" and e["column"] == "revenue")
    assert rev_entry["description"] == "Gross order revenue in USD."
    assert rev_entry["semantic_type"] == "measure"
    assert result.data_dictionary_csv_path.is_file()

    # measures.md includes DAX formulas for all approved KPIs
    measures_text = result.measures_path.read_text(encoding="utf-8")
    assert "Total Revenue = SUM('orders'[revenue])" in measures_text
    assert "Unique Orders = DISTINCTCOUNT('orders'[order_id])" in measures_text
    assert "Margin Ratio = DIVIDE(SUM('orders'[cost]), SUM('orders'[revenue]), 0)" in measures_text

    # report_spec.json round-trips cleanly
    restored_spec = ReportSpec.model_validate_json(
        result.report_spec_path.read_text(encoding="utf-8")
    )
    assert restored_spec == spec

    # README includes import & page instructions without claiming .pbix generation
    readme_text = result.readme_path.read_text(encoding="utf-8")
    assert "Power BI Desktop" in readme_text
    assert "does not" in readme_text and ".pbix" in readme_text
    assert "Page 1: Overview" in readme_text


def test_folder_exporter_requires_non_empty_tables(tmp_path: Path) -> None:
    """FolderPowerBIExporter rejects empty table mappings."""
    exporter = FolderPowerBIExporter()
    spec = ReportSpec(title="Empty", dataset_name="empty", visuals=[])
    with pytest.raises(ValueError, match="At least one table"):
        exporter.export(tmp_path, {}, spec)
