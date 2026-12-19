"""Tests for DrishtiIQ's deterministic export module."""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from drishtiiq.ai.models import SuggestedKPI
from drishtiiq.export import (
    PDFRendererError,
    export_csv,
    export_html_report,
    export_parquet,
    export_pdf_report,
    export_powerbi_package,
    export_report_spec_json,
)
from drishtiiq.report import build_fallback_report_spec, render_report


def test_all_export_formats_produce_valid_artifacts() -> None:
    """HTML, PDF, Parquet, CSV, report_spec.json, and Power BI ZIP export cleanly."""
    df = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            "region": ["North", "South"],
            "revenue": [1200.0, 1850.5],
        }
    )
    kpis = [
        SuggestedKPI(
            name="total_revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="overall",
        )
    ]
    spec = build_fallback_report_spec(kpis, {"main": df}, "Sales summary", dataset_name="sales")
    rendered = render_report(spec, {"main": df})

    csv_bytes = export_csv(df)
    assert b"order_date,region,revenue" in csv_bytes

    parquet_bytes = export_parquet(df)
    restored_df = pd.read_parquet(io.BytesIO(parquet_bytes))
    assert len(restored_df) == 2

    spec_bytes = export_report_spec_json(spec)
    assert json.loads(spec_bytes.decode("utf-8"))["title"] == spec.title

    html_bytes = export_html_report(spec, rendered)
    html_text = html_bytes.decode("utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "Sales Analytics Report" in html_text
    assert 'class="dataset-link"' in html_text
    assert 'class="dataset-description"' in html_text
    assert 'data-single-a4="true"' in html_text
    assert "plotly" in html_text.lower()
    assert '<script src="https://cdn.plot.ly' not in html_text.lower()
    assert len(html_text) > 500_000  # bundled offline plotly.js included once

    zip_bytes = export_powerbi_package(spec, df, kpis=kpis)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "powerbi_package/tables/sales.parquet" in names
        assert "powerbi_package/tables/sales.csv" in names
        assert "powerbi_package/report_spec.json" in names
        assert "powerbi_package/data_dictionary.json" in names
        assert "powerbi_package/data_dictionary.csv" in names
        assert "powerbi_package/measures.md" in names
        assert "powerbi_package/README.md" in names
        assert not any(n.endswith(".pbix") for n in names)


@pytest.mark.pdf_browser
def test_export_pdf_report_renders_valid_pdf_via_browser() -> None:
    """`export_pdf_report` generates a valid PDF when headless Chromium/Edge is available."""
    df = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            "region": ["North", "South"],
            "revenue": [1200.0, 1850.5],
        }
    )
    kpis = [
        SuggestedKPI(
            name="total_revenue",
            formula="Sum of revenue",
            required_columns=["revenue"],
            grain="overall",
        )
    ]
    spec = build_fallback_report_spec(kpis, {"main": df}, "Sales summary", dataset_name="sales")
    pdf_bytes = export_pdf_report(spec, df, kpis=kpis)
    assert pdf_bytes.startswith(b"%PDF")


def test_export_pdf_raises_clear_error_when_browser_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing headless browser raises a descriptive `PDFRendererError`."""
    df = pd.DataFrame({"region": ["North"], "revenue": [100.0]})
    spec = build_fallback_report_spec([], {"main": df}, "Empty browser test", dataset_name="sales")

    def _raise_missing(*_args: object, **_kwargs: object) -> bytes:
        raise PDFRendererError("No headless Chromium/Chrome/Edge found.")

    monkeypatch.setattr("drishtiiq.export.exporter.render_html_to_pdf_bytes", _raise_missing)
    with pytest.raises(PDFRendererError, match="Chromium"):
        export_pdf_report(spec, df)
