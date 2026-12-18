"""Regression tests for configurable UI DataFrame preview caps and full CSV download."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datavora.config.settings import get_settings
from datavora.etl import ETLResult, TransformPlan
from datavora.profiling import profile_dataframe
from datavora.report import DashboardSpec, ReportPage, VisualPosition, VisualSpec


def _large_df(n_rows: int = 250) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [f"ORD-{idx:04d}" for idx in range(n_rows)],
            "region": [["North", "South", "East", "West"][idx % 4] for idx in range(n_rows)],
            "revenue": [float(100 + idx * 10) for idx in range(n_rows)],
        }
    )


def test_ask_analyze_dataframe_preview_is_capped_with_full_csv_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """ask_analyze.py caps rendered st.dataframe rows and offers full CSV download."""
    df = _large_df(250)
    raw_pq = tmp_path / "raw.parquet"
    df.to_parquet(raw_pq, index=False)
    profile = profile_dataframe(df, dataset_name="big_sales")
    etl_res = ETLResult(
        dataset_id="big_sales",
        raw_parquet_path=raw_pq,
        clean_parquet_path=raw_pq,
        analytics_parquet_path=raw_pq,
        duckdb_path=tmp_path / "test.duckdb",
        duckdb_tables={"analytics": "analytics_big_sales"},
        transform_plan_path=tmp_path / "plan.json",
        transformation_log=[],
        validation_passed=True,
    )
    (tmp_path / "plan.json").write_text(
        TransformPlan(dataset_name="big_sales", steps=[]).model_dump_json(),
        encoding="utf-8",
    )

    try:
        monkeypatch.setenv("UI_PREVIEW_ROWS", "25")
        get_settings.cache_clear()

        at = AppTest.from_string(
            """
from datavora.ui.state import init_session_state
from datavora.ui.pages.ask_analyze import render_ask_page
init_session_state()
render_ask_page()
            """,
            default_timeout=20,
        )
        at.session_state["profile"] = profile
        at.session_state["raw_parquet_path"] = raw_pq
        at.session_state["etl_result"] = etl_res
        at.session_state["chat_history"] = [
            {
                "id": "q_1",
                "question": "List all orders",
                "sql": "SELECT * FROM analytics_big_sales",
                "df": df,
                "elapsed_ms": 1.2,
                "repaired": False,
                "error": None,
            }
        ]
        at.run()
        assert not at.exception
        assert len(at.dataframe) == 1
        assert len(at.dataframe[0].value) == 25
        assert any("Showing first 25 of 250 rows" in c.value for c in at.caption)
        dl_nodes = at.get("download_button")
        assert any(
            n.proto.label == "Download full CSV" and "dl_ask_csv_0_q_1" in n.proto.id
            for n in dl_nodes
        )
    finally:
        monkeypatch.delenv("UI_PREVIEW_ROWS", raising=False)
        get_settings.cache_clear()


def test_dashboard_show_data_preview_is_capped_with_full_csv_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dashboard.py caps 'Show Data' st.dataframe rows to UI_PREVIEW_ROWS (default 100)."""
    df = _large_df(250)
    profile = profile_dataframe(df, dataset_name="big_dash")
    vis = VisualSpec(
        visual_id="tbl_orders",
        title="Orders Table",
        chart_type="table",
        query_id="main",
        y_columns=["order_id", "region", "revenue"],
        position=VisualPosition(row=0, col=0, width=12, height=4),
    )
    spec = DashboardSpec(
        report_id="dash_cap",
        title="Cap Test",
        pages=[ReportPage(page_id="p1", title="P1", visual_ids=["tbl_orders"])],
        visuals=[vis],
    )

    get_settings.cache_clear()
    at = AppTest.from_string(
        """
from datavora.ui.state import init_session_state
from datavora.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
        """,
        default_timeout=20,
    )
    at.session_state["analytics_df"] = df
    at.session_state["profile"] = profile
    at.session_state["dashboard_spec"] = spec
    at.session_state["dashboard_query_data"] = {"main": df}
    at.session_state["dashboard_show_data"] = {"tbl_orders"}
    at.run()

    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 100
    assert any("Showing first 100 of 250 rows" in c.value for c in at.caption)
    dl_nodes = at.get("download_button")
    assert any(
        n.proto.label == "Download full CSV" and "dl_sdata_csv_tbl_orders" in n.proto.id
        for n in dl_nodes
    )
