"""End-to-end UI tests for DrishtiIQ's Streamlit multipage app in offline Demo Mode."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from drishtiiq.settings import get_settings


def _configure_temp_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point all DrishtiIQ file/DB paths to `tmp_path` and clear cached Settings."""
    monkeypatch.setenv("DRISHTIIQ_RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("DRISHTIIQ_CLEAN_DATA_DIR", str(tmp_path / "clean"))
    monkeypatch.setenv("DRISHTIIQ_ANALYTICS_DATA_DIR", str(tmp_path / "analytics"))
    monkeypatch.setenv("DRISHTIIQ_DASHBOARDS_DIR", str(tmp_path / "dashboards"))
    monkeypatch.setenv("DRISHTIIQ_DUCKDB_PATH", str(tmp_path / "drishtiiq.duckdb"))
    monkeypatch.setenv("DRISHTIIQ_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.delenv("DRISHTIIQ_LLM_API_KEY", raising=False)
    get_settings.cache_clear()


def test_app_entrypoint_loads_home_and_demo_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """app.py launches cleanly in Demo Mode and loads the sample sales dataset."""
    _configure_temp_storage(monkeypatch, tmp_path)
    app_path = Path("src/drishtiiq/ui/app.py").resolve()
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["demo_mode"] is True

    demo_btn = next(b for b in at.button if b.key == "btn_home_demo")
    demo_btn.click().run()

    assert not at.exception
    assert at.session_state["profile"] is not None
    assert at.session_state["profile"].row_count == 37
    assert len(at.metric) == 5


def test_multipage_workflow_in_demo_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All 6 pages execute cleanly in sequence with MockLLM and zero API keys."""
    _configure_temp_storage(monkeypatch, tmp_path)

    # 1. Home -> load sample demo
    at_home = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.home_upload import render_home_page
init_session_state()
render_home_page()
        """,
        default_timeout=15,
    )
    at_home.run()
    next(b for b in at_home.button if b.key == "btn_home_demo").click().run()
    assert not at_home.exception

    shared_keys = (
        "demo_mode",
        "dataset_id",
        "ingestion_result",
        "active_table_name",
        "raw_parquet_path",
        "raw_df",
        "profile",
        "user_goal",
    )
    saved_state = {k: at_home.session_state[k] for k in shared_keys}

    # 2. Understand -> analyze + save KPIs
    at_und = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.understand import render_understand_page
init_session_state()
render_understand_page()
        """,
        default_timeout=15,
    )
    for k, v in saved_state.items():
        at_und.session_state[k] = v
    at_und.run()
    next(b for b in at_und.button if b.key == "btn_run_understanding").click().run()
    assert not at_und.exception
    next(b for b in at_und.button if b.key == "btn_save_kpis").click().run()
    assert not at_und.exception
    assert len(at_und.session_state["approved_kpis"]) >= 1

    # 3. Clean Data -> propose & apply TransformPlan
    at_clean = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.clean_data import render_clean_page
init_session_state()
render_clean_page()
        """,
        default_timeout=15,
    )
    for k, v in saved_state.items():
        at_clean.session_state[k] = v
    at_clean.session_state["approved_kpis"] = at_und.session_state["approved_kpis"]
    at_clean.run()
    next(b for b in at_clean.button if b.key == "btn_propose_etl").click().run()
    assert not at_clean.exception
    next(b for b in at_clean.button if b.key == "btn_apply_etl").click().run()
    assert not at_clean.exception
    assert at_clean.session_state["etl_result"] is not None
    assert at_clean.session_state["clean_df"] is not None

    # 4. Ask & Analyze -> chat query + Add to dashboard
    at_ask = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.ask_analyze import render_ask_page
init_session_state()
render_ask_page()
        """,
        default_timeout=15,
    )
    for k, v in saved_state.items():
        at_ask.session_state[k] = v
    at_ask.session_state["etl_result"] = at_clean.session_state["etl_result"]
    at_ask.session_state["approved_kpis"] = at_und.session_state["approved_kpis"]
    at_ask.run()
    at_ask.chat_input[0].set_value("Show total revenue by region").run()
    assert not at_ask.exception
    assert len(at_ask.session_state["chat_history"]) == 1
    add_btn = next(b for b in at_ask.button if (b.key or "").startswith("btn_add_dash_"))
    add_btn.click().run()
    assert not at_ask.exception
    assert at_ask.session_state["dashboard_spec"] is not None
    assert any(
        v.visual_id.startswith("custom_") for v in at_ask.session_state["dashboard_spec"].visuals
    )

    # 5. Dashboard -> rendered strictly from DashboardSpec, Undo/Redo, Save/Load JSON
    at_dash = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
        """,
        default_timeout=15,
    )
    for k, v in saved_state.items():
        at_dash.session_state[k] = v
    at_dash.session_state["analytics_df"] = at_clean.session_state["analytics_df"]
    at_dash.session_state["etl_result"] = at_clean.session_state["etl_result"]
    at_dash.session_state["approved_kpis"] = at_und.session_state["approved_kpis"]
    at_dash.session_state["dashboard_spec"] = at_ask.session_state["dashboard_spec"]
    at_dash.session_state["dashboard_query_data"] = at_ask.session_state["dashboard_query_data"]
    at_dash.run()
    assert not at_dash.exception
    assert at_dash.session_state["dashboard_spec"] is not None
    assert len(at_dash.metric) >= 1

    # Global search creates an active-filter chip and Clear all filters resets it
    search_box = next(t for t in at_dash.text_input if t.key == "dash_global_search")
    search_box.set_value("North").run()
    assert not at_dash.exception
    assert any((b.key or "").startswith("chip_rm_") for b in at_dash.button)
    next(b for b in at_dash.button if b.key == "btn_clear_all_filters").click().run()
    assert not at_dash.exception
    assert at_dash.session_state["dashboard_filter_state"].to_active_chips() == []

    # Per-visual Expand / Collapse controls
    expand_btn = next(b for b in at_dash.button if (b.key or "").startswith("exp_"))
    expand_btn.click().run()
    assert not at_dash.exception
    assert at_dash.session_state["dashboard_expanded_visual_id"] is not None
    next(b for b in at_dash.button if (b.key or "").startswith("col_")).click().run()
    assert not at_dash.exception
    assert at_dash.session_state["dashboard_expanded_visual_id"] is None

    # Drill-down / Drill-up on date axis + Show Data + View SQL + Width resize + Remove/Undo
    dd_btn = next(b for b in at_dash.button if (b.key or "").startswith("dd_") and not b.disabled)
    dd_btn.click().run()
    assert not at_dash.exception
    du_btn = next(b for b in at_dash.button if (b.key or "").startswith("du_") and not b.disabled)
    du_btn.click().run()
    assert not at_dash.exception

    next(b for b in at_dash.button if (b.key or "").startswith("sdata_")).click().run()
    assert not at_dash.exception
    next(b for b in at_dash.button if (b.key or "").startswith("ssql_")).click().run()
    assert not at_dash.exception

    before_count = len(at_dash.session_state["dashboard_spec"].visuals)
    next(b for b in at_dash.button if (b.key or "").startswith("rm_")).click().run()
    assert not at_dash.exception
    assert len(at_dash.session_state["dashboard_spec"].visuals) == before_count - 1
    next(b for b in at_dash.button if b.key == "btn_dash_undo").click().run()
    assert len(at_dash.session_state["dashboard_spec"].visuals) == before_count

    # Regenerate Layout pushes old spec onto undo stack; Undo restores it
    prev_title = at_dash.session_state["dashboard_spec"].title
    next(b for b in at_dash.button if b.key == "btn_regen_dashboard").click().run()
    assert not at_dash.exception
    next(b for b in at_dash.button if b.key == "btn_save_dashboard_json").click().run()
    assert not at_dash.exception
    next(b for b in at_dash.button if b.key == "btn_dash_undo").click().run()
    assert not at_dash.exception
    assert at_dash.session_state["dashboard_spec"].title == prev_title
    next(b for b in at_dash.button if b.key == "btn_dash_redo").click().run()
    assert not at_dash.exception

    # 6. Export -> download buttons rendered cleanly
    at_exp = AppTest.from_string(
        """
from drishtiiq.ui.state import init_session_state
from drishtiiq.ui.pages.export_page import render_export_page
init_session_state()
render_export_page()
        """,
        default_timeout=15,
    )
    for k, v in saved_state.items():
        at_exp.session_state[k] = v
    at_exp.session_state["analytics_df"] = at_clean.session_state["analytics_df"]
    at_exp.session_state["dashboard_spec"] = at_dash.session_state["dashboard_spec"]
    at_exp.session_state["approved_kpis"] = at_und.session_state["approved_kpis"]
    at_exp.run()
    assert not at_exp.exception
