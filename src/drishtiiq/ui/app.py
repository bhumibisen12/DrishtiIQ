"""Consolidated Streamlit frontend application for DrishtiIQ."""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from html import escape as html_escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from drishtiiq.ai import (  # noqa: E402
    CopilotChatTurn,
    KPIEdit,
    LLMClient,
    LLMError,
    MockLLM,
    apply_copilot_plan,
    create_llm_client,
    get_approved_kpis,
    plan_dashboard_edit,
    plan_transforms,
    review_kpis,
    understand_dataset,
)
from drishtiiq.ai.models import DatasetUnderstanding, SuggestedKPI  # noqa: E402
from drishtiiq.data import (  # noqa: E402
    DatasetProfile,
    ETLError,
    IngestionError,
    IngestionResult,
    TransformPlan,
    ingest_database,
    ingest_file,
    profile_parquet,
    run_pipeline,
)
from drishtiiq.data.models import ETLResult  # noqa: E402
from drishtiiq.export import (  # noqa: E402
    PDFRendererError,
    export_csv,
    export_html_report,
    export_parquet,
    export_pdf_report,
    export_powerbi_package,
    export_report_spec_json,
)
from drishtiiq.logging_setup import configure_logging, get_logger  # noqa: E402
from drishtiiq.report import (  # noqa: E402
    DATE_DRILL_HIERARCHY,
    MAX_DASHBOARD_HISTORY,
    SUPPORTED_TEMPLATE_IDS,
    SUPPORTED_THEME_IDS,
    DashboardHistory,
    DashboardSpec,
    DashboardValidationError,
    FilterChip,
    FilterState,
    GlobalFilterSpec,
    ReportPage,
    VisualPosition,
    VisualSpec,
    apply_drill_to_visual,
    apply_filter_state,
    apply_template,
    assign_grid_positions,
    build_dashboard_from_recommendations,
    build_dataset_description,
    build_fallback_dashboard_spec,
    build_filtered_duckdb_sql,
    build_report_snapshot,
    build_visual_sql,
    compute_kpi_period_delta,
    design_dashboard,
    extract_selection_values,
    format_kpi_delta,
    format_kpi_value,
    get_dashboard_template,
    get_dashboard_theme,
    list_saved_dashboards,
    load_dashboard_spec,
    partition_bento_visuals,
    prepare_visual_data,
    recommend_charts,
    render_dashboard,
    render_snapshot,
    render_visual,
    resolve_snapshot_pages,
    save_dashboard_spec,
    validate_dashboard_spec,
)
from drishtiiq.settings import get_settings  # noqa: E402
from drishtiiq.sql_engine import (  # noqa: E402
    SQLEngine,
    SQLExecutionError,
    SQLValidationError,
)
from drishtiiq.verification import VerificationResult, verify_chart_visual  # noqa: E402

logger = get_logger(__name__)

# ==============================================================================
# Shared Session State & Helpers (state.py)
# ==============================================================================

_DEFAULT_STATE: dict[str, Any] = {
    "demo_mode": True,
    "dataset_id": None,
    "ingestion_result": None,
    "active_table_name": None,
    "raw_parquet_path": None,
    "raw_df": None,
    "profile": None,
    "understanding": None,
    "approved_kpis": [],
    "user_goal": "Analyze revenue trends, regional performance, and category breakdown.",
    "transform_plan": None,
    "etl_result": None,
    "clean_df": None,
    "analytics_df": None,
    "chat_history": [],
    "copilot_history": [],
    "copilot_open": True,
    "dashboard_spec": None,
    "report_spec": None,
    "dashboard_history": None,
    "dashboard_query_data": {},
    "dashboard_filter_state": None,
    "dashboard_cross_filters": {},
    "dashboard_drill_levels": {},
    "dashboard_plot_gen": {},
    "dashboard_last_plot_sel": {},
    "dashboard_expanded_visual_id": None,
    "dashboard_show_data": set(),
    "dashboard_show_sql": set(),
    "report_used_fallback": False,
}


def init_session_state() -> None:
    """Initialize required DrishtiIQ session-state keys if absent."""
    settings = get_settings()
    for key, default in _DEFAULT_STATE.items():
        if key not in st.session_state:
            if isinstance(default, list | dict):
                st.session_state[key] = default.copy()
            elif key == "dashboard_history":
                st.session_state[key] = DashboardHistory(max_history=MAX_DASHBOARD_HISTORY)
            elif key == "dashboard_filter_state":
                st.session_state[key] = FilterState()
            elif key == "dashboard_show_data" or key == "dashboard_show_sql":
                st.session_state[key] = set()
            elif key == "demo_mode":
                has_key = bool(settings.llm_api_key and settings.llm_api_key != "your_api_key_here")
                st.session_state[key] = not has_key
            else:
                st.session_state[key] = default


def _get_history() -> DashboardHistory:
    """Return the active `DashboardHistory` manager stored in `st.session_state`."""
    hist = st.session_state.get("dashboard_history")
    if not isinstance(hist, DashboardHistory):
        hist = DashboardHistory(max_history=MAX_DASHBOARD_HISTORY)
        st.session_state["dashboard_history"] = hist
    return hist


def get_dashboard_spec() -> DashboardSpec | None:
    """Return the current `DashboardSpec` from `st.session_state`."""
    spec = st.session_state.get("dashboard_spec") or st.session_state.get("report_spec")
    return spec if isinstance(spec, DashboardSpec) else None


def set_dashboard_spec(
    new_spec: DashboardSpec | None,
    *,
    record_history: bool = True,
) -> DashboardSpec | None:
    """Update `st.session_state` with `new_spec`, pushing prior spec onto undo history."""
    if new_spec is None:
        st.session_state["dashboard_spec"] = None
        st.session_state["report_spec"] = None
        st.session_state["dashboard_history"] = DashboardHistory(max_history=MAX_DASHBOARD_HISTORY)
        st.session_state["dashboard_cross_filters"] = {}
        st.session_state["dashboard_drill_levels"] = {}
        return None

    current = get_dashboard_spec()
    if record_history:
        stored = _get_history().push_change(current, new_spec)
    else:
        stored = new_spec.model_copy(deep=True)

    st.session_state["dashboard_spec"] = stored
    st.session_state["report_spec"] = stored
    return stored


def undo_dashboard() -> bool:
    """Revert `dashboard_spec` to the previous snapshot in undo history."""
    current = get_dashboard_spec()
    if current is None:
        return False
    restored = _get_history().undo(current)
    if restored is None:
        return False
    st.session_state["dashboard_spec"] = restored
    st.session_state["report_spec"] = restored
    return True


def redo_dashboard() -> bool:
    """Re-apply the next snapshot from the redo stack."""
    current = get_dashboard_spec()
    if current is None:
        return False
    restored = _get_history().redo(current)
    if restored is None:
        return False
    st.session_state["dashboard_spec"] = restored
    st.session_state["report_spec"] = restored
    return True


def get_filter_state() -> FilterState:
    """Return the active `FilterState` from `st.session_state`."""
    state = st.session_state.get("dashboard_filter_state")
    if not isinstance(state, FilterState):
        state = FilterState()
        st.session_state["dashboard_filter_state"] = state
    return state


def sync_slicer_widgets_to_filter_state(state: FilterState) -> None:
    """Clear or synchronize Streamlit global slicer widgets to match `state`."""
    st.session_state["dash_global_search"] = state.search_query
    for key in list(st.session_state.keys()):
        if key.startswith("slicer_date_"):
            col = key[len("slicer_date_") :]
            if col not in state.date_ranges:
                st.session_state.pop(key, None)
        elif key.startswith("slicer_cat_"):
            col = key[len("slicer_cat_") :]
            if col in state.categories:
                st.session_state[key] = list(state.categories[col])
            else:
                st.session_state.pop(key, None)
        elif key.startswith("slicer_sel_"):
            col = key[len("slicer_sel_") :]
            vals = state.categories.get(col)
            if vals:
                st.session_state[key] = str(vals[0])
            else:
                st.session_state.pop(key, None)
        elif key.startswith("slicer_num_"):
            col = key[len("slicer_num_") :]
            if col in state.numeric_ranges:
                st.session_state[key] = tuple(state.numeric_ranges[col])
            else:
                st.session_state.pop(key, None)


def bump_plot_generations(visual_ids: list[str] | None = None) -> None:
    """Increment Plotly chart generation counters so browser selection state resets."""
    gens: dict[str, int] = dict(st.session_state.get("dashboard_plot_gen", {}))
    last_sel: dict[str, list[str]] = dict(st.session_state.get("dashboard_last_plot_sel", {}))
    targets = (
        visual_ids if visual_ids is not None else list(set(gens.keys()) | set(last_sel.keys()))
    )
    for vid in targets:
        gens[vid] = gens.get(vid, 0) + 1
        last_sel.pop(vid, None)
    st.session_state["dashboard_plot_gen"] = gens
    st.session_state["dashboard_last_plot_sel"] = last_sel


def set_filter_state(new_state: FilterState, *, sync_widgets: bool = True) -> FilterState:
    """Store an updated `FilterState` in `st.session_state`."""
    st.session_state["dashboard_filter_state"] = new_state
    if sync_widgets:
        st.session_state["_pending_slicer_sync"] = True
    return new_state


def can_undo_dashboard() -> bool:
    """Return True when undo history has at least one snapshot."""
    return _get_history().can_undo()


def can_redo_dashboard() -> bool:
    """Return True when redo history has at least one snapshot."""
    return _get_history().can_redo()


def get_active_llm_client() -> LLMClient:
    """Return `MockLLM` in demo mode (or when unconfigured), else `ProviderLLMClient`."""
    settings = get_settings()
    if st.session_state.get("demo_mode", True):
        return MockLLM(max_retries=settings.llm_max_retries)
    return create_llm_client(settings, offline_demo=False)


@st.cache_resource(show_spinner=False)
def get_cached_sql_engine(duckdb_path_str: str, audit_db_path_str: str) -> SQLEngine:
    """Return a cached `SQLEngine` resource bound to the DuckDB and SQLite audit paths."""
    return SQLEngine(
        duckdb_path=Path(duckdb_path_str),
        audit_db_path=Path(audit_db_path_str),
    )


@st.cache_data(show_spinner=False)
def build_demo_sales_dataframe() -> pd.DataFrame:
    """Generate a deterministic sample sales dataset for zero-key demo mode."""
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Software", "Services"]
    channels = ["Online", "Direct", "Partner"]
    rows: list[dict[str, Any]] = []

    for month in range(1, 7):
        for idx in range(6):
            region = regions[(month + idx) % len(regions)]
            category = categories[(month + idx * 2) % len(categories)]
            channel = channels[idx % len(channels)]
            units = 5 + ((month * 3 + idx * 2) % 20)
            unit_price = (
                120.0 if category == "Software" else (85.0 if category == "Services" else 210.0)
            )
            rows.append(
                {
                    "order_id": f"ORD-{month:02d}{idx:02d}",
                    "order_date": f"2026-{month:02d}-{(idx * 4 + 2):02d}",
                    "region": f"  {region} " if idx % 3 == 0 else region,
                    "category": category,
                    "channel": channel,
                    "units": units,
                    "revenue": round(float(units * unit_price), 2),
                }
            )

    rows.append(dict(rows[0]))
    return pd.DataFrame(rows)


def set_ingested_dataset(
    ingestion: IngestionResult,
    table_name: str,
) -> None:
    """Store newly ingested dataset metadata and profile, resetting downstream artifacts."""
    parquet_path = ingestion.tables[table_name]
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    profile = profile_parquet(
        parquet_path,
        dataset_name=ingestion.dataset_id,
        source_type=ingestion.source_type,
    )

    st.session_state["dataset_id"] = ingestion.dataset_id
    st.session_state["ingestion_result"] = ingestion
    st.session_state["active_table_name"] = table_name
    st.session_state["raw_parquet_path"] = parquet_path
    st.session_state["raw_df"] = df
    st.session_state["profile"] = profile

    st.session_state["understanding"] = None
    st.session_state["approved_kpis"] = []
    st.session_state["transform_plan"] = None
    st.session_state["etl_result"] = None
    st.session_state["clean_df"] = None
    st.session_state["analytics_df"] = None
    st.session_state["chat_history"] = []
    st.session_state["copilot_history"] = []
    st.session_state["dashboard_query_data"] = {}
    st.session_state["dashboard_filter_state"] = FilterState()
    st.session_state["dashboard_plot_gen"] = {}
    st.session_state["dashboard_last_plot_sel"] = {}
    st.session_state["dashboard_expanded_visual_id"] = None
    st.session_state["dashboard_show_data"] = set()
    st.session_state["dashboard_show_sql"] = set()
    set_dashboard_spec(None, record_history=False)
    st.session_state["report_used_fallback"] = False


def load_demo_sales_into_state() -> DatasetProfile:
    """Ingest and profile the built-in sample sales dataset into `st.session_state`."""
    demo_df = build_demo_sales_dataframe()
    dataset_id = f"demo_sales_{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "sample_sales.csv"
        demo_df.to_csv(csv_path, index=False)
        ingestion = ingest_file(csv_path, dataset_id=dataset_id)

    set_ingested_dataset(ingestion, table_name="data")
    st.session_state["demo_mode"] = True
    logger.info(f"Loaded sample sales dataset '{dataset_id}' into session state")
    profile: DatasetProfile = st.session_state["profile"]
    return profile


def compute_data_quality_score(profile: DatasetProfile) -> float:
    """Compute a deterministic 0-100 data-quality score from nulls and duplicates."""
    if not profile.columns:
        return 100.0
    avg_null_pct = sum(c.null_pct for c in profile.columns) / len(profile.columns)
    dup_penalty = profile.duplicate_row_pct * 0.5
    score = max(0.0, min(100.0, 100.0 - avg_null_pct - dup_penalty))
    return round(score, 1)


def get_working_dataframe() -> pd.DataFrame | None:
    """Return the most refined available DataFrame (`analytics` -> `clean` -> `raw`)."""
    for key in ("analytics_df", "clean_df", "raw_df"):
        df = st.session_state.get(key)
        if isinstance(df, pd.DataFrame):
            return df
    return None


def get_typed_state() -> tuple[
    DatasetProfile | None,
    DatasetUnderstanding | None,
    list[SuggestedKPI],
    TransformPlan | None,
    ETLResult | None,
    DashboardSpec | None,
]:
    """Return strongly-typed workflow objects from `st.session_state`."""
    return (
        st.session_state.get("profile"),
        st.session_state.get("understanding"),
        st.session_state.get("approved_kpis", []),
        st.session_state.get("transform_plan"),
        st.session_state.get("etl_result"),
        get_dashboard_spec(),
    )


# ==============================================================================
# Dashboard Copilot Panel (components/copilot.py)
# ==============================================================================

COPILOT_EXAMPLE_CHIPS: tuple[str, ...] = (
    "Add a pie chart of sales by region",
    "Make it dark theme",
    "Change revenue chart to area",
    "Filter to 2025 only",
    "Remove the table",
    "Show top 5 products",
    "Rename title to Q4 Review",
    "Make the line chart bigger",
    "Undo",
)


def _run_copilot_message(
    user_message: str,
    spec: DashboardSpec,
    df: pd.DataFrame,
    profile: DatasetProfile,
    query_data_map: Mapping[str, pd.DataFrame],
) -> None:
    """Plan, deterministically execute, validate, and record a Copilot message."""
    cleaned = user_message.strip()
    if not cleaned:
        return

    schema = {str(col): str(df[col].dtype) for col in df.columns}
    etl_result = st.session_state.get("etl_result")
    sql_engine = None
    analytics_table = None
    if etl_result is not None:
        duckdb_path = str(etl_result.duckdb_path)
        audit_db_path = str(etl_result.duckdb_path.parent / "audit.db")
        sql_engine = get_cached_sql_engine(duckdb_path, audit_db_path)
        analytics_table = etl_result.duckdb_tables.get("analytics")

    plan = plan_dashboard_edit(
        cleaned,
        spec,
        schema,
        llm_client=get_active_llm_client(),
    )
    result = apply_copilot_plan(
        plan,
        spec,
        get_filter_state(),
        df,
        profile=profile,
        query_data=query_data_map,
        sql_engine=sql_engine,
        analytics_table=analytics_table,
        dataset_id=st.session_state.get("dataset_id"),
    )

    spec_changed = False
    undoable = False
    summary_text = result.summary

    if result.undo_requested:
        ok = undo_dashboard()
        summary_text = "Reverted the last dashboard change." if ok else "Nothing left to undo."
        undoable = can_undo_dashboard()
    elif result.redo_requested:
        ok = redo_dashboard()
        summary_text = "Re-applied the undone change." if ok else "Nothing left to redo."
        undoable = can_undo_dashboard()
    else:
        if result.new_filter_state is not None and result.new_filter_state != get_filter_state():
            set_filter_state(result.new_filter_state)
        if result.applied and result.new_spec is not None and result.new_spec != spec:
            set_dashboard_spec(result.new_spec, record_history=True)
            spec_changed = True
            undoable = can_undo_dashboard()

    history: list[CopilotChatTurn] = list(st.session_state.get("copilot_history", []))
    history.append(CopilotChatTurn(role="user", message=cleaned))
    history.append(
        CopilotChatTurn(
            role="assistant",
            message=summary_text,
            summary=summary_text,
            applied=bool(result.applied or result.undo_requested or result.redo_requested),
            can_undo=bool(spec_changed and undoable),
            clarifying_question=result.clarifying_question,
            executed_sql=result.executed_sql,
            result_df=result.result_df,
        )
    )
    st.session_state["copilot_history"] = history
    logger.info(f"Copilot processed message '{cleaned}' (applied={result.applied})")


def render_copilot_panel(
    spec: DashboardSpec,
    df: pd.DataFrame,
    profile: DatasetProfile,
    query_data_map: Mapping[str, pd.DataFrame],
) -> None:
    """Render the docked right-side Dashboard Copilot panel."""
    with st.container(border=True):
        st.markdown("### 🤖 Dashboard Copilot")
        st.caption("Edit visuals, themes, filters, or ask data questions in plain English.")

        st.caption("Quick examples:")
        chip_cols = st.columns(2)
        for idx, chip in enumerate(COPILOT_EXAMPLE_CHIPS):
            if chip_cols[idx % 2].button(
                chip,
                key=f"copilot_chip_{idx}",
                width="stretch",
            ):
                _run_copilot_message(chip, spec, df, profile, query_data_map)
                st.rerun()

        history: list[CopilotChatTurn] = list(st.session_state.get("copilot_history", []))
        if history:
            with st.container(height=280):
                for t_idx, turn in enumerate(history):
                    if turn.role == "user":
                        with st.chat_message("user"):
                            st.write(turn.message)
                    else:
                        with st.chat_message("assistant"):
                            if turn.clarifying_question:
                                st.warning(turn.clarifying_question)
                            elif turn.applied:
                                st.success(turn.message)
                            else:
                                st.info(turn.message)

                            if turn.result_df is not None and not turn.result_df.empty:
                                st.dataframe(turn.result_df.head(8), width="stretch")
                            if turn.executed_sql:
                                with st.expander("View validated SQL", expanded=False):
                                    st.code(turn.executed_sql, language="sql")

                            if (
                                turn.can_undo
                                and can_undo_dashboard()
                                and st.button(
                                    "↩ Undo this change",
                                    key=f"copilot_undo_{t_idx}",
                                )
                            ):
                                undo_dashboard()
                                st.rerun()

        with st.form("copilot_input_form", clear_on_submit=True):
            prompt = st.text_input(
                "Ask Copilot to edit or explain",
                placeholder="e.g., Add a pie chart of sales by region",
                key="copilot_prompt_input",
            )
            submitted = st.form_submit_button(
                "Apply",
                width="stretch",
                key="copilot_send_btn",
            )
            if submitted and prompt.strip():
                _run_copilot_message(prompt, spec, df, profile, query_data_map)
                st.rerun()


# ==============================================================================
# Page 1: Home / Upload (pages/home_upload.py)
# ==============================================================================


def _render_file_upload_tab() -> None:
    """Render drag-and-drop CSV/XLSX/Parquet upload workflow."""
    uploaded = st.file_uploader(
        "Upload a dataset (CSV, Excel .xlsx, or Parquet)",
        type=["csv", "xlsx", "parquet"],
        accept_multiple_files=False,
        key="home_file_uploader",
    )
    if uploaded is None:
        return

    header_choice = st.radio(
        "Header Row",
        options=["Auto-detect", "First row is header", "No header (generate column_0...)"],
        horizontal=True,
        key="home_header_mode",
    )
    has_header_opt: bool | None = (
        True
        if header_choice == "First row is header"
        else False
        if header_choice.startswith("No header")
        else None
    )

    if st.button("Ingest Uploaded File", type="primary", key="btn_ingest_upload"):
        settings = get_settings()
        if uploaded.size > settings.max_file_size_bytes:
            st.error(
                f"Uploaded file exceeds maximum allowed size ({settings.max_file_size_mb} MB)."
            )
            return
        suffix = Path(uploaded.name).suffix.lower()
        dataset_id = f"{Path(uploaded.name).stem[:24]}_{uuid.uuid4().hex[:6]}"
        with st.spinner("Ingesting and profiling uploaded dataset..."):
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / f"upload{suffix}"
                    tmp_path.write_bytes(uploaded.getvalue())
                    result = ingest_file(tmp_path, dataset_id=dataset_id, has_header=has_header_opt)
                first_table = next(iter(result.tables.keys()))
                set_ingested_dataset(result, table_name=first_table)
                st.success(
                    f"Ingested `{uploaded.name}` into immutable raw Parquet "
                    f"(`{result.dataset_id}`)."
                )
            except IngestionError as exc:
                logger.warning(f"File upload ingestion error: {exc}")
                st.error(f"Ingestion failed: {exc}")
            except Exception as exc:
                logger.exception("Unexpected error during file upload ingestion")
                st.error(f"Unexpected error during ingestion: {exc}")


def _render_database_tab() -> None:
    """Render SQLAlchemy database connection form."""
    with st.form("db_connection_form"):
        db_url = st.text_input(
            "SQLAlchemy Connection URL",
            placeholder="sqlite:///path/to/database.db or postgresql+psycopg2://...",
        )
        tables_raw = st.text_input(
            "Table names (optional, comma-separated; leave blank to inspect all)",
            placeholder="orders, customers",
        )
        row_limit = st.number_input(
            "Row limit per table", min_value=1, max_value=100_000, value=10_000
        )
        submitted = st.form_submit_button("Connect & Ingest", type="primary")

    if submitted:
        if not db_url.strip():
            st.error("Please enter a valid SQLAlchemy URL.")
            return
        tables = [t.strip() for t in tables_raw.split(",") if t.strip()] or None
        with st.spinner("Connecting to database and extracting tables..."):
            try:
                result = ingest_database(
                    db_url.strip(),
                    tables=tables,
                    row_limit=int(row_limit),
                )
                first_table = next(iter(result.tables.keys()))
                set_ingested_dataset(result, table_name=first_table)
                st.success(f"Ingested {len(result.tables)} table(s) as `{result.dataset_id}`.")
            except IngestionError as exc:
                logger.warning(f"Database ingestion error: {exc}")
                st.error(f"Database ingestion failed: {exc}")
            except Exception:
                logger.exception("Unexpected error during database ingestion")
                st.error("Unexpected database connection error. Check logs for details.")


def render_home_page() -> None:
    """Render the Home / Upload Streamlit page."""
    st.title("DrishtiIQ — Upload & Profile")
    st.caption("Ingest CSV, Excel, Parquet, or SQL databases into immutable raw Parquet storage.")

    col_demo, _ = st.columns([1, 3])
    with col_demo:
        if st.button("Load Sample Sales Demo", type="secondary", key="btn_home_demo"):
            with st.spinner("Loading sample sales dataset..."):
                profile = load_demo_sales_into_state()
            st.success(f"Demo dataset `{profile.dataset_name}` loaded ({profile.row_count} rows).")

    tab_file, tab_db = st.tabs(["Upload File", "Connect Database"])
    with tab_file:
        _render_file_upload_tab()
    with tab_db:
        _render_database_tab()

    ingestion = st.session_state.get("ingestion_result")
    profile = st.session_state.get("profile")
    raw_df = st.session_state.get("raw_df")

    if ingestion is not None and len(ingestion.tables) > 1:
        table_choices = list(ingestion.tables.keys())
        current_table = st.session_state.get("active_table_name", table_choices[0])
        selected = st.selectbox(
            "Select sheet / table",
            options=table_choices,
            index=table_choices.index(current_table) if current_table in table_choices else 0,
        )
        if selected != current_table:
            set_ingested_dataset(ingestion, table_name=selected)
            st.rerun()

    if profile is None or not isinstance(raw_df, pd.DataFrame):
        st.info("Upload a file, connect a database, or click **Load Sample Sales Demo** to begin.")
        return

    _render_home_summary(profile, raw_df)


def build_profile_display_dataframe(profile: DatasetProfile) -> pd.DataFrame:
    """Build an Arrow-safe profiling summary DataFrame with consistent scalar types."""
    rows = [
        {
            "Column": str(c.name),
            "Dtype": str(c.dtype),
            "Semantic": str(c.semantic_type),
            "Null %": float(c.null_pct),
            "Unique": int(c.unique_count or 0),
            "Min": "" if c.min_value is None else str(c.min_value),
            "Max": "" if c.max_value is None else str(c.max_value),
            "Mean": None if c.mean is None else float(c.mean),
            "Outliers (IQR)": int(c.outlier_count),
        }
        for c in profile.columns
    ]
    return pd.DataFrame(rows)


def _render_home_summary(profile: DatasetProfile, raw_df: pd.DataFrame) -> None:
    st.divider()
    quality_score = compute_data_quality_score(profile)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{profile.row_count:,}")
    m2.metric("Columns", f"{profile.column_count:,}")
    m3.metric("Duplicate Rows", f"{profile.duplicate_row_count:,} ({profile.duplicate_row_pct}%)")
    m4.metric("Candidate PKs", ", ".join(profile.candidate_primary_keys) or "None")
    m5.metric("Data Quality Score", f"{quality_score}%")
    st.progress(int(round(quality_score)))

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(50), width="stretch")

    st.subheader("Column Profiling Summary")
    st.dataframe(build_profile_display_dataframe(profile), width="stretch")

    _render_visual_gallery(profile, raw_df)


def _render_visual_gallery(profile: DatasetProfile, df: pd.DataFrame) -> None:
    """Render deterministic chart thumbnails with checkboxes and dashboard actions."""
    st.divider()
    st.subheader("Visual Gallery (Deterministic Recommendations)")
    recommendations = recommend_charts(profile, query_id="main")
    if not recommendations:
        st.info("No recommended charts could be generated for this dataset.")
        return

    st.caption(
        f"Generated {len(recommendations)} ranked visuals from schema & semantic types "
        "(top 12 selected by default)."
    )

    gallery_spec = DashboardSpec(
        report_id=f"gallery_{profile.dataset_name}",
        title="Visual Gallery Preview",
        dataset_name=profile.dataset_name,
        visuals=[rec.visual for rec in recommendations],
    )
    rendered_by_id = {
        rv.spec.visual_id: rv.figure for rv in render_dashboard(gallery_spec, {"main": df})
    }

    selected_visuals = []
    for row_start in range(0, len(recommendations), 3):
        cols = st.columns(3)
        for offset, rec in enumerate(recommendations[row_start : row_start + 3]):
            with cols[offset]:
                checked = st.checkbox(
                    f"[{rec.score}/100] {rec.visual.title}",
                    value=rec.selected_by_default,
                    key=f"gallery_chk_{profile.dataset_name}_{rec.recommendation_id}",
                )
                fig = rendered_by_id.get(rec.visual.visual_id)
                if fig is not None:
                    fig.update_layout(height=230, margin={"l": 10, "r": 10, "t": 36, "b": 10})
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.caption(f"Preview unavailable ({rec.visual.chart_type})")
                st.caption(rec.reason)
                if checked:
                    selected_visuals.append(rec.visual)

    btn_add, btn_auto, _ = st.columns([1.5, 1.5, 3])
    with btn_add:
        if st.button("Add selected to dashboard", type="primary", key="btn_gallery_add_selected"):
            if not selected_visuals:
                st.warning("Select at least one chart in the Visual Gallery.")
            else:
                try:
                    current = get_dashboard_spec()
                    if current is None:
                        spec = build_dashboard_from_recommendations(selected_visuals, profile)
                    else:
                        by_id = {v.visual_id: v for v in current.visuals}
                        for vis in selected_visuals:
                            by_id[vis.visual_id] = vis
                        merged = assign_grid_positions(list(by_id.values()))
                        pages = (
                            [
                                current.pages[0].model_copy(
                                    update={"visual_ids": [v.visual_id for v in merged]}
                                ),
                                *current.pages[1:],
                            ]
                            if current.pages
                            else [
                                ReportPage(
                                    page_id="overview",
                                    title="Overview",
                                    visual_ids=[v.visual_id for v in merged],
                                )
                            ]
                        )
                        spec = current.model_copy(update={"visuals": merged, "pages": pages})
                    validated = validate_dashboard_spec(spec, {"main": df})
                    set_dashboard_spec(validated, record_history=True)
                    st.success(f"Added {len(selected_visuals)} chart(s) to DashboardSpec.")
                except DashboardValidationError as exc:
                    logger.warning(f"Visual Gallery add error: {exc}")
                    st.error(f"Could not add selected visuals: {exc}")

    with btn_auto:
        if st.button("Auto-build dashboard", type="secondary", key="btn_gallery_auto_build"):
            chosen = selected_visuals or [r.visual for r in recommendations[:12]]
            try:
                spec = build_dashboard_from_recommendations(chosen, profile)
                validated = validate_dashboard_spec(spec, {"main": df})
                set_dashboard_spec(validated, record_history=True)
                st.success(
                    f"Auto-built DashboardSpec with {len(validated.visuals)} visuals. "
                    "Open **5. Dashboard** to view."
                )
            except DashboardValidationError as exc:
                logger.warning(f"Visual Gallery auto-build error: {exc}")
                st.error(f"Auto-build failed: {exc}")


# ==============================================================================
# Page 2: Understand (pages/understand.py)
# ==============================================================================


def render_understand_page() -> None:
    """Render the Understand Streamlit page."""
    st.title("Understand Dataset & Approve KPIs")
    profile = st.session_state.get("profile")
    if profile is None:
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    user_goal = st.text_area(
        "Business Goal Prompt",
        value=st.session_state.get("user_goal", ""),
        height=90,
        placeholder="Describe what business questions or KPIs matter most...",
    )
    st.session_state["user_goal"] = user_goal

    if st.button("Analyze Dataset with AI", type="primary", key="btn_run_understanding"):
        if not user_goal.strip():
            st.error("Please enter a business goal prompt.")
        else:
            with st.spinner("Interpreting dataset profile summary..."):
                try:
                    client = get_active_llm_client()
                    understanding = understand_dataset(profile, user_goal, llm_client=client)
                    st.session_state["understanding"] = understanding
                    st.session_state["approved_kpis"] = get_approved_kpis(understanding)
                    st.success("Dataset understanding generated.")
                except (LLMError, ValueError) as exc:
                    logger.warning(f"Understand page AI error: {exc}")
                    st.error(f"AI understanding failed: {exc}")

    understanding = st.session_state.get("understanding")
    if understanding is None:
        st.info("Enter your business goal above and click **Analyze Dataset with AI**.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Business Domain", understanding.business_domain)
    c2.metric("Recommended Date Axis", understanding.recommended_date_column or "None")
    c3.metric("Dimensions", ", ".join(understanding.recommended_dimensions) or "None")

    if understanding.business_summary:
        st.info(understanding.business_summary)

    if understanding.data_quality_warnings:
        with st.expander("Data Quality Warnings", expanded=True):
            for warn in understanding.data_quality_warnings:
                st.warning(warn)

    if understanding.clarifying_questions:
        with st.expander("Clarifying Questions"):
            for question in understanding.clarifying_questions:
                st.write(f"- {question}")

    if understanding.column_descriptions:
        st.subheader("Column Meanings")
        col_names = [d.column_name for d in understanding.column_descriptions]
        if any(name.strip().lstrip("+-").replace(".", "", 1).isdigit() for name in col_names):
            st.warning(
                "Some column names look like raw numeric row values. If your file lacks a header "
                "row, re-upload on **Home / Upload** with **No header (generate column_0...)**."
            )
        desc_df = pd.DataFrame(
            [
                {"Column": d.column_name, "Description": d.description}
                for d in understanding.column_descriptions
            ]
        )
        st.dataframe(desc_df, width="stretch")

    st.subheader("Suggested KPIs (Review & Edit)")
    if not understanding.suggested_kpis:
        st.info("No KPIs were suggested.")
        return

    edits: list[KPIEdit] = []
    for idx, kpi in enumerate(understanding.suggested_kpis):
        col_chk, col_name, col_formula, col_grain = st.columns([0.8, 2.2, 3.0, 2.0])
        checked = col_chk.checkbox("Approve", value=kpi.approved, key=f"kpi_chk_{idx}_{kpi.name}")
        new_name = col_name.text_input("KPI Name", value=kpi.name, key=f"kpi_name_{idx}_{kpi.name}")
        col_formula.text_input(
            "Plain-Word Formula",
            value=kpi.formula,
            disabled=True,
            key=f"kpi_formula_{idx}_{kpi.name}",
        )
        col_grain.text_input(
            "Grain",
            value=kpi.grain,
            disabled=True,
            key=f"kpi_grain_{idx}_{kpi.name}",
        )
        if checked:
            if new_name.strip() and new_name.strip() != kpi.name:
                edits.append(KPIEdit(action="edit", target_name=kpi.name, name=new_name.strip()))
            else:
                edits.append(KPIEdit(action="approve", target_name=kpi.name))
        else:
            edits.append(KPIEdit(action="reject", target_name=kpi.name))

    if st.button("Save Approved KPIs", type="primary", key="btn_save_kpis"):
        try:
            reviewed = review_kpis(
                understanding,
                edits=edits,
                valid_columns={c.name for c in profile.columns},
            )
            st.session_state["understanding"] = reviewed
            approved = get_approved_kpis(reviewed)
            st.session_state["approved_kpis"] = approved
            st.success(f"Saved {len(approved)} approved KPI(s) for downstream steps.")
        except ValueError as exc:
            st.error(f"Could not save KPIs: {exc}")


# ==============================================================================
# Page 3: Clean Data (pages/clean_data.py)
# ==============================================================================


def render_clean_page() -> None:
    """Render the Clean Data Streamlit page."""
    st.title("Clean Data & Run ETL Pipeline")
    profile = st.session_state.get("profile")
    raw_parquet = st.session_state.get("raw_parquet_path")
    raw_df = st.session_state.get("raw_df")

    if profile is None or raw_parquet is None or not isinstance(raw_df, pd.DataFrame):
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    approved_kpis = st.session_state.get("approved_kpis", [])
    if st.button("Propose TransformPlan", type="primary", key="btn_propose_etl"):
        with st.spinner("Generating deterministic TransformPlan..."):
            try:
                client = get_active_llm_client()
                plan = plan_transforms(profile, approved_kpis=approved_kpis, llm_client=client)
                st.session_state["transform_plan"] = plan
                st.success(f"Proposed {len(plan.steps)} transformation step(s).")
            except (LLMError, ValueError) as exc:
                logger.warning(f"Clean page TransformPlan error: {exc}")
                st.error(f"Failed to generate TransformPlan: {exc}")

    plan: TransformPlan | None = st.session_state.get("transform_plan")
    if plan is None:
        plan = TransformPlan(dataset_name=profile.dataset_name, steps=[], notes="Empty plan")

    st.subheader("Edit TransformPlan Steps")
    enabled_indices: list[int] = []
    for idx, step in enumerate(plan.steps):
        checked = st.checkbox(
            f"[{step.step_id}] {step.operation} -> columns={step.target_columns or ['*']} "
            f"({step.rationale or 'no rationale'})",
            value=True,
            key=f"etl_step_chk_{idx}_{step.step_id}",
        )
        if checked:
            enabled_indices.append(idx)

    edited_json = st.text_area(
        "TransformPlan JSON (editable)",
        value=TransformPlan(
            dataset_name=plan.dataset_name,
            steps=[plan.steps[i] for i in enabled_indices],
            notes=plan.notes,
        ).model_dump_json(indent=2),
        height=220,
        key="etl_plan_json_editor",
    )

    if st.button(
        "Apply Transforms (raw -> clean -> analytics)", type="primary", key="btn_apply_etl"
    ):
        with st.spinner("Running ETL transforms and loading DuckDB..."):
            try:
                parsed_plan = TransformPlan.model_validate_json(edited_json)
                result = run_pipeline(
                    dataset_id=profile.dataset_name,
                    raw_parquet_path=raw_parquet,
                    transform_plan=parsed_plan,
                )
                st.session_state["transform_plan"] = parsed_plan
                st.session_state["etl_result"] = result
                st.session_state["clean_df"] = pd.read_parquet(result.clean_parquet_path)
                st.session_state["analytics_df"] = pd.read_parquet(result.analytics_parquet_path)
                st.session_state["dashboard_spec"] = None
                st.session_state["report_spec"] = None
                tables_str = ", ".join(result.duckdb_tables.values())
                st.success(f"ETL completed! Loaded DuckDB tables: {tables_str}.")
            except ValidationError as exc:
                logger.warning(f"Invalid TransformPlan JSON edited in UI: {exc}")
                st.error(f"Invalid TransformPlan JSON: {exc}")
            except ETLError as exc:
                logger.warning(f"ETL execution failed in UI: {exc}")
                st.error(f"ETL execution failed: {exc}")
            except Exception as exc:
                logger.exception("Unexpected ETL error in UI")
                st.error(f"Unexpected ETL error: {exc}")

    etl_result = st.session_state.get("etl_result")
    clean_df = st.session_state.get("clean_df")

    if etl_result is not None and isinstance(clean_df, pd.DataFrame):
        st.subheader("Before vs. After Preview")
        col_before, col_after = st.columns(2)
        with col_before:
            st.caption(f"Raw Layer ({len(raw_df)} rows)")
            st.dataframe(raw_df.head(20), width="stretch")
        with col_after:
            st.caption(f"Clean Layer ({len(clean_df)} rows)")
            st.dataframe(clean_df.head(20), width="stretch")

        st.subheader("Transformation Log")
        if etl_result.transformation_log:
            log_df = pd.DataFrame([entry.model_dump() for entry in etl_result.transformation_log])
            st.dataframe(log_df, width="stretch")
        else:
            st.info("No transformation steps were applied (pass-through to clean/analytics).")


# ==============================================================================
# Page 4: Ask & Analyze (pages/ask_analyze.py)
# ==============================================================================


def _infer_visual_for_query(
    query_id: str,
    question: str,
    df: pd.DataFrame,
    row_index: int,
) -> VisualSpec:
    """Create a sensible `VisualSpec` from a chat query result DataFrame."""
    num_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    date_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[c])
        or ("date" in str(c).lower() or "month" in str(c).lower() or "period" in str(c).lower())
    ]
    cat_cols = [str(c) for c in df.columns if str(c) not in num_cols and str(c) not in date_cols]

    title = question.strip()[:60] or f"Query {query_id}"
    if date_cols and num_cols and len(df) >= 2:
        return VisualSpec(
            visual_id=f"custom_{query_id}",
            title=title,
            chart_type="line",
            query_id=query_id,
            x_column=date_cols[0],
            y_columns=[num_cols[0]],
            sort="asc",
            size="lg",
            position=VisualPosition(row=row_index, col=0, width=12, height=4),
            layout_width="full",
        )
    if cat_cols and num_cols and 1 <= len(df) <= 25:
        return VisualSpec(
            visual_id=f"custom_{query_id}",
            title=title,
            chart_type="bar",
            query_id=query_id,
            x_column=cat_cols[0],
            y_columns=[num_cols[0]],
            sort="desc",
            size="md",
            position=VisualPosition(row=row_index, col=0, width=6, height=4),
            layout_width="half",
        )
    return VisualSpec(
        visual_id=f"custom_{query_id}",
        title=title,
        chart_type="table",
        query_id=query_id,
        y_columns=[str(c) for c in df.columns[:8]],
        top_n=50,
        size="full",
        position=VisualPosition(row=row_index, col=0, width=12, height=5),
        layout_width="full",
    )


def _format_num(val: object) -> str:
    """Format scalar numeric values cleanly for conversational responses."""
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.2f}" if not val.is_integer() else f"{int(val):,}"
    return str(val)


def _build_conversational_answer(question: str, df_res: pd.DataFrame) -> str:
    """Synthesize a direct natural-language answer strictly from deterministic query output."""
    if df_res.empty:
        return (
            "No matching records were found for this question in the active dataset. "
            "Try adjusting your filter value or asking about one of the listed columns."
        )

    num_cols = [
        str(c)
        for c in df_res.columns
        if pd.api.types.is_numeric_dtype(df_res[c]) and not pd.api.types.is_bool_dtype(df_res[c])
    ]
    non_num_cols = [str(c) for c in df_res.columns if str(c) not in num_cols]

    # Single scalar output (e.g. COUNT(*), SUM(revenue))
    if len(df_res) == 1 and len(df_res.columns) == 1:
        col = str(df_res.columns[0])
        val_str = _format_num(df_res.iloc[0, 0])
        return f"**Answer (`{col}`):** `{val_str}`"

    # Single-row summary metrics
    if len(df_res) == 1:
        parts = [f"- **{col}:** `{_format_num(df_res.iloc[0][col])}`" for col in df_res.columns]
        return "Here is the computed result from your dataset:\n" + "\n".join(parts)

    # Grouped / multi-row summary
    if non_num_cols and num_cols:
        dim_col = non_num_cols[0]
        val_col = num_cols[0]
        numeric_series = pd.to_numeric(df_res[val_col], errors="coerce").dropna()
        first_label = str(df_res.iloc[0][dim_col])
        first_val = _format_num(df_res.iloc[0][val_col])
        summary_bits = [
            f"Found **{len(df_res):,}** entries answering _{question.strip()}_.",
            f"Leading **{dim_col}**: **{first_label}** (`{val_col}` = `{first_val}`).",
        ]
        if len(df_res) >= 2:
            second_label = str(df_res.iloc[1][dim_col])
            second_val = _format_num(df_res.iloc[1][val_col])
            summary_bits.append(f"Second: **{second_label}** (`{second_val}`).")
        if not numeric_series.empty and "avg" not in val_col.lower():
            total_txt = _format_num(float(numeric_series.sum()))
            summary_bits.append(f"Combined `{val_col}` across returned rows: `{total_txt}`.")
        return " ".join(summary_bits)

    return f"Found **{len(df_res):,}** matching record(s) across {len(df_res.columns)} column(s)."


def _suggest_starter_questions(profile: DatasetProfile) -> list[str]:
    """Generate dataset-specific starter questions from `DatasetProfile` columns."""
    measures = [c.name for c in profile.columns if c.semantic_type == "measure"]
    cats = [c.name for c in profile.columns if c.semantic_type == "category"]
    dates = [c.name for c in profile.columns if c.semantic_type == "date"]

    suggestions = ["Summarize key statistics of this dataset"]
    if measures and cats:
        suggestions.append(f"Show total {measures[0]} by {cats[0]}")
        suggestions.append(f"Top 5 {cats[0]} by {measures[0]}")
    elif cats:
        suggestions.append(f"Count rows by {cats[0]}")
    if measures and dates:
        suggestions.append(f"Monthly trend of {measures[0]}")
    suggestions.append("Check missing values across columns")
    return suggestions[:5]


def _is_schema_question(question: str) -> bool:
    """Return True when the user is asking for dataset column names / schema metadata."""
    q_lower = question.strip().lower()
    if not re.search(r"\b(?:columns?|fields?|schema)\b", q_lower):
        return False
    if re.search(r"\b(?:null|nulls|missing|blank|empty|unique|distinct)\b", q_lower):
        return False
    return bool(
        re.search(
            r"\b(?:all|what|which|list|show|give|get|tell|name|names|describe|count|how|many|"
            r"kaun|batao|dikhao)\b",
            q_lower,
        )
        or q_lower in {"columns", "column", "fields", "schema"}
    )


def _execute_chat_question(
    engine: SQLEngine,
    question: str,
    dataset_id: str,
) -> None:
    """Run NL -> validated DuckDB SQL and append conversational turn to `chat_history`."""
    approved_kpis = st.session_state.get("approved_kpis", [])
    profile = st.session_state.get("profile")

    # Handle meta-schema questions conversationally without sending a redundant table scan
    if profile is not None and _is_schema_question(question):
        schema_df = pd.DataFrame(
            [
                {
                    "column": c.name,
                    "dtype": c.dtype,
                    "semantic_type": c.semantic_type,
                    "null_pct": c.null_pct,
                    "unique_count": c.unique_count,
                }
                for c in profile.columns
            ]
        )
        col_list = ", ".join(f"`{c.name}`" for c in profile.columns)
        st.session_state["chat_history"].append(
            {
                "id": f"q_{len(st.session_state['chat_history']) + 1}",
                "question": question,
                "answer": (
                    f"This dataset (**{profile.dataset_name}**) has **{profile.row_count:,} rows** "
                    f"and **{profile.column_count} columns**: {col_list}"
                ),
                "sql": None,
                "df": schema_df,
                "elapsed_ms": 0.1,
                "repaired": False,
                "error": None,
            }
        )
        return

    with st.spinner("Analyzing dataset via validated DuckDB SQL..."):
        try:
            result = engine.ask_and_execute(
                question,
                kpis=approved_kpis,
                llm_client=get_active_llm_client(),
                dataset_id=dataset_id,
            )
            answer_text = _build_conversational_answer(question, result.dataframe)
            st.session_state["chat_history"].append(
                {
                    "id": f"q_{len(st.session_state['chat_history']) + 1}",
                    "question": question,
                    "answer": answer_text,
                    "sql": result.executed_sql,
                    "df": result.dataframe,
                    "elapsed_ms": result.execution_time_ms,
                    "repaired": result.repaired,
                    "error": None,
                }
            )
        except (SQLValidationError, SQLExecutionError, ValueError) as exc:
            logger.warning(f"Ask & Analyze query error: {exc}")
            st.session_state["chat_history"].append(
                {
                    "id": f"q_{len(st.session_state['chat_history']) + 1}",
                    "question": question,
                    "answer": None,
                    "sql": None,
                    "df": None,
                    "elapsed_ms": None,
                    "repaired": False,
                    "error": str(exc),
                }
            )


def _add_visual_to_dashboard_spec(
    qid: str,
    question: str,
    df_res: pd.DataFrame,
) -> VisualSpec:
    """Append a new visual to the authoritative `DashboardSpec` in session state."""
    profile = st.session_state.get("profile")
    working_df = get_working_dataframe()
    approved_kpis = st.session_state.get("approved_kpis", [])

    spec = get_dashboard_spec()
    if spec is None:
        base_df = working_df if isinstance(working_df, pd.DataFrame) else df_res
        spec = build_fallback_dashboard_spec(
            kpis=approved_kpis,
            query_data={"main": base_df},
            user_goal=st.session_state.get("user_goal", "Analytics Dashboard"),
            dataset_name=profile.dataset_name if profile else "dataset",
        )

    next_row = max((v.position.row for v in spec.visuals), default=-1) + 1
    vis = _infer_visual_for_query(qid, question, df_res, row_index=next_row)

    st.session_state["dashboard_query_data"][qid] = df_res
    existing_visuals = [v for v in spec.visuals if v.visual_id != vis.visual_id]
    new_visuals = [*existing_visuals, vis]

    if spec.pages:
        first_page = spec.pages[0]
        vids = [vid for vid in first_page.visual_ids if vid != vis.visual_id]
        updated_pages = [
            first_page.model_copy(update={"visual_ids": [*vids, vis.visual_id]}),
            *spec.pages[1:],
        ]
    else:
        updated_pages = [
            ReportPage(
                page_id="overview",
                title="Overview",
                visual_ids=[v.visual_id for v in new_visuals],
            )
        ]

    candidate = spec.model_copy(update={"visuals": new_visuals, "pages": updated_pages})
    query_map = {
        "main": working_df if isinstance(working_df, pd.DataFrame) else df_res,
        **st.session_state.get("dashboard_query_data", {}),
    }
    validated = validate_dashboard_spec(candidate, query_map)
    set_dashboard_spec(validated, record_history=True)
    return vis


def render_ask_page() -> None:
    """Render the interactive Dataset Chatbot (`Ask & Analyze`) Streamlit page."""
    st.title("Ask & Analyze — Dataset Chatbot")
    profile = st.session_state.get("profile")
    raw_parquet = st.session_state.get("raw_parquet_path")

    if profile is None or raw_parquet is None:
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    etl_result = st.session_state.get("etl_result")
    if etl_result is None:
        st.info("Run the ETL pipeline first (or prepare the analytics DuckDB layer below).")
        if st.button("Prepare DuckDB Analytics Layer", type="primary", key="btn_prep_duckdb"):
            with st.spinner("Loading analytics layer into DuckDB..."):
                plan = st.session_state.get("transform_plan") or TransformPlan(
                    dataset_name=profile.dataset_name,
                    steps=[],
                )
                etl_result = run_pipeline(
                    dataset_id=profile.dataset_name,
                    raw_parquet_path=raw_parquet,
                    transform_plan=plan,
                )
                st.session_state["etl_result"] = etl_result
                st.session_state["clean_df"] = pd.read_parquet(etl_result.clean_parquet_path)
                st.session_state["analytics_df"] = pd.read_parquet(
                    etl_result.analytics_parquet_path
                )
                st.rerun()
        return

    engine = get_cached_sql_engine(
        str(etl_result.duckdb_path),
        str(etl_result.duckdb_path.parent / "audit.db"),
    )

    h_col1, h_col2 = st.columns([4, 1])
    h_col1.caption(
        f"Active dataset: `{profile.dataset_name}` ({profile.row_count:,} rows) | "
        "Available columns: " + ", ".join(f"`{c.name}`" for c in profile.columns)
    )
    if h_col2.button("Clear Chat", key="btn_ask_clear", width="stretch"):
        st.session_state["chat_history"] = []
        st.rerun()

    # Dataset-specific one-click starter questions
    suggestions = _suggest_starter_questions(profile)
    if suggestions:
        s_cols = st.columns(len(suggestions))
        for idx, (col_btn, suggestion) in enumerate(zip(s_cols, suggestions, strict=True)):
            if col_btn.button(suggestion, key=f"btn_ask_chip_{idx}", width="stretch"):
                _execute_chat_question(engine, suggestion, etl_result.dataset_id)
                st.rerun()

    question = st.chat_input(
        "Ask anything about your dataset (totals, averages, top-N, filters, trends, nulls)..."
    )
    if question:
        _execute_chat_question(engine, question, etl_result.dataset_id)

    history = st.session_state.get("chat_history", [])
    if not history:
        st.info("Ask a question below or click a suggested prompt above to query your dataset.")
        return

    spec = get_dashboard_spec()
    active_theme = spec.theme_id if spec is not None else "powerbi_classic"

    for idx, turn in enumerate(history):
        with st.chat_message("user"):
            st.write(turn["question"])

        with st.chat_message("assistant"):
            if turn.get("error"):
                st.error(f"Could not answer query: {turn['error']}")
                continue

            df_res = turn.get("df")
            answer_text = turn.get("answer")
            if not answer_text and isinstance(df_res, pd.DataFrame):
                answer_text = _build_conversational_answer(turn["question"], df_res)
            if answer_text:
                st.markdown(answer_text)

            if isinstance(df_res, pd.DataFrame):
                # Render inline visual chart for multi-row breakdowns / time trends
                inferred_vis = _infer_visual_for_query(
                    str(turn["id"]), turn["question"], df_res, row_index=0
                )
                if inferred_vis.chart_type in {"line", "bar"} and len(df_res) >= 2:
                    fig = render_visual(inferred_vis, df_res, theme_id=active_theme)
                    st.plotly_chart(fig, width="stretch", key=f"ask_chart_{idx}_{turn['id']}")

                repair_badge = " | auto-repaired" if turn.get("repaired") else ""
                preview_limit = get_settings().ui_preview_rows
                total_rows = len(df_res)
                shown_rows = min(preview_limit, total_rows)
                st.caption(
                    f"Returned {total_rows} row(s) in {turn.get('elapsed_ms', 0)} ms"
                    f"{repair_badge} — Showing first {shown_rows} of {total_rows} rows"
                )
                st.dataframe(df_res.head(preview_limit), width="stretch")

                if turn.get("sql"):
                    with st.expander("Generated SQL", expanded=False):
                        st.code(turn["sql"], language="sql")

                qid = str(turn["id"])
                b_col1, b_col2 = st.columns(2)
                b_col1.download_button(
                    "Download full CSV",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name=f"{qid}_results.csv",
                    mime="text/csv",
                    key=f"dl_ask_csv_{idx}_{qid}",
                )
                if b_col2.button("Add to dashboard", key=f"btn_add_dash_{idx}_{qid}"):
                    try:
                        vis = _add_visual_to_dashboard_spec(qid, turn["question"], df_res)
                        st.success(f"Added `{vis.title}` to DashboardSpec.")
                    except DashboardValidationError as exc:
                        logger.warning(f"Could not add visual to DashboardSpec: {exc}")
                        st.error(f"Could not add visual: {exc}")


# ==============================================================================
# Page 5: Interactive Dashboard (pages/dashboard.py)
# ==============================================================================

_FONT_OPTIONS: list[str] = [
    "Theme Default",
    "Inter, Segoe UI, sans-serif",
    "Segoe UI, Arial, sans-serif",
    "Roboto, Helvetica, sans-serif",
    "Georgia, serif",
    "JetBrains Mono, Consolas, monospace",
]


def _apply_theme_css(spec: DashboardSpec) -> None:
    """Inject active theme CSS derived strictly from `DashboardSpec`."""
    theme = get_dashboard_theme(spec.theme_id)
    effective_font = spec.font_family or theme.font_family
    pad_card = "8px 12px" if spec.density == "compact" else "12px 16px"
    block_gap = "0.5rem" if spec.density == "compact" else "0.75rem"
    heading_weight = str(theme.title_style.get("font_weight", "700"))
    heading_transform = str(theme.title_style.get("text_transform", "none"))
    heading_spacing = str(theme.title_style.get("letter_spacing", "normal"))
    kpi_size = theme.font_sizes.get("kpi_value", 24)
    title_size = theme.font_sizes.get("title", 22)
    card_title_size = theme.font_sizes.get("card_title", 14)
    is_dark = theme.plotly_template == "plotly_dark"
    tile_border = (
        f"1px solid {theme.accent_color}44" if is_dark else "1px solid rgba(148, 163, 184, 0.28)"
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {theme.background};
            color: {theme.text_color};
            font-family: {effective_font};
        }}
        .stApp .block-container {{
            max-width: 1660px;
            margin: 0 auto;
            padding-top: 0.75rem;
            padding-bottom: 1.5rem;
        }}
        .bento-16x9-anchor + div[data-testid="stHorizontalBlock"] {{
            width: 100%;
            max-width: 1600px;
            min-height: 900px;
            aspect-ratio: 16 / 9;
            margin: 0 auto;
            box-sizing: border-box;
        }}
        .stApp h1, .stApp h2, .stApp h3 {{
            color: {theme.text_color};
            font-family: {effective_font};
            font-weight: {heading_weight};
            text-transform: {heading_transform};
            letter-spacing: {heading_spacing};
        }}
        .stApp h1 {{
            font-size: {title_size}px;
        }}
        .bento-hero {{
            background: linear-gradient(
                135deg, {theme.card_background} 0%, {theme.background} 100%
            );
            border: {tile_border};
            border-left: 5px solid {theme.accent_color};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            padding: 12px 14px;
            margin-bottom: 0.45rem;
        }}
        .bento-hero-title {{
            font-size: {title_size}px;
            font-weight: {heading_weight};
            color: {theme.text_color};
            margin: 0 0 2px 0;
            line-height: 1.2;
        }}
        .bento-hero-sub {{
            font-size: 12px;
            color: {theme.text_color};
            opacity: 0.82;
            margin: 0;
        }}
        div[data-testid="stVerticalBlock"] {{
            gap: {block_gap};
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {theme.card_background};
            border: {tile_border};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            padding: 8px 10px;
        }}
        div[data-testid="stMetric"] {{
            background-color: {theme.card_background};
            color: {theme.text_color};
            border: {tile_border};
            border-top: 3px solid {theme.accent_color};
            padding: {pad_card};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            font-family: {effective_font};
        }}
        div[data-testid="stMetric"] label {{
            font-size: {card_title_size}px;
            color: {theme.text_color};
            opacity: 0.9;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: {kpi_size}px;
            font-weight: 700;
            color: {theme.text_color};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_appearance_sidebar(
    spec: DashboardSpec,
    profile: DatasetProfile,
    query_data_map: dict[str, pd.DataFrame],
) -> DashboardSpec:
    """Render the Sidebar Appearance panel (templates, themes, font, density, custom palette)."""
    last_vals: dict[str, str] = st.session_state.setdefault("_appearance_last_vals", {})
    current_font_choice = spec.font_family or "Theme Default"

    sync_pairs = [
        ("template", "dash_template_select", spec.template_id),
        ("theme", "dash_theme_select", spec.theme_id),
        ("font", "dash_font_select", current_font_choice),
        ("density", "dash_density_radio", spec.density),
    ]
    for field_key, widget_key, spec_val in sync_pairs:
        if (
            field_key in last_vals
            and last_vals[field_key] != spec_val
            and st.session_state.get(widget_key) == last_vals[field_key]
        ):
            st.session_state[widget_key] = spec_val
        last_vals[field_key] = spec_val

    with st.sidebar:
        st.divider()
        st.subheader("Appearance")

        tpl_options = list(SUPPORTED_TEMPLATE_IDS)
        tpl_idx = tpl_options.index(spec.template_id) if spec.template_id in tpl_options else 0
        chosen_template = st.selectbox(
            "Template",
            options=tpl_options,
            index=tpl_idx,
            format_func=lambda tid: get_dashboard_template(tid).name,
            key="dash_template_select",
        )
        tpl_obj = get_dashboard_template(chosen_template)
        preview_rows = "".join(
            f"<div style='font-family:monospace;font-size:11px;line-height:1.35;"
            f"padding:2px 6px;margin:2px 0;background:rgba(128,128,128,0.12);"
            f"border-radius:4px;'>{row}</div>"
            for row in tpl_obj.preview_layout
        )
        st.markdown(
            f"<div style='border:1px solid rgba(128,128,128,0.25);padding:6px;border-radius:6px;"
            f"margin-bottom:8px;'>"
            f"<div style='font-size:11px;font-weight:600;margin-bottom:4px;'>"
            f"Template Preview: {tpl_obj.name}</div>{preview_rows}"
            f"<div style='font-size:11px;opacity:0.8;margin-top:4px;'>{tpl_obj.description}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        theme_options = list(SUPPORTED_THEME_IDS)
        theme_idx = theme_options.index(spec.theme_id) if spec.theme_id in theme_options else 0
        chosen_theme = st.selectbox(
            "Theme",
            options=theme_options,
            index=theme_idx,
            format_func=lambda tid: get_dashboard_theme(tid).name,
            key="dash_theme_select",
        )
        theme_obj = get_dashboard_theme(chosen_theme)
        effective_palette = spec.custom_palette if spec.custom_palette else theme_obj.color_palette
        swatches_html = "".join(
            f"<span title='{c}' style='display:inline-block;width:14px;height:14px;"
            f"border-radius:50%;background:{c};margin-right:4px;"
            f"border:1px solid rgba(0,0,0,0.2);'></span>"
            for c in effective_palette
        )
        st.markdown(
            f"<div style='margin:4px 0 8px 0;'>{swatches_html}</div>", unsafe_allow_html=True
        )

        font_options = list(_FONT_OPTIONS)
        if current_font_choice not in font_options:
            font_options.append(current_font_choice)
        font_idx = font_options.index(current_font_choice)
        chosen_font = st.selectbox(
            "Font Family",
            options=font_options,
            index=font_idx,
            key="dash_font_select",
        )
        next_font = None if chosen_font == "Theme Default" else chosen_font

        density_options = ["comfortable", "compact"]
        density_idx = density_options.index(spec.density) if spec.density in density_options else 0
        chosen_density = st.radio(
            "Layout Density",
            options=density_options,
            index=density_idx,
            horizontal=True,
            key="dash_density_radio",
        )

        use_custom_palette = st.checkbox(
            "Custom Palette",
            value=bool(spec.custom_palette),
            key="dash_custom_palette_toggle",
        )
        next_custom_palette: list[str] = []
        if use_custom_palette:
            seed_colors = (
                spec.custom_palette
                if len(spec.custom_palette) >= 4
                else theme_obj.color_palette[:4]
            )
            p_cols = st.columns(4)
            picked: list[str] = []
            for idx_c, col_w in enumerate(p_cols):
                with col_w:
                    picked.append(
                        st.color_picker(
                            f"C{idx_c + 1}",
                            value=seed_colors[idx_c],
                            key=f"dash_palette_c{idx_c}",
                            label_visibility="collapsed",
                        )
                    )
            next_custom_palette = picked + list(theme_obj.color_palette[4:])

        # Live mini theme preview
        preview_palette = next_custom_palette if next_custom_palette else theme_obj.color_palette
        preview_bars = "".join(
            f"<span style='display:inline-block;width:16%;height:{h}px;"
            f"background:{preview_palette[i % len(preview_palette)]};"
            f"border-radius:3px 3px 0 0;margin-right:3%;'></span>"
            for i, h in enumerate([16, 26, 20, 30, 22])
        )
        preview_font = next_font or theme_obj.font_family
        st.markdown(
            f"<div style='background:{theme_obj.background};padding:8px;"
            f"border-radius:{theme_obj.border_radius};border:1px solid rgba(128,128,128,0.25);"
            f"font-family:{preview_font};color:{theme_obj.text_color};margin-top:6px;'>"
            f"<div style='font-size:11px;font-weight:700;margin-bottom:4px;'>"
            f"Live Preview — {theme_obj.name}</div>"
            f"<div style='background:{theme_obj.card_background};padding:6px 8px;"
            f"border-radius:{theme_obj.border_radius};box-shadow:{theme_obj.shadow};"
            f"border-left:3px solid {theme_obj.accent_color};'>"
            f"<div style='font-size:10px;opacity:0.8;'>Sample KPI</div>"
            f"<div style='font-size:14px;font-weight:700;'>$142,800</div>"
            f"<div style='margin-top:6px;height:32px;display:flex;align-items:flex-end;'>"
            f"{preview_bars}</div></div></div>",
            unsafe_allow_html=True,
        )

        # Apply template switch first if changed, preserving filters & custom edits
        if chosen_template != spec.template_id:
            templated = apply_template(
                chosen_template,
                profile,
                current_spec=spec.model_copy(
                    update={
                        "theme_id": chosen_theme,
                        "font_family": next_font,
                        "density": chosen_density,
                        "custom_palette": next_custom_palette,
                    }
                ),
            )
            validated = validate_dashboard_spec(templated, query_data_map)
            last_vals["template"] = chosen_template
            last_vals["theme"] = chosen_theme
            last_vals["font"] = chosen_font
            last_vals["density"] = chosen_density
            set_dashboard_spec(validated, record_history=True)
            st.rerun()

        if (
            chosen_theme != spec.theme_id
            or next_font != spec.font_family
            or chosen_density != spec.density
            or next_custom_palette != spec.custom_palette
        ):
            updated = spec.model_copy(
                update={
                    "theme_id": chosen_theme,
                    "font_family": next_font,
                    "density": chosen_density,
                    "custom_palette": next_custom_palette,
                }
            )
            last_vals["theme"] = chosen_theme
            last_vals["font"] = chosen_font
            last_vals["density"] = chosen_density
            set_dashboard_spec(updated, record_history=True)
            st.rerun()

    return spec


def _spec_hash(spec: DashboardSpec) -> str:
    return hashlib.sha256(spec.model_dump_json().encode("utf-8")).hexdigest()[:16]


@st.cache_data(show_spinner=False)
def _cached_filtered_dataframe(
    spec_hash: str,
    filters_hash: str,
    exclude_vid: str | None,
    duckdb_path_str: str | None,
    audit_db_path_str: str | None,
    analytics_table: str | None,
    columns: tuple[str, ...],
    filter_state_json: str,
    _fallback_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return filtered DataFrame cached by `(spec_hash, filters_hash)`, via DuckDB when ready."""
    state = FilterState.model_validate_json(filter_state_json)
    if duckdb_path_str and audit_db_path_str and analytics_table and columns:
        try:
            sql = build_filtered_duckdb_sql(
                analytics_table,
                list(columns),
                state,
                exclude_source_visual_id=exclude_vid,
            )
            engine = get_cached_sql_engine(duckdb_path_str, audit_db_path_str)
            res = engine.execute_sql(
                sql,
                allowed_tables={analytics_table: set(columns)},
                source="direct",
            )
            return res.dataframe
        except (SQLValidationError, SQLExecutionError, ValueError) as exc:
            logger.warning(f"DuckDB filter query fallback to pandas ({exc})")

    return apply_filter_state(_fallback_df, state, exclude_source_visual_id=exclude_vid)


def _update_single_visual_in_spec(
    spec: DashboardSpec,
    updated_vis: VisualSpec,
) -> None:
    """Replace `updated_vis` inside `DashboardSpec` and push to undo history."""
    new_visuals = [updated_vis if v.visual_id == updated_vis.visual_id else v for v in spec.visuals]
    set_dashboard_spec(spec.model_copy(update={"visuals": new_visuals}), record_history=True)


def _clear_widget_keys_for_chip(chip: FilterChip) -> None:
    """Clear Streamlit widget state matching a removed filter chip before rerun."""
    if chip.kind == "search":
        st.session_state.pop("dash_global_search", None)
    elif chip.kind == "date_range":
        st.session_state.pop(f"slicer_date_{chip.key}", None)
    elif chip.kind == "category":
        st.session_state.pop(f"slicer_cat_{chip.key}", None)
        st.session_state.pop(f"slicer_sel_{chip.key}", None)
    elif chip.kind == "numeric_range":
        st.session_state.pop(f"slicer_num_{chip.key}", None)
    elif chip.kind == "cross_filter":
        bump_plot_generations([chip.key])


def _clear_all_slicer_widget_keys() -> None:
    """Remove all global slicer widget keys and reset chart selection generations."""
    for key in list(st.session_state.keys()):
        if key == "dash_global_search" or key.startswith(
            ("slicer_date_", "slicer_cat_", "slicer_sel_", "slicer_num_")
        ):
            st.session_state.pop(key, None)
    bump_plot_generations(None)


def _render_active_filter_chips(filter_state: FilterState) -> bool:
    """Render removable active-filter chips and 'Clear all filters' button."""
    chips = filter_state.to_active_chips()
    if not chips:
        return False

    cols = st.columns([*([1.6] * min(len(chips), 5)), 1.4])
    for idx, chip in enumerate(chips[:5]):
        if cols[idx].button(f"{chip.label} ✕", key=f"chip_rm_{chip.chip_id}"):
            _clear_widget_keys_for_chip(chip)
            set_filter_state(filter_state.remove_chip(chip))
            return True
    if cols[-1].button("Clear all filters", type="secondary", key="btn_clear_all_filters"):
        _clear_all_slicer_widget_keys()
        set_filter_state(filter_state.clear_all())
        return True
    return False


def _render_global_slicers(
    df: pd.DataFrame,
    global_filters: list[GlobalFilterSpec],
    filter_state: FilterState,
    *,
    vertical: bool = False,
) -> FilterState:
    """Render global slicers (date/category/numeric slicers and search)."""
    if st.session_state.pop("_pending_slicer_sync", False):
        sync_slicer_widgets_to_filter_state(filter_state)
    updated = filter_state.model_copy(deep=True)
    active_filters = [flt for flt in global_filters if flt.column in df.columns]
    # Also surface any active Copilot category/date filters not yet listed in global_filters
    known_cols = {flt.column for flt in active_filters}
    for cat_col in updated.categories:
        if cat_col in df.columns and cat_col not in known_cols:
            active_filters.append(GlobalFilterSpec(column=cat_col, filter_type="multiselect"))
            known_cols.add(cat_col)
    for dt_col in updated.date_ranges:
        if dt_col in df.columns and dt_col not in known_cols:
            active_filters.append(GlobalFilterSpec(column=dt_col, filter_type="date_range"))
            known_cols.add(dt_col)

    numeric_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and df[c].nunique(dropna=True) > 1
    ][:2]

    def _render_slicer_controls(container: Any, target_cols: list[Any] | None) -> None:
        search_target = container if target_cols is None else st.columns([2, 2])[0]
        search_val = search_target.text_input(
            "Search across records",
            value=updated.search_query,
            placeholder="Type keyword...",
            key="dash_global_search",
        )
        updated.search_query = search_val

        w_idx = 0
        for flt in active_filters:
            target = container if target_cols is None else target_cols[w_idx % len(target_cols)]
            w_idx += 1
            label = flt.label or flt.column
            if flt.filter_type == "date_range":
                parsed = pd.to_datetime(df[flt.column], errors="coerce").dropna()
                if not parsed.empty:
                    min_d: date = parsed.min().date()
                    max_d: date = parsed.max().date()
                    curr = updated.date_ranges.get(flt.column)
                    default_rng = (
                        (date.fromisoformat(curr[0]), date.fromisoformat(curr[1]))
                        if curr
                        else (min_d, max_d)
                    )
                    slider_min = min(min_d, default_rng[0])
                    slider_max = max(max_d, default_rng[1])
                    if slider_min < slider_max:
                        picked = target.slider(
                            f"{label} (range)",
                            min_value=slider_min,
                            max_value=slider_max,
                            value=default_rng,
                            key=f"slicer_date_{flt.column}",
                        )
                        if picked != (min_d, max_d) and picked != (slider_min, slider_max):
                            updated.date_ranges[flt.column] = (
                                picked[0].isoformat(),
                                picked[1].isoformat(),
                            )
                        else:
                            updated.date_ranges.pop(flt.column, None)
            elif flt.filter_type == "select":
                options = sorted(df[flt.column].dropna().astype(str).unique().tolist())
                curr_sel = updated.categories.get(flt.column, [])
                select_opts = ["All", *options]
                curr_choice = curr_sel[0] if curr_sel and curr_sel[0] in options else "All"
                chosen_one = target.selectbox(
                    label,
                    options=select_opts,
                    index=select_opts.index(curr_choice),
                    key=f"slicer_sel_{flt.column}",
                )
                if chosen_one != "All":
                    updated.categories[flt.column] = [chosen_one]
                else:
                    updated.categories.pop(flt.column, None)
            else:
                options = sorted(df[flt.column].dropna().astype(str).unique().tolist())
                curr_sel = updated.categories.get(flt.column, [])
                chosen = target.multiselect(
                    label,
                    options=options,
                    default=[v for v in curr_sel if v in options],
                    key=f"slicer_cat_{flt.column}",
                )
                if chosen and len(chosen) < len(options):
                    updated.categories[flt.column] = chosen
                else:
                    updated.categories.pop(flt.column, None)

        for num_col in numeric_cols:
            target = container if target_cols is None else target_cols[w_idx % len(target_cols)]
            w_idx += 1
            nums = pd.to_numeric(df[num_col], errors="coerce").dropna()
            if not nums.empty:
                lo_bound = float(nums.min())
                hi_bound = float(nums.max())
                curr_num = updated.numeric_ranges.get(num_col, (lo_bound, hi_bound))
                slider_lo = min(lo_bound, float(curr_num[0]))
                slider_hi = max(hi_bound, float(curr_num[1]))
                if slider_lo < slider_hi:
                    clamped = (float(curr_num[0]), float(curr_num[1]))
                    picked_num = target.slider(
                        f"{num_col} range",
                        min_value=slider_lo,
                        max_value=slider_hi,
                        value=clamped,
                        key=f"slicer_num_{num_col}",
                    )
                    if picked_num != (lo_bound, hi_bound) and picked_num != (slider_lo, slider_hi):
                        updated.numeric_ranges[num_col] = (
                            float(picked_num[0]),
                            float(picked_num[1]),
                        )
                    else:
                        updated.numeric_ranges.pop(num_col, None)

    if vertical:
        with st.container(border=True):
            st.caption("Filters & Slicers")
            _render_slicer_controls(st, None)
    else:
        with st.expander("Global Slicers & Search", expanded=True):
            widget_count = len(active_filters) + len(numeric_cols)
            cols = st.columns(min(4, widget_count)) if widget_count > 0 else []
            _render_slicer_controls(st, cols or None)

    return updated


def _has_valid_bento_grid(visuals: list[VisualSpec]) -> bool:
    """Return True when visuals already occupy clean non-overlapping 12-column Bento rows."""
    if not visuals:
        return False
    row_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for vis in visuals:
        start = int(vis.position.col)
        end = start + int(vis.position.width)
        if end > 12:
            return False
        for prev_start, prev_end in row_spans[int(vis.position.row)]:
            if not (end <= prev_start or start >= prev_end):
                return False
        row_spans[int(vis.position.row)].append((start, end))
    return len(row_spans) >= 2 or len(visuals) <= 4


def _enforce_a4_executive_layout(
    spec: DashboardSpec,
    df: pd.DataFrame,
    profile: DatasetProfile | None,
    query_data: dict[str, pd.DataFrame] | None = None,
) -> DashboardSpec:
    """Shape auto-built dashboards into a single A4 Bento page without raw detail tables."""
    kept_visuals: list[VisualSpec] = [
        vis
        for vis in spec.visuals
        if not (vis.chart_type == "table" and not vis.visual_id.startswith("custom_"))
    ]
    used_recommender_fill = False
    if profile is not None and len(kept_visuals) < 5:
        recs = [
            r.visual
            for r in recommend_charts(profile, query_id="main")
            if r.visual.chart_type != "table"
        ]
        seen_ids = {v.visual_id for v in kept_visuals}
        for rec_vis in recs:
            if rec_vis.visual_id not in seen_ids and len(kept_visuals) < 9:
                kept_visuals.append(rec_vis)
                seen_ids.add(rec_vis.visual_id)
                used_recommender_fill = True

    if used_recommender_fill or not _has_valid_bento_grid(kept_visuals):
        a4_visuals = assign_grid_positions(kept_visuals)
    else:
        a4_visuals = list(kept_visuals)

    compacted: list[VisualSpec] = []
    for vis in a4_visuals:
        target_h = 2 if vis.chart_type in {"card", "kpi_card"} else 3
        pos = vis.position.model_copy(update={"height": target_h})
        compacted.append(vis.model_copy(update={"position": pos}))

    a4_page = ReportPage(
        page_id="overview",
        title="Executive A4 Overview",
        visual_ids=[v.visual_id for v in compacted],
        description="Single A4 executive analytical overview.",
    )
    candidate = spec.model_copy(
        update={
            "density": "compact",
            "pages": [a4_page],
            "visuals": compacted,
        }
    )
    return validate_dashboard_spec(candidate, query_data or {"main": df})


def _generate_or_refresh_dashboard(df: pd.DataFrame, dataset_name: str) -> None:
    """Design and store a single-page A4 executive `DashboardSpec` without raw detail tables."""
    approved_kpis = st.session_state.get("approved_kpis", [])
    user_goal = st.session_state.get("user_goal", "Executive analytics overview")
    profile = st.session_state.get("profile")
    current = get_dashboard_spec()
    theme_id = current.theme_id if current else "powerbi_classic"
    template_id = current.template_id if current else "executive_summary"

    with st.spinner("Designing A4 Executive Dashboard..."):
        used_fallback = False
        if profile is not None:
            recs = recommend_charts(profile, query_id="main")
            if recs:
                spec = apply_template(
                    template_id,
                    profile,
                    recs,
                    current_spec=None,
                    query_id="main",
                    theme_id=theme_id,
                )
            else:
                spec, used_fallback = design_dashboard(
                    kpis=approved_kpis,
                    query_results={"main": df},
                    user_goal=user_goal,
                    dataset_name=dataset_name,
                    theme_id=theme_id,
                    template_id=template_id,
                    llm_client=get_active_llm_client(),
                )
        else:
            spec, used_fallback = design_dashboard(
                kpis=approved_kpis,
                query_results={"main": df},
                user_goal=user_goal,
                dataset_name=dataset_name,
                theme_id=theme_id,
                template_id=template_id,
                llm_client=get_active_llm_client(),
            )
        base_query_data = {
            "main": df,
            **st.session_state.get("dashboard_query_data", {}),
        }
        a4_spec = _enforce_a4_executive_layout(spec, df, profile, query_data=base_query_data)
        set_dashboard_spec(a4_spec, record_history=True)
        st.session_state["report_used_fallback"] = used_fallback


def _render_toolbar(
    spec: DashboardSpec,
    df: pd.DataFrame,
    profile: DatasetProfile,
    query_data_map: dict[str, pd.DataFrame],
) -> DashboardSpec:
    """Render a single-row toolbar (Undo, Redo, Regenerate, Save/Load popover, Copilot popover)."""
    c_undo, c_redo, c_regen, c_sl, c_cop = st.columns([0.9, 0.9, 1.5, 1.2, 1.2], gap="small")
    with c_undo:
        if st.button(
            "Undo",
            disabled=not can_undo_dashboard(),
            width="stretch",
            key="btn_dash_undo",
        ):
            undo_dashboard()
            st.rerun()
    with c_redo:
        if st.button(
            "Redo",
            disabled=not can_redo_dashboard(),
            width="stretch",
            key="btn_dash_redo",
        ):
            redo_dashboard()
            st.rerun()
    with c_regen:
        if st.button("Regenerate Layout", width="stretch", key="btn_regen_dashboard"):
            _generate_or_refresh_dashboard(df, profile.dataset_name)
            st.rerun()
    with c_sl, st.popover("💾 Save / Load", width="stretch"):
        save_name = st.text_input(
            "Dashboard filename",
            value=spec.report_id,
            key="dash_save_name",
        )
        if st.button("Save JSON", key="btn_save_dashboard_json"):
            try:
                saved_path = save_dashboard_spec(spec, name=save_name)
                st.success(f"Saved to `{saved_path}`")
            except DashboardValidationError as exc:
                logger.warning(f"Dashboard save error: {exc}")
                st.error(f"Save failed: {exc}")

        saved_names = list_saved_dashboards()
        if saved_names:
            chosen_name = st.selectbox(
                "Saved dashboards",
                options=saved_names,
                key="dash_load_select",
            )
            if st.button("Load JSON", key="btn_load_dashboard_json"):
                try:
                    loaded = load_dashboard_spec(chosen_name)
                    validated = validate_dashboard_spec(loaded, query_data_map)
                    set_dashboard_spec(validated, record_history=True)
                    st.rerun()
                except (DashboardValidationError, FileNotFoundError) as exc:
                    logger.warning(f"Dashboard load validation failed: {exc}")
                    st.error(f"Could not load dashboard: {exc}")
        else:
            st.caption("No saved dashboards in `data/dashboards/` yet.")
    with c_cop, st.popover("🤖 Copilot", width="stretch"):
        render_copilot_panel(spec, df, profile, query_data_map)

    return get_dashboard_spec() or spec


def _render_visual_controls(
    spec: DashboardSpec,
    vis: VisualSpec,
    effective_vis: VisualSpec,
    scoped_df: pd.DataFrame,
    analytics_table: str | None,
) -> None:
    """Render minimal drill controls (when drillable) and on-demand verification blocks."""
    show_data_set: set[str] = st.session_state.get("dashboard_show_data", set())
    show_sql_set: set[str] = st.session_state.get("dashboard_show_sql", set())
    verifications: dict[str, tuple[str, VerificationResult]] = st.session_state.setdefault(
        "dashboard_verifications", {}
    )
    drill_levels: dict[str, int] = st.session_state.get("dashboard_drill_levels", {})

    is_date_axis = bool(
        vis.date_grain
        or (
            vis.x_column
            and vis.x_column in scoped_df.columns
            and (
                pd.api.types.is_datetime64_any_dtype(scoped_df[vis.x_column])
                or "date" in vis.x_column.lower()
            )
        )
    )
    valid_cat_drill = [c for c in vis.interactions.drill_path if c in scoped_df.columns]

    if is_date_axis:
        d_cols = st.columns([1, 1, 2])
        curr_grain = vis.date_grain or "month"
        g_idx = DATE_DRILL_HIERARCHY.index(curr_grain) if curr_grain in DATE_DRILL_HIERARCHY else 2
        if d_cols[0].button("⬆ Drill Up", disabled=g_idx <= 0, key=f"du_{vis.visual_id}"):
            next_vis = vis.model_copy(update={"date_grain": DATE_DRILL_HIERARCHY[g_idx - 1]})
            _update_single_visual_in_spec(spec, next_vis)
            st.rerun()
        if d_cols[1].button(
            "⬇ Drill Down",
            disabled=g_idx >= len(DATE_DRILL_HIERARCHY) - 1,
            key=f"dd_{vis.visual_id}",
        ):
            next_vis = vis.model_copy(update={"date_grain": DATE_DRILL_HIERARCHY[g_idx + 1]})
            _update_single_visual_in_spec(spec, next_vis)
            st.rerun()
    elif len(valid_cat_drill) >= 2:
        d_cols = st.columns([1, 1, 2])
        curr_lvl = min(drill_levels.get(vis.visual_id, 0), len(valid_cat_drill) - 1)
        if d_cols[0].button("⬆ Drill Up", disabled=curr_lvl <= 0, key=f"du_{vis.visual_id}"):
            drill_levels[vis.visual_id] = curr_lvl - 1
            st.session_state["dashboard_drill_levels"] = drill_levels
            st.rerun()
        if d_cols[1].button(
            "⬇ Drill Down",
            disabled=curr_lvl >= len(valid_cat_drill) - 1,
            key=f"dd_{vis.visual_id}",
        ):
            drill_levels[vis.visual_id] = curr_lvl + 1
            st.session_state["dashboard_drill_levels"] = drill_levels
            st.rerun()

    if vis.visual_id in show_data_set:
        full_vis_df = prepare_visual_data(effective_vis, scoped_df)
        preview_limit = get_settings().ui_preview_rows
        total_rows = len(full_vis_df)
        shown_rows = min(preview_limit, total_rows)
        st.caption(f"Showing first {shown_rows} of {total_rows} rows")
        st.dataframe(full_vis_df.head(preview_limit), width="stretch")
        st.download_button(
            "Download full CSV",
            data=full_vis_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{vis.visual_id}_full.csv",
            mime="text/csv",
            key=f"dl_sdata_csv_{vis.visual_id}",
        )

    if (
        vis.visual_id in show_data_set
        or vis.visual_id in show_sql_set
        or vis.visual_id in verifications
    ):
        with st.expander(
            "Under the hood (SQL & Pandas Verification)",
            expanded=vis.visual_id in show_sql_set or vis.visual_id in verifications,
        ):
            table_ref = analytics_table or "analytics_dataset"
            current_state = get_filter_state()
            sql_text = build_visual_sql(
                effective_vis,
                table_ref,
                [str(c) for c in scoped_df.columns],
                current_state,
            )
            st.code(sql_text, language="sql")

            if st.button("✓ Verify vs Pandas", key=f"verify_{vis.visual_id}"):
                base_source_df = get_working_dataframe()
                verify_df = (
                    base_source_df
                    if isinstance(base_source_df, pd.DataFrame)
                    and vis.query_id in {"main", "default"}
                    else scoped_df
                )
                v_res = verify_chart_visual(
                    effective_vis,
                    verify_df,
                    current_state,
                    table_name=table_ref,
                )
                verifications[vis.visual_id] = (current_state.canonical_hash(), v_res)
                st.session_state["dashboard_verifications"] = verifications
                st.rerun()

            cached_v = verifications.get(vis.visual_id)
            if cached_v is not None and cached_v[0] == current_state.canonical_hash():
                v_res = cached_v[1]
                if v_res.matches:
                    st.success(f"Verified against Pandas — {v_res.reason}")
                else:
                    st.error(f"Verification mismatch — {v_res.reason}")
                if v_res.sql_used:
                    st.caption("Verification SQL:")
                    st.code(v_res.sql_used, language="sql")


def render_dashboard_page() -> None:
    """Render the interactive Power BI-style Dashboard strictly from `DashboardSpec`."""
    df = get_working_dataframe()
    profile = st.session_state.get("profile")

    if df is None or profile is None:
        st.title("Interactive Analytics Dashboard")
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    if get_dashboard_spec() is None:
        _generate_or_refresh_dashboard(df, profile.dataset_name)

    spec = get_dashboard_spec()
    if spec is None:
        st.error("Unable to initialize DashboardSpec.")
        return

    base_query_data = {
        "main": df,
        **st.session_state.get("dashboard_query_data", {}),
    }
    spec = _render_appearance_sidebar(spec, profile, base_query_data)
    _apply_theme_css(spec)
    spec = _render_toolbar(spec, df, profile, base_query_data)
    if st.session_state.get("report_used_fallback"):
        st.info("Using deterministic fallback DashboardSpec to guarantee field and chart validity.")

    _render_dashboard_canvas(spec, df)


def _render_single_visual_tile(
    spec: DashboardSpec,
    vis: VisualSpec,
    *,
    df: pd.DataFrame,
    query_data_map: dict[str, pd.DataFrame],
    current_filter_state: FilterState,
    drill_levels: dict[str, int],
    primary_date_col: str | None,
    spec_digest: str,
    filters_digest: str,
    duckdb_path_str: str | None,
    audit_db_path_str: str | None,
    analytics_table: str | None,
    cols_tuple: tuple[str, ...],
    state_json: str,
    expanded_id: str | None,
    height_override: int | None = None,
) -> None:
    """Render one KPI metric or bordered Plotly visual card from `DashboardSpec`."""
    base_df = query_data_map.get(vis.query_id)
    if base_df is None or vis.query_id in {"main", "default"}:
        scoped_df = _cached_filtered_dataframe(
            spec_digest,
            filters_digest,
            vis.visual_id,
            duckdb_path_str,
            audit_db_path_str,
            analytics_table,
            cols_tuple,
            state_json,
            df,
        )
    else:
        scoped_df = apply_filter_state(
            base_df,
            current_filter_state,
            exclude_source_visual_id=vis.visual_id,
        )

    if vis.chart_type in {"card", "kpi_card"}:
        val, _, delta_pct = compute_kpi_period_delta(scoped_df, vis, date_col=primary_date_col)
        formatted = format_kpi_value(val)
        delta_str = format_kpi_delta(delta_pct)
        st.metric(vis.title, formatted, delta=delta_str)
        return

    with st.container(border=True):
        effective_vis = apply_drill_to_visual(vis, scoped_df.columns, drill_levels)
        active_highlight = (
            current_filter_state.cross_filters[vis.visual_id][1]
            if vis.visual_id in current_filter_state.cross_filters
            else None
        )
        fig = render_visual(
            effective_vis,
            scoped_df,
            theme_id=spec.theme_id,
            font_family=spec.font_family,
            custom_palette=spec.custom_palette,
            density=spec.density,
            highlight_values=active_highlight,
            height_override=height_override,
        )
        plotly_cfg = {
            "displayModeBar": "hover",
            "scrollZoom": True,
            "toImageButtonOptions": {"format": "png", "filename": vis.visual_id},
        }

        if vis.chart_type in {"table", "matrix", "multi_row_card", "gauge"}:
            st.plotly_chart(fig, width="stretch", config=plotly_cfg)
        else:
            last_plot_sel: dict[str, list[str]] = st.session_state.setdefault(
                "dashboard_last_plot_sel", {}
            )
            plot_gens: dict[str, int] = st.session_state.get("dashboard_plot_gen", {})
            gen = plot_gens.get(vis.visual_id, 0)
            sel_event = st.plotly_chart(
                fig,
                width="stretch",
                key=f"plot_{vis.visual_id}_{gen}",
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
                config=plotly_cfg,
            )
            selected_vals = extract_selection_values(sel_event, effective_vis)
            target_col = effective_vis.x_column or effective_vis.color_column
            if target_col and selected_vals:
                prev_entry = current_filter_state.cross_filters.get(vis.visual_id)
                new_entry = (target_col, selected_vals)
                last_plot_sel[vis.visual_id] = selected_vals
                if prev_entry != new_entry:
                    next_state = current_filter_state.model_copy(deep=True)
                    next_state.cross_filters[vis.visual_id] = new_entry
                    set_filter_state(next_state, sync_widgets=False)
                    st.rerun()
            elif last_plot_sel.get(vis.visual_id) and not selected_vals:
                last_plot_sel.pop(vis.visual_id, None)
                if vis.visual_id in current_filter_state.cross_filters:
                    next_state = current_filter_state.model_copy(deep=True)
                    next_state.cross_filters.pop(vis.visual_id, None)
                    set_filter_state(next_state, sync_widgets=False)
                    st.rerun()

        _render_visual_controls(
            spec,
            vis,
            effective_vis,
            scoped_df,
            analytics_table,
        )


def _render_dashboard_canvas(spec: DashboardSpec, df: pd.DataFrame) -> None:
    """Render a 16:9 (1600x900) Bento dashboard strictly from `DashboardSpec`."""
    visible_visuals = list(spec.visuals)
    if len(spec.pages) > 1:
        page_titles = [p.title for p in spec.pages]
        selected_page_title = st.radio(
            "Dashboard Pages",
            options=page_titles,
            horizontal=True,
            key="dash_active_page",
        )
        active_page = next(p for p in spec.pages if p.title == selected_page_title)
        allowed_vids = set(active_page.visual_ids)
        visible_visuals = [v for v in spec.visuals if v.visual_id in allowed_vids]
    elif len(spec.pages) == 1 and spec.pages[0].visual_ids:
        allowed_vids = set(spec.pages[0].visual_ids)
        visible_visuals = [v for v in spec.visuals if v.visual_id in allowed_vids]

    expanded_id = st.session_state.get("dashboard_expanded_visual_id")
    current_filter_state = get_filter_state()

    if expanded_id:
        expanded_vis = next((v for v in visible_visuals if v.visual_id == expanded_id), None)
        if expanded_vis is not None:
            visible_visuals = [
                expanded_vis.model_copy(
                    update={"position": VisualPosition(row=0, col=0, width=12, height=7)}
                )
            ]
        updated_filter_state = _render_global_slicers(
            df, spec.global_filters, current_filter_state, vertical=False
        )
        if updated_filter_state != current_filter_state:
            set_filter_state(updated_filter_state, sync_widgets=False)
            current_filter_state = updated_filter_state
        left_col = None
        main_col = st.container()
    else:
        st.markdown('<div class="bento-16x9-anchor"></div>', unsafe_allow_html=True)
        left_col, main_col = st.columns([2.6, 9.4], gap="small")
        with left_col:
            sub_text = html_escape(spec.subtitle) if spec.subtitle else ""
            st.markdown(
                f'<div class="bento-hero">'
                f'<div class="bento-hero-title">{html_escape(spec.title)}</div>'
                f'<div class="bento-hero-sub">{sub_text}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            updated_filter_state = _render_global_slicers(
                df, spec.global_filters, current_filter_state, vertical=True
            )
            if updated_filter_state != current_filter_state:
                set_filter_state(updated_filter_state, sync_widgets=False)
                current_filter_state = updated_filter_state

    with main_col:
        if _render_active_filter_chips(current_filter_state):
            st.rerun()

    etl_result = st.session_state.get("etl_result")
    duckdb_path_str = str(etl_result.duckdb_path) if etl_result is not None else None
    audit_db_path_str = (
        str(etl_result.duckdb_path.parent / "audit.db") if etl_result is not None else None
    )
    analytics_table = etl_result.duckdb_tables.get("analytics") if etl_result is not None else None

    spec_digest = _spec_hash(spec)
    filters_digest = current_filter_state.canonical_hash()
    state_json = current_filter_state.model_dump_json()
    cols_tuple = tuple(str(c) for c in df.columns)

    with st.spinner("Updating filtered visuals..."):
        filtered_main_df = _cached_filtered_dataframe(
            spec_digest,
            filters_digest,
            None,
            duckdb_path_str,
            audit_db_path_str,
            analytics_table,
            cols_tuple,
            state_json,
            df,
        )

    query_data_map: dict[str, pd.DataFrame] = {
        "main": filtered_main_df,
        **st.session_state.get("dashboard_query_data", {}),
    }

    primary_date_col = next(
        (
            str(c)
            for c in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[c]) or "date" in str(c).lower()
        ),
        None,
    )

    drill_levels: dict[str, int] = st.session_state.get("dashboard_drill_levels", {})
    profile_obj = st.session_state.get("profile")
    st.session_state["latest_report_snapshot"] = build_report_snapshot(
        spec,
        filter_state=current_filter_state,
        drill_levels=drill_levels,
        dataset_name=profile_obj.dataset_name if profile_obj is not None else spec.dataset_name,
        source_row_count=len(df),
        filtered_row_count=len(filtered_main_df),
    )

    tile_kwargs: dict[str, Any] = {
        "df": df,
        "query_data_map": query_data_map,
        "current_filter_state": current_filter_state,
        "drill_levels": drill_levels,
        "primary_date_col": primary_date_col,
        "spec_digest": spec_digest,
        "filters_digest": filters_digest,
        "duckdb_path_str": duckdb_path_str,
        "audit_db_path_str": audit_db_path_str,
        "analytics_table": analytics_table,
        "cols_tuple": cols_tuple,
        "state_json": state_json,
        "expanded_id": expanded_id,
    }

    if expanded_id:
        left_visuals: list[VisualSpec] = []
        main_visuals = visible_visuals
    else:
        left_visuals, main_visuals = partition_bento_visuals(visible_visuals)

    if left_col is not None and left_visuals:
        with left_col:
            for l_vis in left_visuals:
                _render_single_visual_tile(spec, l_vis, height_override=200, **tile_kwargs)

    rows_map: dict[int, list[VisualSpec]] = defaultdict(list)
    for vis in main_visuals:
        rows_map[vis.position.row].append(vis)

    sorted_rows = sorted(rows_map.keys())
    with main_col:
        for r_order, row_idx in enumerate(sorted_rows):
            row_visuals = sorted(rows_map[row_idx], key=lambda v: v.position.col)
            weights = [max(1, v.position.width) for v in row_visuals]
            row_cols = st.columns(weights, gap="small")
            is_kpi_row = all(v.chart_type in {"card", "kpi_card"} for v in row_visuals)
            row_h = None if (expanded_id or is_kpi_row) else (315 if r_order <= 1 else 285)

            for col_widget, vis in zip(row_cols, row_visuals, strict=True):
                with col_widget:
                    _render_single_visual_tile(spec, vis, height_override=row_h, **tile_kwargs)


# ==============================================================================
# Page 6: Export (pages/export_page.py)
# ==============================================================================


def render_export_page() -> None:
    """Render the Export Streamlit page driven by the shared `ReportSnapshot`."""
    st.title("Export Reports & Data Packages")
    df = get_working_dataframe()
    profile = st.session_state.get("profile")

    if df is None or profile is None:
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    approved_kpis = st.session_state.get("approved_kpis", [])
    spec = get_dashboard_spec()
    if spec is None:
        recs = recommend_charts(profile, query_id="main")
        if recs:
            spec = apply_template(
                "executive_summary",
                profile,
                recs,
                query_id="main",
                theme_id="powerbi_classic",
            )
            spec = spec.model_copy(
                update={
                    "density": "compact",
                    "visuals": [v for v in spec.visuals if v.chart_type != "table"],
                }
            )
        else:
            spec = build_fallback_dashboard_spec(
                kpis=approved_kpis,
                query_data={"main": df},
                user_goal=st.session_state.get("user_goal", "Analytics Dashboard"),
                dataset_name=profile.dataset_name,
            )
        set_dashboard_spec(spec, record_history=False)

    filter_state = get_filter_state()
    drill_levels = st.session_state.get("dashboard_drill_levels", {})
    all_pages = resolve_snapshot_pages(spec)
    theme = get_dashboard_theme(spec.theme_id)

    st.subheader("Export Scope & Options")
    opt_c1, opt_c2 = st.columns(2)
    with opt_c1:
        page_scope = st.radio(
            "Pages to export",
            options=["All pages (Single A4)", "Current page"],
            horizontal=True,
            key="exp_page_scope",
        )
        selected_page_ids: list[str] | None = None
        if page_scope == "Current page" and all_pages:
            active_title = st.session_state.get("dash_active_page") or all_pages[0].title
            active_page = next((p for p in all_pages if p.title == active_title), all_pages[0])
            selected_page_ids = [active_page.page_id]
            st.caption(f"Selected page: **{active_page.title}**")
    with opt_c2:
        data_scope = st.radio(
            "Linked / Downloadable dataset scope",
            options=["Filtered data", "All data"],
            horizontal=True,
            key="exp_data_scope",
        )

    filtered_df = apply_filter_state(df, filter_state)
    export_df = filtered_df if data_scope == "Filtered data" else df

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", profile.dataset_name).strip("_") or "dataset"
    settings = get_settings()
    exports_dir = (
        settings.analytics_data_dir.parent / "exports"
        if settings.export_dir == Path("exports")
        and settings.analytics_data_dir != Path("data/analytics")
        else settings.export_dir
    )
    exports_dir.mkdir(parents=True, exist_ok=True)
    linked_csv_path = exports_dir / f"{slug}.csv"
    linked_csv_path.write_bytes(export_csv(export_df))
    dataset_link_uri = linked_csv_path.resolve().as_uri()
    dataset_description = build_dataset_description(
        profile,
        st.session_state.get("understanding"),
        profile.dataset_name,
    )

    snapshot = build_report_snapshot(
        spec,
        filter_state=filter_state,
        drill_levels=drill_levels,
        dataset_name=profile.dataset_name,
        dataset_description=dataset_description,
        dataset_link=dataset_link_uri,
        dataset_link_label=f"Open Dataset ({slug}.csv)",
        single_page_a4=True,
        source_row_count=len(df),
        filtered_row_count=len(filtered_df),
        page_ids=selected_page_ids,
        include_data_tables=False,
    )

    st.info(
        f"**Dataset Link:** [{snapshot.dataset_link_label}]({dataset_link_uri}) | "
        f"**Theme:** {theme.name} | **Active Filters:** {snapshot.filter_summary}"
    )
    st.caption(dataset_description)

    query_data = {"main": df, **st.session_state.get("dashboard_query_data", {})}
    with st.spinner("Building A4 report snapshot..."):
        rendered_pages = render_snapshot(snapshot, query_data)

    st.subheader("Report Deliverables")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.spinner("Rendering offline HTML report..."):
            html_bytes = export_html_report(snapshot, rendered_pages)
        st.download_button(
            "Download HTML Report",
            data=html_bytes,
            file_name=f"{slug}_report.html",
            mime="text/html",
            width="stretch",
        )
    with c2:
        pdf_cache_key = (
            f"v5_a4_bento_page2_desc|{snapshot.spec.model_dump_json()}|"
            f"{snapshot.filter_state.canonical_hash()}|"
            f"{snapshot.page_ids}|{snapshot.include_data_tables}|{snapshot.drill_levels}|"
            f"{snapshot.single_page_a4}|{snapshot.dataset_link}|{snapshot.dataset_description}"
        )
        cached_pdf = st.session_state.get("export_pdf_cache")
        pdf_ready = (
            isinstance(cached_pdf, tuple)
            and len(cached_pdf) == 2
            and cached_pdf[0] == pdf_cache_key
        )
        if st.button("Prepare PDF Report", key="btn_prepare_pdf", width="stretch"):
            progress = st.progress(10, text="Preparing HTML layout for PDF rendering...")
            try:
                progress.progress(50, text="Rendering pixel-faithful PDF via headless Chromium...")
                pdf_bytes = export_pdf_report(snapshot, rendered_pages)
                progress.progress(100, text="PDF ready.")
                st.session_state["export_pdf_cache"] = (pdf_cache_key, pdf_bytes)
                pdf_ready = True
            except PDFRendererError as exc:
                progress.empty()
                st.session_state.pop("export_pdf_cache", None)
                st.error(f"PDF renderer unavailable: {exc}")
        if pdf_ready:
            st.download_button(
                "Download PDF Report",
                data=st.session_state["export_pdf_cache"][1],
                file_name=f"{slug}_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
    with c3:
        spec_bytes = export_report_spec_json(spec)
        st.download_button(
            "Download report_spec.json",
            data=spec_bytes,
            file_name="report_spec.json",
            mime="application/json",
            width="stretch",
        )

    st.subheader("Dataset & BI Packages")
    d1, d2, d3 = st.columns(3)
    with d1:
        parquet_bytes = export_parquet(export_df)
        st.download_button(
            "Download Parquet",
            data=parquet_bytes,
            file_name=f"{slug}.parquet",
            mime="application/octet-stream",
            width="stretch",
        )
    with d2:
        csv_bytes = export_csv(export_df)
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name=f"{slug}.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        pbi_bytes = export_powerbi_package(
            spec,
            export_df,
            kpis=approved_kpis,
            profile=profile,
            understanding=st.session_state.get("understanding"),
        )
        st.download_button(
            "Download Power BI Package (.zip)",
            data=pbi_bytes,
            file_name=f"{slug}_powerbi_package.zip",
            mime="application/zip",
            width="stretch",
        )


# ==============================================================================
# Application Entrypoint & Navigation (app.py)
# ==============================================================================


_LOGO_PATH = Path(__file__).resolve().parents[3] / "assets" / "drishtiiq_logo.png"


def _render_sidebar_controls() -> None:
    """Render shared demo-mode controls and active dataset status in sidebar."""
    if _LOGO_PATH.is_file() and not hasattr(st, "logo"):
        st.sidebar.image(str(_LOGO_PATH), width="stretch")
    st.sidebar.divider()
    st.sidebar.subheader("Workspace & Mode")
    demo_enabled = st.sidebar.toggle(
        "Demo Mode (MockLLM, no API key)",
        value=bool(st.session_state.get("demo_mode", True)),
        key="sidebar_demo_toggle",
    )
    st.session_state["demo_mode"] = demo_enabled

    if st.sidebar.button("Load Sample Sales Demo", key="sidebar_load_demo"):
        with st.spinner("Loading sample sales dataset..."):
            load_demo_sales_into_state()
        st.sidebar.success("Sample sales dataset ready.")

    dataset_id = st.session_state.get("dataset_id")
    if dataset_id:
        st.sidebar.caption(f"Active dataset: `{dataset_id}`")
        approved = st.session_state.get("approved_kpis", [])
        st.sidebar.caption(f"Approved KPIs: {len(approved)}")
        if st.session_state.get("etl_result") is not None:
            st.sidebar.caption("ETL / DuckDB: Ready")
    else:
        st.sidebar.caption("No active dataset loaded.")


def main() -> None:
    """Configure Streamlit page layout, logging, state, and multipage navigation."""
    configure_logging(get_settings().log_level)
    st.set_page_config(
        page_title="DrishtiIQ Analytics",
        page_icon=str(_LOGO_PATH) if _LOGO_PATH.is_file() else "📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if _LOGO_PATH.is_file() and hasattr(st, "logo"):
        st.logo(str(_LOGO_PATH), size="large")
    init_session_state()

    pages = [
        st.Page(render_home_page, title="1. Home / Upload", icon="📤", default=True),
        st.Page(render_understand_page, title="2. Understand", icon="🧠"),
        st.Page(render_clean_page, title="3. Clean Data", icon="🧹"),
        st.Page(render_ask_page, title="4. Ask & Analyze", icon="💬"),
        st.Page(render_dashboard_page, title="5. Dashboard", icon="📈"),
        st.Page(render_export_page, title="6. Export", icon="📦"),
    ]

    nav = st.navigation(pages)
    _render_sidebar_controls()
    nav.run()


if __name__ == "__main__":
    main()
