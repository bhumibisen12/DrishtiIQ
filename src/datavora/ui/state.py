"""Shared Streamlit session state, caching, undo/redo history, and demo-mode helpers."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from datavora.ai.models import DatasetUnderstanding, SuggestedKPI
from datavora.config.settings import get_settings
from datavora.etl.models import ETLResult, TransformPlan
from datavora.ingestion import IngestionResult, ingest_file
from datavora.llm import LLMClient, MockLLM, create_llm_client
from datavora.profiling import DatasetProfile, profile_parquet
from datavora.report import (
    MAX_DASHBOARD_HISTORY,
    DashboardHistory,
    DashboardSpec,
    FilterState,
)
from datavora.sql_engine import SQLEngine
from datavora.utils.logging import get_logger

logger = get_logger(__name__)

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
    """Initialize required Datavora session-state keys if absent."""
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
