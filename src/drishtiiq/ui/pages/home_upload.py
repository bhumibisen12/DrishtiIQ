"""Page 1: Home / Upload — File upload, DB connection, profiling cards, and quality score."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from drishtiiq.data import DatasetProfile, IngestionError, ingest_database, ingest_file
from drishtiiq.logging_setup import get_logger
from drishtiiq.report import (
    DashboardSpec,
    DashboardValidationError,
    ReportPage,
    assign_grid_positions,
    build_dashboard_from_recommendations,
    recommend_charts,
    render_dashboard,
    validate_dashboard_spec,
)
from drishtiiq.settings import get_settings
from drishtiiq.ui.state import (
    compute_data_quality_score,
    get_dashboard_spec,
    load_demo_sales_into_state,
    set_dashboard_spec,
    set_ingested_dataset,
)

logger = get_logger(__name__)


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
