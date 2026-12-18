"""Page 4: Ask & Analyze — Natural-language SQL chat over DuckDB analytics layer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from datavora.config.settings import get_settings
from datavora.etl import TransformPlan, run_pipeline
from datavora.report import (
    DashboardValidationError,
    ReportPage,
    VisualPosition,
    VisualSpec,
    build_fallback_dashboard_spec,
    validate_dashboard_spec,
)
from datavora.sql_engine import SQLExecutionError, SQLValidationError
from datavora.ui.state import (
    get_active_llm_client,
    get_cached_sql_engine,
    get_dashboard_spec,
    get_working_dataframe,
    set_dashboard_spec,
)
from datavora.utils.logging import get_logger

logger = get_logger(__name__)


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
    """Render the Ask & Analyze Streamlit page."""
    st.title("Ask & Analyze (DuckDB SQL)")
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

    question = st.chat_input("Ask your data a question (e.g., Total revenue by region)")
    if question:
        approved_kpis = st.session_state.get("approved_kpis", [])
        with st.spinner("Generating validated DuckDB SQL and executing..."):
            try:
                result = engine.ask_and_execute(
                    question,
                    kpis=approved_kpis,
                    llm_client=get_active_llm_client(),
                    dataset_id=etl_result.dataset_id,
                )
                st.session_state["chat_history"].append(
                    {
                        "id": f"q_{len(st.session_state['chat_history']) + 1}",
                        "question": question,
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
                        "sql": None,
                        "df": None,
                        "elapsed_ms": None,
                        "repaired": False,
                        "error": str(exc),
                    }
                )

    history = st.session_state.get("chat_history", [])
    if not history:
        st.info("Ask a question in the chat bar below to query the DuckDB analytics layer.")
        return

    for idx, turn in enumerate(history):
        with st.chat_message("user"):
            st.write(turn["question"])

        with st.chat_message("assistant"):
            if turn.get("error"):
                st.error(f"Query failed: {turn['error']}")
                continue

            if turn.get("sql"):
                with st.expander("Generated SQL", expanded=False):
                    st.code(turn["sql"], language="sql")

            df_res = turn.get("df")
            if isinstance(df_res, pd.DataFrame):
                repair_badge = " | auto-repaired" if turn.get("repaired") else ""
                preview_limit = get_settings().ui_preview_rows
                total_rows = len(df_res)
                shown_rows = min(preview_limit, total_rows)
                st.caption(
                    f"Returned {total_rows} row(s) in {turn.get('elapsed_ms', 0)} ms"
                    f"{repair_badge} — Showing first {shown_rows} of {total_rows} rows"
                )
                st.dataframe(df_res.head(preview_limit), use_container_width=True)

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
