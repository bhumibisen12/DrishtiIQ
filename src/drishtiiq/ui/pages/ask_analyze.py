"""Page 4: Ask & Analyze — Interactive Dataset Chatbot backed by validated DuckDB SQL."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from drishtiiq.data import DatasetProfile, TransformPlan, run_pipeline
from drishtiiq.logging_setup import get_logger
from drishtiiq.report import (
    DashboardValidationError,
    ReportPage,
    VisualPosition,
    VisualSpec,
    build_fallback_dashboard_spec,
    render_visual,
    validate_dashboard_spec,
)
from drishtiiq.settings import get_settings
from drishtiiq.sql_engine import SQLEngine, SQLExecutionError, SQLValidationError
from drishtiiq.ui.state import (
    get_active_llm_client,
    get_cached_sql_engine,
    get_dashboard_spec,
    get_working_dataframe,
    set_dashboard_spec,
)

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
