"""Right-docked Dashboard Copilot chat panel for plain-English dashboard edits."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
import streamlit as st

from datavora.copilot import (
    CopilotChatTurn,
    apply_copilot_plan,
    plan_dashboard_edit,
)
from datavora.profiling import DatasetProfile
from datavora.report import DashboardSpec
from datavora.ui.state import (
    can_undo_dashboard,
    get_active_llm_client,
    get_cached_sql_engine,
    get_filter_state,
    redo_dashboard,
    set_dashboard_spec,
    set_filter_state,
    undo_dashboard,
)
from datavora.utils.logging import get_logger

logger = get_logger(__name__)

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
                use_container_width=True,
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
                                st.dataframe(turn.result_df.head(8), use_container_width=True)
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
                use_container_width=True,
                key="copilot_send_btn",
            )
            if submitted and prompt.strip():
                _run_copilot_message(prompt, spec, df, profile, query_data_map)
                st.rerun()
