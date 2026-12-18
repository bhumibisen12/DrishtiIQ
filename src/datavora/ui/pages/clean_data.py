"""Page 3: Clean Data — Editable TransformPlan, Apply ETL, and Transformation Log."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from datavora.ai import plan_transforms
from datavora.etl import ETLError, TransformPlan, run_pipeline
from datavora.llm import LLMError
from datavora.ui.state import get_active_llm_client
from datavora.utils.logging import get_logger

logger = get_logger(__name__)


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
            st.dataframe(raw_df.head(20), use_container_width=True)
        with col_after:
            st.caption(f"Clean Layer ({len(clean_df)} rows)")
            st.dataframe(clean_df.head(20), use_container_width=True)

        st.subheader("Transformation Log")
        if etl_result.transformation_log:
            log_df = pd.DataFrame([entry.model_dump() for entry in etl_result.transformation_log])
            st.dataframe(log_df, use_container_width=True)
        else:
            st.info("No transformation steps were applied (pass-through to clean/analytics).")
