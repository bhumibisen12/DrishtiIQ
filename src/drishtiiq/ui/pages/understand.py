"""Page 2: Understand — AI business domain, column meanings, and KPI review."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from drishtiiq.ai import KPIEdit, LLMError, get_approved_kpis, review_kpis, understand_dataset
from drishtiiq.logging_setup import get_logger
from drishtiiq.ui.state import get_active_llm_client

logger = get_logger(__name__)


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
