"""Page 6: Export — HTML, PDF, Parquet/CSV, dashboard/report_spec.json, and Power BI."""

from __future__ import annotations

import streamlit as st

from datavora.export import (
    export_csv,
    export_html_report,
    export_parquet,
    export_pdf_report,
    export_powerbi_package,
    export_report_spec_json,
)
from datavora.report import build_fallback_dashboard_spec, render_dashboard
from datavora.ui.state import get_dashboard_spec, get_working_dataframe, set_dashboard_spec
from datavora.utils.logging import get_logger

logger = get_logger(__name__)


def render_export_page() -> None:
    """Render the Export Streamlit page driven by `DashboardSpec`."""
    st.title("Export Reports & Data Packages")
    df = get_working_dataframe()
    profile = st.session_state.get("profile")

    if df is None or profile is None:
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    approved_kpis = st.session_state.get("approved_kpis", [])
    spec = get_dashboard_spec()
    if spec is None:
        spec = build_fallback_dashboard_spec(
            kpis=approved_kpis,
            query_data={"main": df},
            user_goal=st.session_state.get("user_goal", "Analytics Dashboard"),
            dataset_name=profile.dataset_name,
        )
        set_dashboard_spec(spec, record_history=False)

    query_data = {"main": df, **st.session_state.get("dashboard_query_data", {})}
    rendered = render_dashboard(spec, query_data)
    slug = profile.dataset_name

    st.subheader("Report Deliverables")
    c1, c2, c3 = st.columns(3)
    with c1:
        html_bytes = export_html_report(spec, rendered)
        st.download_button(
            "Download HTML Report",
            data=html_bytes,
            file_name=f"{slug}_report.html",
            mime="text/html",
            use_container_width=True,
        )
    with c2:
        pdf_bytes = export_pdf_report(spec, df, kpis=approved_kpis)
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"{slug}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with c3:
        spec_bytes = export_report_spec_json(spec)
        st.download_button(
            "Download report_spec.json",
            data=spec_bytes,
            file_name="report_spec.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("Dataset & BI Packages")
    d1, d2, d3 = st.columns(3)
    with d1:
        parquet_bytes = export_parquet(df)
        st.download_button(
            "Download Parquet",
            data=parquet_bytes,
            file_name=f"{slug}.parquet",
            mime="application/octet-stream",
            use_container_width=True,
        )
    with d2:
        csv_bytes = export_csv(df)
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name=f"{slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        pbi_bytes = export_powerbi_package(
            spec,
            df,
            kpis=approved_kpis,
            profile=profile,
            understanding=st.session_state.get("understanding"),
        )
        st.download_button(
            "Download Power BI Package (.zip)",
            data=pbi_bytes,
            file_name=f"{slug}_powerbi_package.zip",
            mime="application/zip",
            use_container_width=True,
        )
