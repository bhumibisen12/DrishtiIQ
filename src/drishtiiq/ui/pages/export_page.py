"""Page 6: Export — faithful HTML, PDF, Parquet/CSV, report_spec.json, and Power BI."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from drishtiiq.export import (
    PDFRendererError,
    export_csv,
    export_html_report,
    export_parquet,
    export_pdf_report,
    export_powerbi_package,
    export_report_spec_json,
)
from drishtiiq.logging_setup import get_logger
from drishtiiq.report import (
    apply_filter_state,
    apply_template,
    build_dataset_description,
    build_fallback_dashboard_spec,
    build_report_snapshot,
    get_dashboard_theme,
    recommend_charts,
    render_snapshot,
    resolve_snapshot_pages,
)
from drishtiiq.settings import get_settings
from drishtiiq.ui.state import (
    get_dashboard_spec,
    get_filter_state,
    get_working_dataframe,
    set_dashboard_spec,
)

logger = get_logger(__name__)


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
