"""Streamlit application entrypoint for DrishtiIQ."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from drishtiiq.logging_setup import configure_logging  # noqa: E402
from drishtiiq.settings import get_settings  # noqa: E402
from drishtiiq.ui.pages.ask_analyze import render_ask_page  # noqa: E402
from drishtiiq.ui.pages.clean_data import render_clean_page  # noqa: E402
from drishtiiq.ui.pages.dashboard import render_dashboard_page  # noqa: E402
from drishtiiq.ui.pages.export_page import render_export_page  # noqa: E402
from drishtiiq.ui.pages.home_upload import render_home_page  # noqa: E402
from drishtiiq.ui.pages.understand import render_understand_page  # noqa: E402
from drishtiiq.ui.state import (  # noqa: E402
    init_session_state,
    load_demo_sales_into_state,
)


def _render_sidebar_controls() -> None:
    """Render shared demo-mode controls and active dataset status in sidebar."""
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
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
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
