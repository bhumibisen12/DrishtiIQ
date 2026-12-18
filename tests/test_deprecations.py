"""Regression tests verifying deprecated `use_container_width` APIs are removed."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datavora.profiling import profile_dataframe

ROOT = Path(__file__).resolve().parents[1]


def test_no_use_container_width_in_src() -> None:
    """Every Streamlit UI file must use `width='stretch'` instead of `use_container_width`."""
    offenders: list[str] = []
    for py_file in sorted((ROOT / "src").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        if "use_container_width" in text:
            offenders.append(str(py_file.relative_to(ROOT)))
    assert offenders == []


def test_ui_render_emits_no_use_container_width_deprecation_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rendering Streamlit UI produces zero `use_container_width` deprecation warnings."""
    df = pd.DataFrame(
        {
            "region": ["North", "South"],
            "revenue": [100.0, 200.0],
            "order_date": ["2026-01-01", "2026-02-01"],
        }
    )
    profile = profile_dataframe(df, dataset_name="dep_check")

    with caplog.at_level(logging.WARNING):
        at = AppTest.from_string(
            """
from datavora.ui.state import init_session_state
from datavora.ui.pages.dashboard import render_dashboard_page
init_session_state()
render_dashboard_page()
            """,
            default_timeout=25,
        )
        at.session_state["analytics_df"] = df
        at.session_state["profile"] = profile
        at.session_state["dashboard_query_data"] = {"main": df}
        at.run()

    assert not at.exception
    assert "use_container_width" not in caplog.text

