"""Regression tests for Arrow-compatible column profiling table serialization."""

from __future__ import annotations

import logging

import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from datavora.profiling import profile_dataframe
from datavora.ui.pages.home_upload import build_profile_display_dataframe


def test_mixed_type_profile_table_serializes_to_pyarrow_without_error() -> None:
    """Mixed int, float, date, text, and null profile summary table converts cleanly to Arrow."""
    df = pd.DataFrame(
        {
            "id_int": [1, 2, 3, 4],
            "amount_float": [10.5, 25.75, 42.0, 99.95],
            "order_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"],
            "region": ["North", "South", "East", "West"],
            "all_null": [None, None, None, None],
        }
    )
    profile = profile_dataframe(df, dataset_name="mixed_arrow")
    display_df = build_profile_display_dataframe(profile)

    assert display_df["Min"].map(type).eq(str).all()
    assert display_df["Max"].map(type).eq(str).all()

    arrow_table = pa.Table.from_pandas(display_df)
    assert arrow_table.num_rows == 5


def test_home_upload_profile_renders_without_arrow_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rendering Home / Upload on a mixed-type dataset logs zero ArrowTypeError messages."""
    df = pd.DataFrame(
        {
            "units": [5, 10, 15, 20],
            "revenue": [100.25, 200.5, 300.75, 400.0],
            "order_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"],
            "category": ["Electronics", "Software", "Services", "Electronics"],
        }
    )
    profile = profile_dataframe(df, dataset_name="arrow_ui")

    with caplog.at_level(logging.ERROR):
        at = AppTest.from_string(
            """
from datavora.ui.state import init_session_state
from datavora.ui.pages.home_upload import render_home_page
init_session_state()
render_home_page()
            """,
            default_timeout=20,
        )
        at.session_state["profile"] = profile
        at.session_state["raw_df"] = df
        at.run()

    assert not at.exception
    assert "ArrowTypeError" not in caplog.text

