"""Unit tests for the central dashboard filter engine, chips, selections, and DuckDB SQL."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from drishtiiq.report import (
    FilterState,
    VisualSpec,
    apply_filter_state,
    build_filtered_duckdb_sql,
    build_visual_sql,
    compatible_chart_types,
    compute_kpi_period_delta,
    extract_selection_values,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-02-10", "2026-02-25"]),
            "region": ["North", "South", "North", "East"],
            "category": ["Software", "Hardware", "Services", "Software"],
            "revenue": [100.0, 200.0, 300.0, 400.0],
        }
    )


def test_filter_state_chips_remove_clear_and_hash() -> None:
    """FilterState produces deterministic hashes, chips, single removal, and clear-all."""
    state = FilterState(
        date_ranges={"order_date": ("2026-01-01", "2026-02-15")},
        categories={"region": ["North", "South"]},
        numeric_ranges={"revenue": (150.0, 350.0)},
        search_query="soft",
        cross_filters={"v_bar": ("category", ["Software"])},
    )

    hash_1 = state.canonical_hash()
    state_reordered = FilterState(
        date_ranges={"order_date": ("2026-01-01", "2026-02-15")},
        categories={"region": ["South", "North"]},
        numeric_ranges={"revenue": (150.0, 350.0)},
        search_query="SOFT",
        cross_filters={"v_bar": ("category", ["Software"])},
    )
    assert hash_1 == state_reordered.canonical_hash()

    chips = state.to_active_chips()
    assert len(chips) == 5

    after_rm = state.remove_chip(next(c for c in chips if c.kind == "search"))
    assert after_rm.search_query == ""
    assert len(after_rm.to_active_chips()) == 4

    cleared = after_rm.clear_all()
    assert cleared.to_active_chips() == []


def test_apply_filter_state_slicers_search_and_cross_filter_exclusion() -> None:
    """apply_filter_state applies all slicers and excludes only the source cross-filter."""
    df = _sample_df()
    state = FilterState(
        date_ranges={"order_date": ("2026-01-01", "2026-02-20")},
        categories={"region": ["North", "South"]},
        numeric_ranges={"revenue": (100.0, 350.0)},
        search_query="serv",
        cross_filters={"v_region": ("region", ["North"])},
    )

    # Excluding source visual keeps North/South search match ("Services" on 2026-02-10)
    filtered_all = apply_filter_state(df, state)
    assert len(filtered_all) == 1
    assert filtered_all["category"].iloc[0] == "Services"

    # Cross-filter excluding South when source is not excluded
    cross_only = FilterState(cross_filters={"v_region": ("region", ["South"])})
    assert len(apply_filter_state(df, cross_only)) == 1
    assert len(apply_filter_state(df, cross_only, exclude_source_visual_id="v_region")) == 4


def test_extract_selection_values_across_chart_types() -> None:
    """extract_selection_values handles bar x, pie label, map location, and ignores 'Other'."""
    bar_vis = VisualSpec(id="v1", type="bar", title="Bar", x="region", y="revenue")
    pie_vis = VisualSpec(id="v2", type="donut", title="Donut", x="region", y="revenue")
    map_vis = VisualSpec(id="v3", type="map", title="Map", x="country", y="revenue")

    class _MockSel:
        def __init__(self, points: list[dict[str, object]]) -> None:
            self.selection = {"points": points}

    assert extract_selection_values(
        _MockSel([{"x": "North"}, {"x": "Other"}, {"x": "North"}]), bar_vis
    ) == ["North"]
    assert extract_selection_values(_MockSel([{"label": "Software"}]), pie_vis) == ["Software"]
    assert extract_selection_values(_MockSel([{"location": "Canada"}]), map_vis) == ["Canada"]
    assert extract_selection_values(None, bar_vis) == []


def test_filtered_duckdb_sql_and_visual_sql_execute_cleanly(tmp_path: Path) -> None:
    """build_filtered_duckdb_sql and build_visual_sql produce valid, executable DuckDB SQL."""
    df = _sample_df()
    db_path = tmp_path / "filter_test.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.register("df", df)
        conn.execute("CREATE TABLE analytics_sales AS SELECT * FROM df")

        state = FilterState(
            date_ranges={"order_date": ("2026-01-01", "2026-02-28")},
            categories={"region": ["North", "East"]},
            numeric_ranges={"revenue": (100.0, 500.0)},
            search_query="soft",
        )
        sql = build_filtered_duckdb_sql("analytics_sales", list(df.columns), state, limit=100)
        res = conn.execute(sql).fetchdf()
        assert len(res) == 2
        assert set(res["region"]) == {"North", "East"}

        vis = VisualSpec(
            id="v1",
            type="bar",
            title="Rev by Region",
            x="region",
            y="revenue",
            aggregation="sum",
            sort="desc",
            top_n=5,
        )
        vis_sql = build_visual_sql(vis, "analytics_sales", list(df.columns), state)
        vis_res = conn.execute(vis_sql).fetchdf()
        assert len(vis_res) == 2
        assert float(vis_res["metric_value"].iloc[0]) == pytest.approx(400.0)
    finally:
        conn.close()


def test_kpi_period_delta_and_compatible_chart_types() -> None:
    """compute_kpi_period_delta calculates positive period growth and compatible chart list."""
    df = _sample_df()
    kpi_vis = VisualSpec(id="k1", type="card", title="Revenue", y="revenue", aggregation="sum")
    total, prev, delta_pct = compute_kpi_period_delta(df, kpi_vis, date_col="order_date")
    assert total == pytest.approx(1000.0)
    assert prev == pytest.approx(300.0)  # Jan: 100 + 200
    assert delta_pct == pytest.approx(133.3)  # Feb: 700 vs 300 -> +133.3%

    cat_vis = VisualSpec(id="b1", type="bar", title="By Region", x="region", y="revenue")
    compat = compatible_chart_types(cat_vis, df)
    assert "bar" in compat and "donut" in compat and "pareto" in compat
