"""Tests for DashboardSpec model, validator, JSON persistence, and undo/redo history."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from drishtiiq.report import (
    MAX_DASHBOARD_HISTORY,
    DashboardHistory,
    DashboardPage,
    DashboardSpec,
    DashboardValidationError,
    GlobalFilterSpec,
    VisualInteractions,
    VisualPosition,
    VisualSpec,
    collect_report_validation_errors,
    list_saved_dashboards,
    load_dashboard_spec,
    render_dashboard,
    save_dashboard_spec,
    validate_dashboard_spec,
)


def _sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-15", "2026-02-01", "2026-02-15"]),
            "region": ["North", "South", "North", "East"],
            "category": ["Software", "Hardware", "Services", "Software"],
            "revenue": [1200.0, 800.0, 950.0, 1400.0],
            "units": [10, 5, 7, 12],
        }
    )


def test_dashboard_spec_full_schema_round_trip_and_render() -> None:
    """DashboardSpec supports theme_id, template_id, global_filters, position, and interactions."""
    df = _sales_df()
    spec = DashboardSpec(
        dashboard_id="exec_sales_v1",
        title="Executive Revenue Dashboard",
        theme_id="corporate_slate",
        template_id="operational_kpi",
        pages=[
            DashboardPage(
                page_id="p_exec",
                title="Overview",
                visual_ids=["v_kpi", "v_bar"],
            )
        ],
        global_filters=[
            GlobalFilterSpec(column="order_date", filter_type="date_range"),
            GlobalFilterSpec(column="region", filter_type="multiselect"),
        ],
        visuals=[
            VisualSpec(
                id="v_kpi",
                type="card",
                title="Total Revenue",
                query_id="sales",
                y="revenue",
                aggregation="sum",
                size="sm",
                position=VisualPosition(row=0, col=0, width=4, height=2),
            ),
            VisualSpec(
                id="v_bar",
                type="bar",
                title="Revenue by Region",
                query_id="sales",
                x="region",
                y="revenue",
                color="category",
                aggregation="sum",
                sort="desc",
                top_n=5,
                size="md",
                position=VisualPosition(row=1, col=0, width=6, height=4),
                interactions=VisualInteractions(
                    cross_filter=True,
                    drill_path=["region", "category"],
                ),
            ),
        ],
    )

    validated = validate_dashboard_spec(spec, {"sales": df})
    restored = DashboardSpec.model_validate_json(validated.model_dump_json())
    assert restored == validated
    assert restored.theme_id == "corporate_slate"
    assert restored.visuals[1].interactions.cross_filter is True
    assert restored.visuals[1].interactions.drill_path == ["region", "category"]
    assert restored.visuals[1].position.width == 6

    rendered = render_dashboard(restored, {"sales": df})
    assert len(rendered) == 2


def test_dashboard_validator_checks_drill_path_filters_themes_and_dtypes() -> None:
    """Validator catches missing drill_path/filter columns, bad theme_id, and dtype mismatch."""
    df = _sales_df()
    bad_spec = DashboardSpec(
        title="Invalid Spec",
        theme_id="nonexistent_theme",
        global_filters=[
            GlobalFilterSpec(column="revenue", filter_type="date_range"),
            GlobalFilterSpec(column="missing_filter_col", filter_type="multiselect"),
        ],
        visuals=[
            VisualSpec(
                id="v1",
                type="bar",
                title="Invalid Drill",
                query_id="sales",
                x="region",
                y="revenue",
                interactions=VisualInteractions(drill_path=["region", "ghost_drill_col"]),
            ),
            VisualSpec(
                id="v2",
                type="scatter",
                title="Invalid Scatter",
                query_id="sales",
                x="region",
                y="revenue",
            ),
        ],
    )

    errors = collect_report_validation_errors(bad_spec, {"sales": df})
    assert any("nonexistent_theme" in e for e in errors)
    assert any("missing_filter_col" in e for e in errors)
    assert any("Date range filter 'revenue'" in e for e in errors)
    assert any("ghost_drill_col" in e for e in errors)
    assert any("must be numeric" in e for e in errors)

    with pytest.raises(DashboardValidationError):
        validate_dashboard_spec(bad_spec, {"sales": df})


def test_save_and_load_dashboard_spec_json_with_path_safety(tmp_path: Path) -> None:
    """DashboardSpec saves/loads cleanly in data/dashboards/ and sanitizes traversal names."""
    dash_dir = tmp_path / "data" / "dashboards"
    spec = DashboardSpec(
        dashboard_id="rev_board",
        title="Revenue Board",
        theme_id="emerald_modern",
        visuals=[
            VisualSpec(id="v1", type="card", title="Revenue", y="revenue"),
        ],
    )

    saved_path = save_dashboard_spec(spec, name="../../escape_attempt", dashboards_dir=dash_dir)
    assert saved_path.is_file()
    assert saved_path.is_relative_to(dash_dir.resolve())
    assert list_saved_dashboards(dashboards_dir=dash_dir) == ["escape_attempt"]

    loaded = load_dashboard_spec("escape_attempt", dashboards_dir=dash_dir)
    assert loaded == spec


def test_dashboard_history_undo_redo_and_max_50_cap() -> None:
    """Undo/redo restores exact snapshots, clears redo on new edit, and caps at 50."""
    history = DashboardHistory()
    assert history.max_history == MAX_DASHBOARD_HISTORY == 50

    spec_0 = DashboardSpec(title="Version 0")
    spec_1 = DashboardSpec(title="Version 1", theme_id="corporate_slate")
    spec_2 = DashboardSpec(title="Version 2", theme_id="emerald_modern")

    current = history.push_change(spec_0, spec_1)
    current = history.push_change(current, spec_2)
    assert history.can_undo() is True
    assert history.can_redo() is False

    undone = history.undo(current)
    assert undone is not None
    assert undone.title == "Version 1"
    assert history.can_redo() is True

    redone = history.redo(undone)
    assert redone is not None
    assert redone.title == "Version 2"

    # Pushing a new edit after undo clears redo stack
    undone_again = history.undo(redone)
    assert undone_again is not None
    branched = history.push_change(undone_again, DashboardSpec(title="Branched"))
    assert branched.title == "Branched"
    assert history.can_redo() is False

    # Enforce max 50 history depth
    rolling = DashboardSpec(title="Step 0")
    for idx in range(1, 75):
        rolling = history.push_change(rolling, DashboardSpec(title=f"Step {idx}"))

    assert len(history.undo_stack) == 50
    undo_count = 0
    while history.can_undo():
        prev = history.undo(rolling)
        assert prev is not None
        rolling = prev
        undo_count += 1
    assert undo_count == 50
    assert rolling.title == "Step 24"
