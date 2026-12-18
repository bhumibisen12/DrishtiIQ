"""JSON theme registry for Datavora dashboards."""

from __future__ import annotations

from datavora.report.themes.loader import (
    DASHBOARD_THEMES,
    SUPPORTED_THEME_IDS,
    DashboardTheme,
    get_dashboard_theme,
    is_supported_theme_id,
    list_themes,
)

__all__ = [
    "DASHBOARD_THEMES",
    "SUPPORTED_THEME_IDS",
    "DashboardTheme",
    "get_dashboard_theme",
    "is_supported_theme_id",
    "list_themes",
]
