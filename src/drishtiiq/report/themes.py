"""JSON theme loader and Pydantic model for DrishtiIQ dashboards."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

_THEMES_DIR = Path(__file__).resolve().parent / "assets" / "themes"

_LEGACY_THEME_ALIASES: dict[str, str] = {
    "clean_light": "powerbi_classic",
    "corporate_slate": "corporate_blue",
    "emerald_modern": "forest",
}


class DashboardTheme(BaseModel):
    """Visual theme configuration loaded from `src/drishtiiq/report/themes/*.json`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    theme_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    color_palette: list[str] = Field(
        ...,
        min_length=8,
        max_length=12,
        validation_alias=AliasChoices("color_palette", "colorway"),
    )
    background: str = Field(
        default="#F3F4F6",
        validation_alias=AliasChoices("background", "background_color"),
    )
    card_background: str = Field(default="#FFFFFF")
    text_color: str = Field(default="#1F2937")
    accent_color: str = Field(default="#118DFF")
    font_family: str = Field(default="Segoe UI, sans-serif")
    font_sizes: dict[str, int] = Field(default_factory=dict)
    title_style: dict[str, Any] = Field(default_factory=dict)
    border_radius: str = Field(default="8px")
    shadow: str = Field(default="0 1px 4px rgba(15, 23, 42, 0.08)")
    gridline_style: dict[str, Any] = Field(default_factory=dict)
    plotly_template: str = Field(default="plotly_white")

    @property
    def colorway(self) -> list[str]:
        """Compatibility alias for `color_palette`."""
        return self.color_palette

    @property
    def background_color(self) -> str:
        """Compatibility alias for `background`."""
        return self.background


def _load_all_themes() -> dict[str, DashboardTheme]:
    themes: dict[str, DashboardTheme] = {}
    try:
        themes_root = resources.files("drishtiiq.report").joinpath("assets", "themes")
        entries = [entry for entry in themes_root.iterdir() if entry.name.endswith(".json")]
        for entry in sorted(entries, key=lambda item: item.name):
            theme = DashboardTheme.model_validate_json(entry.read_text(encoding="utf-8"))
            themes[theme.theme_id] = theme
        if themes:
            return themes
    except (FileNotFoundError, ModuleNotFoundError):
        pass
    for json_path in sorted(_THEMES_DIR.glob("*.json")):
        theme = DashboardTheme.model_validate_json(json_path.read_text(encoding="utf-8"))
        themes[theme.theme_id] = theme
    return themes


DASHBOARD_THEMES: dict[str, DashboardTheme] = _load_all_themes()
SUPPORTED_THEME_IDS: tuple[str, ...] = tuple(DASHBOARD_THEMES.keys())


def is_supported_theme_id(theme_id: str) -> bool:
    """Return True if `theme_id` is a built-in JSON theme or legacy alias."""
    return theme_id in DASHBOARD_THEMES or theme_id in _LEGACY_THEME_ALIASES


def get_dashboard_theme(theme_id: str) -> DashboardTheme:
    """Resolve `DashboardTheme` by ID (or legacy alias), defaulting to Power BI Classic."""
    resolved_id = _LEGACY_THEME_ALIASES.get(theme_id, theme_id)
    if resolved_id in DASHBOARD_THEMES:
        return DASHBOARD_THEMES[resolved_id]
    return DASHBOARD_THEMES["powerbi_classic"]


def list_themes() -> list[DashboardTheme]:
    """Return all built-in `DashboardTheme` instances sorted by name."""
    return list(DASHBOARD_THEMES.values())
