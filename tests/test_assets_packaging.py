"""Packaging and asset-loading tests for non-code prompts, themes, and templates."""

from __future__ import annotations

from importlib import resources

from drishtiiq.ai.understanding import load_prompt_template
from drishtiiq.report.templates import DASHBOARD_TEMPLATES, get_dashboard_template
from drishtiiq.report.themes import DASHBOARD_THEMES, get_dashboard_theme


def test_all_ai_prompts_load_via_package_resources() -> None:
    """Every packaged `.md` prompt under `drishtiiq.ai/prompts` loads cleanly."""
    prompts_dir = resources.files("drishtiiq.ai").joinpath("prompts")
    prompt_files = sorted(
        entry.name for entry in prompts_dir.iterdir() if entry.name.endswith(".md")
    )
    assert len(prompt_files) == 11
    for filename in prompt_files:
        text = load_prompt_template(filename)
        assert text.strip() != ""


def test_all_report_themes_and_templates_load_via_package_resources() -> None:
    """Every packaged theme and template JSON under `drishtiiq.report/assets` loads cleanly."""
    themes_dir = resources.files("drishtiiq.report").joinpath("assets", "themes")
    theme_files = [entry.name for entry in themes_dir.iterdir() if entry.name.endswith(".json")]
    assert len(theme_files) == 8
    assert len(DASHBOARD_THEMES) == 8
    for theme_id in DASHBOARD_THEMES:
        theme = get_dashboard_theme(theme_id)
        assert theme.theme_id == theme_id
        assert len(theme.color_palette) >= 8

    templates_dir = resources.files("drishtiiq.report").joinpath("assets", "templates")
    template_files = [
        entry.name for entry in templates_dir.iterdir() if entry.name.endswith(".json")
    ]
    assert len(template_files) == 8
    assert len(DASHBOARD_TEMPLATES) == 8
    for template_id in DASHBOARD_TEMPLATES:
        template = get_dashboard_template(template_id)
        assert template.template_id == template_id
        assert template.pages
