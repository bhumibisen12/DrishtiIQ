"""JSON dashboard template registry and slot-filling engine."""

from __future__ import annotations

from datavora.report.templates.engine import (
    DASHBOARD_TEMPLATES,
    SUPPORTED_TEMPLATE_IDS,
    DashboardTemplate,
    TemplatePage,
    TemplateSlot,
    apply_template,
    get_dashboard_template,
    list_templates,
)

__all__ = [
    "DASHBOARD_TEMPLATES",
    "SUPPORTED_TEMPLATE_IDS",
    "DashboardTemplate",
    "TemplatePage",
    "TemplateSlot",
    "apply_template",
    "get_dashboard_template",
    "list_templates",
]
