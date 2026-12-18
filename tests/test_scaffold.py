"""Tests verifying the Datavora package scaffold and module docstrings."""

from __future__ import annotations

import importlib

import pytest

SCAFFOLD_MODULES = [
    "datavora",
    "datavora.settings",
    "datavora.ai.client",
    "datavora.data",
    "datavora.data.models",
    "datavora.data.loader",
    "datavora.data.profiler",
    "datavora.data.transformer",
    "datavora.data.pipeline",
    "datavora.data.validator",
    "datavora.ai",
    "datavora.ai.models",
    "datavora.ai.understanding",
    "datavora.ai.copilot_models",
    "datavora.ai.copilot_planner",
    "datavora.ai.copilot_applier",
    "datavora.sql_engine",
    "datavora.sql_engine.models",
    "datavora.sql_engine.validator",
    "datavora.sql_engine.executor",
    "datavora.report",
    "datavora.report.models",
    "datavora.report.designer",
    "datavora.report.storage",
    "datavora.report.themes",
    "datavora.report.templates",
    "datavora.export",
    "datavora.export.exporter",
    "datavora.ui",
    "datavora.ui.app",
    "datavora.logging_setup",
    "datavora.models",
    "datavora.verification",
]


@pytest.mark.parametrize("module_name", SCAFFOLD_MODULES)
def test_scaffold_modules_import_with_docstrings(module_name: str) -> None:
    """Every scaffolded module should import cleanly and define a docstring."""
    module = importlib.import_module(module_name)
    assert module.__doc__ is not None
    assert module.__doc__.strip() != ""
