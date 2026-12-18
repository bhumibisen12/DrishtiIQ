"""Tests verifying the DrishtiIQ package scaffold and module docstrings."""

from __future__ import annotations

import importlib

import pytest

SCAFFOLD_MODULES = [
    "drishtiiq",
    "drishtiiq.settings",
    "drishtiiq.ai.client",
    "drishtiiq.data",
    "drishtiiq.data.models",
    "drishtiiq.data.loader",
    "drishtiiq.data.profiler",
    "drishtiiq.data.transformer",
    "drishtiiq.data.pipeline",
    "drishtiiq.data.validator",
    "drishtiiq.ai",
    "drishtiiq.ai.models",
    "drishtiiq.ai.understanding",
    "drishtiiq.ai.copilot_models",
    "drishtiiq.ai.copilot_planner",
    "drishtiiq.ai.copilot_applier",
    "drishtiiq.sql_engine",
    "drishtiiq.sql_engine.models",
    "drishtiiq.sql_engine.validator",
    "drishtiiq.sql_engine.executor",
    "drishtiiq.report",
    "drishtiiq.report.models",
    "drishtiiq.report.designer",
    "drishtiiq.report.storage",
    "drishtiiq.report.themes",
    "drishtiiq.report.templates",
    "drishtiiq.export",
    "drishtiiq.export.exporter",
    "drishtiiq.ui",
    "drishtiiq.ui.app",
    "drishtiiq.logging_setup",
    "drishtiiq.models",
    "drishtiiq.verification",
]


@pytest.mark.parametrize("module_name", SCAFFOLD_MODULES)
def test_scaffold_modules_import_with_docstrings(module_name: str) -> None:
    """Every scaffolded module should import cleanly and define a docstring."""
    module = importlib.import_module(module_name)
    assert module.__doc__ is not None
    assert module.__doc__.strip() != ""
