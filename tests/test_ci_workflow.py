"""Regression tests verifying GitHub Actions CI workflow configuration and badge."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ci_workflow_checks_ruff_and_fast_pytest_with_lockfile() -> None:
    """Ensure .github/workflows/ci.yml runs on Python 3.12 using requirements.lock."""
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    content = ci_path.read_text(encoding="utf-8")

    assert 'python-version: "3.12"' in content
    assert "requirements.lock" in content
    assert "ruff check ." in content
    assert "ruff format --check ." in content
    assert 'pytest -v -m "not slow"' in content
    assert "scripts/check_deps.py" in content


def test_readme_includes_ci_badge() -> None:
    """Ensure README.md includes the GitHub Actions CI status badge."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "actions/workflows/ci.yml/badge.svg" in readme

