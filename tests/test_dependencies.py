"""Regression tests ensuring all `src/` third-party imports are declared."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_check_deps():
    script_path = ROOT / "scripts" / "check_deps.py"
    spec = importlib.util.spec_from_file_location("check_deps", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_src_imports_are_declared() -> None:
    """Every third-party import in `src/` must appear in pyproject.toml and requirements.txt."""
    check_deps = _load_check_deps()
    missing = check_deps.find_missing_dependencies(
        src_dir=ROOT / "src",
        pyproject_path=ROOT / "pyproject.toml",
        requirements_path=ROOT / "requirements.txt",
    )
    assert missing == {}


def test_check_deps_flags_undeclared_import(tmp_path: Path) -> None:
    """Verify check_deps reports packages imported in code but absent from manifests."""
    check_deps = _load_check_deps()
    pkg_dir = tmp_path / "src" / "demo_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "mod.py").write_text("import some_undeclared_pkg\n", encoding="utf-8")

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\ndependencies = ["pandas>=2.2.0"]\n', encoding="utf-8")
    reqs = tmp_path / "requirements.txt"
    reqs.write_text("pandas>=2.2.0\n", encoding="utf-8")

    missing = check_deps.find_missing_dependencies(pkg_dir.parent, pyproject, reqs)
    assert str(pyproject) in missing
    assert "some-undeclared-pkg" in missing[str(pyproject)]
    assert str(reqs) in missing
    assert "some-undeclared-pkg" in missing[str(reqs)]

