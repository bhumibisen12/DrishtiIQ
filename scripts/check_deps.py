"""Scan `src/` imports and verify all third-party packages are declared in dependencies."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

IMPORT_TO_PACKAGE: dict[str, str] = {
    "dotenv": "python-dotenv",
    "yaml": "pyyaml",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "cv2": "opencv-python",
}

_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def _normalize_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def extract_third_party_imports(src_dir: Path) -> set[str]:
    """Return all top-level non-stdlib, non-local package names imported under `src_dir`."""
    stdlib = sys.stdlib_module_names
    local_pkgs = {p.name for p in src_dir.iterdir() if p.is_dir() and (p / "__init__.py").is_file()}
    found: set[str] = set()

    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib and top not in local_pkgs:
                        found.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                if top not in stdlib and top not in local_pkgs:
                    found.add(top)

    return {_normalize_pkg(IMPORT_TO_PACKAGE.get(pkg, pkg)) for pkg in found}


def parse_pyproject_dependencies(pyproject_path: Path) -> set[str]:
    """Extract normalized runtime dependency names from `pyproject.toml`."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps = list(data.get("project", {}).get("dependencies", []))
    declared: set[str] = set()
    for spec in raw_deps:
        match = _NAME_RE.match(str(spec).strip())
        if match:
            declared.add(_normalize_pkg(match.group(1)))
    return declared


def parse_requirements_dependencies(req_path: Path) -> set[str]:
    """Extract normalized package names from `requirements.txt`."""
    declared: set[str] = set()
    for line in req_path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped or stripped.startswith("-"):
            continue
        match = _NAME_RE.match(stripped)
        if match:
            declared.add(_normalize_pkg(match.group(1)))
    return declared


def find_missing_dependencies(
    src_dir: Path,
    pyproject_path: Path,
    requirements_path: Path | None = None,
) -> dict[str, list[str]]:
    """Return `{source_file: [missing_pkg, ...]}` for any undeclared third-party imports."""
    imported = extract_third_party_imports(src_dir)
    missing: dict[str, list[str]] = {}

    pyproject_deps = parse_pyproject_dependencies(pyproject_path)
    missing_py = sorted(imported - pyproject_deps)
    if missing_py:
        missing[str(pyproject_path)] = missing_py

    if requirements_path is not None:
        req_deps = parse_requirements_dependencies(requirements_path)
        missing_req = sorted(imported - req_deps)
        if missing_req:
            missing[str(requirements_path)] = missing_req

    return missing


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint checking `src/`, `pyproject.toml`, and `requirements.txt`."""
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parents[1]
    missing = find_missing_dependencies(
        src_dir=root / "src",
        pyproject_path=root / "pyproject.toml",
        requirements_path=root / "requirements.txt",
    )
    if missing:
        for manifest, pkgs in missing.items():
            print(f"Missing in {manifest}: {', '.join(pkgs)}", file=sys.stderr)
        return 1
    print("All src/ third-party imports are declared in pyproject.toml and requirements.txt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
