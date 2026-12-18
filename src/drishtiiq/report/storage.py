"""Path-safe JSON persistence for `DashboardSpec` under `data/dashboards/`."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import DashboardSpec, DashboardValidationError
from drishtiiq.settings import get_settings

logger = get_logger(__name__)


def _sanitize_dashboard_name(name: str) -> str:
    """Convert an arbitrary dashboard name into a safe JSON filename stem."""
    stem = Path(name).stem if name.lower().endswith(".json") else name
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem.strip()).strip("_-")
    if not cleaned:
        raise DashboardValidationError("Dashboard filename must contain alphanumeric characters.")
    return cleaned


def _resolve_dashboard_path(name: str, dashboards_dir: Path | None = None) -> Path:
    """Resolve `<dashboards_dir>/<safe_name>.json` while enforcing directory containment."""
    root = (dashboards_dir or get_settings().dashboards_dir).resolve()
    safe_stem = _sanitize_dashboard_name(name)
    target = (root / f"{safe_stem}.json").resolve()
    if not target.is_relative_to(root):
        raise DashboardValidationError(f"Invalid dashboard path outside root: {target}")
    return target


def save_dashboard_spec(
    spec: DashboardSpec,
    name: str | None = None,
    *,
    dashboards_dir: Path | None = None,
) -> Path:
    """Serialize and save a `DashboardSpec` as JSON under `data/dashboards/`."""
    target_name = name or spec.report_id or spec.title
    target_path = _resolve_dashboard_path(target_name, dashboards_dir=dashboards_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    logger.info(f"Saved DashboardSpec '{spec.title}' to '{target_path}'")
    return target_path


def load_dashboard_spec(
    name_or_path: str | Path,
    *,
    dashboards_dir: Path | None = None,
) -> DashboardSpec:
    """Load and validate a `DashboardSpec` JSON from `data/dashboards/`."""
    if isinstance(name_or_path, Path) and name_or_path.is_file():
        root = (dashboards_dir or get_settings().dashboards_dir).resolve()
        resolved = name_or_path.resolve()
        if dashboards_dir is not None and not resolved.is_relative_to(root):
            raise DashboardValidationError(f"Dashboard path escapes root directory: {resolved}")
        target_path = resolved
    else:
        target_path = _resolve_dashboard_path(str(name_or_path), dashboards_dir=dashboards_dir)

    if not target_path.is_file():
        raise FileNotFoundError(f"Saved dashboard spec not found: {target_path}")

    spec = DashboardSpec.model_validate_json(target_path.read_text(encoding="utf-8"))
    logger.info(f"Loaded DashboardSpec '{spec.title}' from '{target_path}'")
    return spec


def list_saved_dashboards(*, dashboards_dir: Path | None = None) -> list[str]:
    """Return sorted saved dashboard names (without `.json`) from `data/dashboards/`."""
    root = (dashboards_dir or get_settings().dashboards_dir).resolve()
    if not root.exists():
        return []
    return sorted(p.stem for p in root.glob("*.json") if p.is_file())


MAX_DASHBOARD_HISTORY = 50


@dataclass
class DashboardHistory:
    """Manages immutable JSON snapshots of `DashboardSpec` with bounded undo/redo stacks."""

    max_history: int = MAX_DASHBOARD_HISTORY
    undo_stack: list[str] = field(default_factory=list)
    redo_stack: list[str] = field(default_factory=list)

    def push_change(
        self,
        current_spec: DashboardSpec | None,
        new_spec: DashboardSpec,
    ) -> DashboardSpec:
        """Record `current_spec` before transitioning to `new_spec`, clearing redo stack."""
        if current_spec is not None and current_spec != new_spec:
            self.undo_stack.append(current_spec.model_dump_json())
            if len(self.undo_stack) > self.max_history:
                del self.undo_stack[: len(self.undo_stack) - self.max_history]
            self.redo_stack.clear()
        return new_spec.model_copy(deep=True)

    def can_undo(self) -> bool:
        """Return True if at least one previous `DashboardSpec` version is available."""
        return len(self.undo_stack) > 0

    def can_redo(self) -> bool:
        """Return True if at least one undone `DashboardSpec` version is available."""
        return len(self.redo_stack) > 0

    def undo(self, current_spec: DashboardSpec) -> DashboardSpec | None:
        """Pop the previous `DashboardSpec` snapshot and push current onto redo stack."""
        if not self.undo_stack:
            return None
        previous_json = self.undo_stack.pop()
        self.redo_stack.append(current_spec.model_dump_json())
        if len(self.redo_stack) > self.max_history:
            del self.redo_stack[: len(self.redo_stack) - self.max_history]
        return DashboardSpec.model_validate_json(previous_json)

    def redo(self, current_spec: DashboardSpec) -> DashboardSpec | None:
        """Pop the next `DashboardSpec` snapshot from redo stack and push current to undo."""
        if not self.redo_stack:
            return None
        next_json = self.redo_stack.pop()
        self.undo_stack.append(current_spec.model_dump_json())
        if len(self.undo_stack) > self.max_history:
            del self.undo_stack[: len(self.undo_stack) - self.max_history]
        return DashboardSpec.model_validate_json(next_json)
