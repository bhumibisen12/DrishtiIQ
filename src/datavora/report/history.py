"""Immutable undo/redo version history stack (max 50) for `DashboardSpec`."""

from __future__ import annotations

from dataclasses import dataclass, field

from datavora.report.models import DashboardSpec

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
