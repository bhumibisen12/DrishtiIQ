# Refactor Notes

## Dead-Code & Unused Symbol Candidates

Static AST and repository-wide reference scans (`src/`, `tests/`, `scripts/`) flagged the following unused or legacy-only symbols/files left intentionally intact for review:

1. **`get_typed_state` in `src/drishtiiq/ui/state.py:343`**
   - Evidence: Single occurrence across `src/`, `tests/`, and `scripts/` (its own definition). UI pages read `st.session_state` directly or via helper accessors (`ensure_initialized`, `push_dashboard_spec`, `get_active_filter_state`, etc.).
   - Candidate action: Remove or adopt across UI pages in a follow-up cleanup.

2. **`src/drishtiiq/models.py`**
   - Evidence: Pure re-export hub (`KPI`, `TransformPlan`, `DatasetProfile`, `DashboardSpec`, `ReportSpec`, `QueryPlan`, `QuerySpec`, etc.) imported only by `tests/test_models.py` and verified by `tests/test_scaffold.py`. Zero runtime modules in `src/drishtiiq/` import from `drishtiiq.models`.
   - Retained explicitly to preserve the top-level compatibility API during this behavior-preserving refactor.

3. **Legacy compatibility aliases**
   - `ReportSpec`, `design_report`, `render_report`, `build_fallback_report_spec`, `validate_report_spec`, `DashboardTheme.colorway`, `DashboardTheme.background_color`, and legacy theme/template aliases (`_LEGACY_THEME_ALIASES`, `_LEGACY_TEMPLATE_ALIASES`).
   - Retained per refactor rules (`Keep: all public function/class names and legacy aliases`).

4. **`docs/INTERACTIVITY_CHECKLIST.md`**
   - Evidence: Static manual testing checklist created in Phase 14; not referenced by code, CI, or tests.

## Bugs / Quirks Noticed During Consolidation (Not Fixed Here)

1. **Duplicate field definitions in original `src/drishtiiq/profiling/models.py` (lines 86–96)**:
   - Prior to merging into `src/drishtiiq/data/models.py`, `DatasetProfile` defined `duplicate_row_count`, `duplicate_row_pct`, `candidate_primary_keys`, and `outlier_columns` twice consecutively. Consolidated `DatasetProfile` retains one clean declaration of each field with identical defaults and types.

