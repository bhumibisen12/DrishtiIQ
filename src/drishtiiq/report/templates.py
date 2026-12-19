"""JSON dashboard template loader and deterministic slot-filling engine."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.data.models import DatasetProfile
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import (
    DashboardSpec,
    GlobalFilterSpec,
    ReportPage,
    VisualChartType,
    VisualPosition,
    VisualSpec,
)
from drishtiiq.report.recommender import ChartRecommendation, recommend_charts

logger = get_logger(__name__)

_TEMPLATES_DIR = Path(__file__).resolve().parent / "assets" / "templates"

_LEGACY_TEMPLATE_ALIASES: dict[str, str] = {
    "executive_overview": "executive_summary",
    "operational_kpi": "operations_quality",
}


class TemplateSlot(BaseModel):
    """Single layout slot inside a template page."""

    model_config = ConfigDict(extra="forbid")

    slot_id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    preferred_types: list[VisualChartType] = Field(default_factory=list)
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0, le=11)
    width: int = Field(default=6, ge=1, le=12)
    height: int = Field(default=4, ge=1, le=24)
    column_hints: list[str] = Field(default_factory=list)


class TemplatePage(BaseModel):
    """Logical page inside a `DashboardTemplate`."""

    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    slots: list[TemplateSlot] = Field(default_factory=list)


class DashboardTemplate(BaseModel):
    """Declarative dashboard template loaded from `src/drishtiiq/report/templates/*.json`."""

    model_config = ConfigDict(extra="forbid")

    template_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    preview_layout: list[str] = Field(default_factory=list)
    pages: list[TemplatePage] = Field(default_factory=list)


def _load_all_templates() -> dict[str, DashboardTemplate]:
    templates: dict[str, DashboardTemplate] = {}
    try:
        templates_root = resources.files("drishtiiq.report").joinpath("assets", "templates")
        entries = [entry for entry in templates_root.iterdir() if entry.name.endswith(".json")]
        for entry in sorted(entries, key=lambda item: item.name):
            tpl = DashboardTemplate.model_validate_json(entry.read_text(encoding="utf-8"))
            templates[tpl.template_id] = tpl
        if templates:
            return templates
    except (FileNotFoundError, ModuleNotFoundError):
        pass
    for json_path in sorted(_TEMPLATES_DIR.glob("*.json")):
        tpl = DashboardTemplate.model_validate_json(json_path.read_text(encoding="utf-8"))
        templates[tpl.template_id] = tpl
    return templates


DASHBOARD_TEMPLATES: dict[str, DashboardTemplate] = _load_all_templates()
SUPPORTED_TEMPLATE_IDS: tuple[str, ...] = tuple(DASHBOARD_TEMPLATES.keys())


def get_dashboard_template(template_id: str) -> DashboardTemplate:
    """Resolve a `DashboardTemplate` by ID (or legacy alias)."""
    resolved = _LEGACY_TEMPLATE_ALIASES.get(template_id, template_id)
    if resolved in DASHBOARD_TEMPLATES:
        return DASHBOARD_TEMPLATES[resolved]
    return DASHBOARD_TEMPLATES["executive_summary"]


def list_templates() -> list[DashboardTemplate]:
    """Return all built-in `DashboardTemplate` instances."""
    return list(DASHBOARD_TEMPLATES.values())


def _score_candidate_for_slot(
    rec: ChartRecommendation,
    slot: TemplateSlot,
    *,
    used_x_cols: set[str] | None = None,
) -> int:
    """Compute a deterministic match score between a recommender chart and a template slot."""
    score = rec.score
    ctype = rec.visual.chart_type
    if ctype in slot.preferred_types:
        pref_idx = slot.preferred_types.index(ctype)
        score += 1000 - pref_idx * 50
    elif rec.category == slot.role:
        score += 300
    elif (
        slot.role == "kpi"
        and (
            ctype in {"card", "kpi_card", "gauge"}
            or (ctype == "multi_row_card" and not rec.visual.x_column)
        )
    ) or (slot.role == "table" and ctype in {"table", "matrix"}):
        score += 250

    if slot.role == "scorecard" and ctype == "multi_row_card" and rec.visual.x_column:
        score += 400
    if slot.slot_id.startswith("top") and rec.visual.top_n is not None:
        score += 350

    if (
        used_x_cols is not None
        and rec.visual.x_column
        and slot.role not in {"kpi", "scorecard"}
        and rec.visual.x_column not in used_x_cols
    ):
        score += 150

    if slot.column_hints:
        referenced = " ".join(
            [
                rec.visual.x_column or "",
                *rec.visual.y_columns,
                rec.visual.color_column or "",
            ]
        ).lower()
        for hint in slot.column_hints:
            if hint.lower() in referenced:
                score += 120

    return score


def _width_to_presets(width: int) -> tuple[str, str]:
    if width <= 4:
        return "sm", "third"
    if width <= 8:
        return "md", "half"
    return "full", "full"


def apply_template(
    template_id: str,
    profile: DatasetProfile,
    recommendations: Sequence[ChartRecommendation] | None = None,
    *,
    current_spec: DashboardSpec | None = None,
    query_id: str = "main",
    theme_id: str | None = None,
) -> DashboardSpec:
    """Fill `template_id` slots using deterministic recommender output, preserving edits/filters."""
    template = get_dashboard_template(template_id)
    recs = (
        list(recommendations)
        if recommendations is not None
        else recommend_charts(profile, query_id=query_id)
    )
    if not recs:
        raise ValueError(
            f"No chart recommendations available for dataset '{profile.dataset_name}'."
        )

    used_indices: set[int] = set()
    used_x_cols: set[str] = set()
    slotted_visuals: list[VisualSpec] = []
    built_pages: list[ReportPage] = []

    for tpl_page in template.pages:
        page_visual_ids: list[str] = []
        for slot in tpl_page.slots:
            available = [(idx, rec) for idx, rec in enumerate(recs) if idx not in used_indices]
            if not available:
                break

            best_idx, best_rec = max(
                available,
                key=lambda pair: (
                    _score_candidate_for_slot(pair[1], slot, used_x_cols=used_x_cols),
                    -pair[0],
                ),
            )
            used_indices.add(best_idx)
            if best_rec.visual.x_column and slot.role not in {"kpi", "scorecard"}:
                used_x_cols.add(best_rec.visual.x_column)

            size_val, layout_w = _width_to_presets(slot.width)
            pos = VisualPosition(
                row=slot.row,
                col=slot.col,
                width=slot.width,
                height=slot.height,
            )
            slotted_vis = best_rec.visual.model_copy(
                update={
                    "visual_id": f"{slot.slot_id}_{best_rec.visual.chart_type}",
                    "position": pos,
                    "size": size_val,
                    "layout_width": layout_w,
                }
            )
            slotted_visuals.append(slotted_vis)
            page_visual_ids.append(slotted_vis.visual_id)

        if page_visual_ids:
            built_pages.append(
                ReportPage(
                    page_id=tpl_page.page_id,
                    title=tpl_page.title,
                    visual_ids=page_visual_ids,
                    description=template.description,
                )
            )

    # Preserve manually added custom visuals (`custom_*`) from current_spec
    if current_spec is not None:
        custom_visuals = [v for v in current_spec.visuals if v.visual_id.startswith("custom_")]
        if custom_visuals:
            max_row = max((v.position.row for v in slotted_visuals), default=-1)
            for offset, cvis in enumerate(custom_visuals, start=1):
                updated_pos = cvis.position.model_copy(update={"row": max_row + offset, "col": 0})
                slotted_visuals.append(cvis.model_copy(update={"position": updated_pos}))
                if built_pages:
                    built_pages[0].visual_ids.append(cvis.visual_id)

    # Preserve existing global_filters if present, else infer from profile
    if current_spec is not None and current_spec.global_filters:
        global_filters = list(current_spec.global_filters)
    else:
        date_cols = [c.name for c in profile.columns if c.semantic_type == "date"]
        cat_cols = [
            c.name
            for c in profile.columns
            if c.semantic_type in {"category", "geo"} and 2 <= (c.unique_count or 0) <= 30
        ]
        global_filters = [
            GlobalFilterSpec(column=c, filter_type="date_range") for c in date_cols[:1]
        ] + [GlobalFilterSpec(column=c, filter_type="multiselect") for c in cat_cols[:2]]

    resolved_theme = theme_id or (current_spec.theme_id if current_spec else "powerbi_classic")
    resolved_title = (
        current_spec.title
        if current_spec is not None
        else f"{profile.dataset_name.replace('_', ' ').title()} — {template.name}"
    )

    spec = DashboardSpec(
        report_id=current_spec.report_id if current_spec else f"dash_{template.template_id}",
        title=resolved_title,
        subtitle=template.description,
        dataset_name=profile.dataset_name,
        summary=f"Template: {template.name}",
        theme_id=resolved_theme,
        template_id=template.template_id,
        kpis=current_spec.kpis if current_spec else [],
        pages=built_pages,
        global_filters=global_filters,
        visuals=slotted_visuals,
        density=current_spec.density if current_spec else "comfortable",
        font_family=current_spec.font_family if current_spec else None,
        custom_palette=current_spec.custom_palette if current_spec else [],
    )
    logger.info(
        f"Applied template '{template.template_id}' to '{profile.dataset_name}' "
        f"({len(slotted_visuals)} visuals across {len(built_pages)} page(s))"
    )
    return spec
