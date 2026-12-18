"""Dashboard designer orchestrating AI `DashboardSpec` generation with fallback."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import pandas as pd

from drishtiiq.ai.client import LLMClient, LLMError, create_llm_client
from drishtiiq.ai.models import KPI, SuggestedKPI
from drishtiiq.ai.understanding import load_prompt_template
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import (
    DashboardSpec,
    DashboardValidationError,
    QueryResultMetadata,
)
from drishtiiq.report.validator import (
    _normalize_metadata_map,
    build_fallback_dashboard_spec,
    validate_dashboard_spec,
)

logger = get_logger(__name__)


def design_dashboard(
    kpis: Sequence[KPI | SuggestedKPI],
    query_results: Mapping[str, pd.DataFrame | QueryResultMetadata],
    user_goal: str,
    *,
    dataset_name: str = "dataset",
    theme_id: str = "powerbi_classic",
    template_id: str = "executive_summary",
    llm_client: LLMClient | None = None,
    max_pie_categories: int = 12,
) -> tuple[DashboardSpec, bool]:
    """Design a validated `DashboardSpec` via AI, falling back deterministically if invalid.

    Returns `(dashboard_spec, used_fallback)`.
    """
    metadata_map = _normalize_metadata_map(query_results)
    if not metadata_map:
        raise DashboardValidationError(
            "query_results must contain at least one dataset or metadata."
        )

    system_prompt = load_prompt_template("report_system.md")
    user_template = load_prompt_template("report_user.md")

    kpi_payload = json.dumps([k.model_dump() for k in kpis], separators=(",", ":"))
    meta_payload = json.dumps(
        {qid: meta.model_dump() for qid, meta in metadata_map.items()},
        separators=(",", ":"),
    )
    rendered_prompt = (
        user_template.replace("{dataset_name}", dataset_name)
        .replace("{user_goal}", user_goal.strip() or "Executive summary dashboard")
        .replace("{kpi_definitions}", kpi_payload)
        .replace("{query_metadata}", meta_payload)
    )

    client = llm_client or create_llm_client()
    try:
        candidate = client.generate_structured(
            system_prompt=system_prompt,
            user_prompt=rendered_prompt,
            response_model=DashboardSpec,
        )
        candidate = candidate.model_copy(update={"theme_id": theme_id, "template_id": template_id})
        validated = validate_dashboard_spec(
            candidate,
            metadata_map,
            max_pie_categories=max_pie_categories,
        )
        logger.info(f"AI DashboardSpec validated cleanly with {len(validated.visuals)} visuals")
        return validated, False
    except (LLMError, DashboardValidationError) as exc:
        logger.warning(f"AI DashboardSpec invalid ({exc}); using deterministic fallback layout")
        fallback = build_fallback_dashboard_spec(
            kpis=kpis,
            query_data=metadata_map,
            user_goal=user_goal,
            dataset_name=dataset_name,
            theme_id=theme_id,
            template_id=template_id,
        )
        validated_fallback = validate_dashboard_spec(
            fallback,
            metadata_map,
            max_pie_categories=max_pie_categories,
        )
        return validated_fallback, True


design_report = design_dashboard
