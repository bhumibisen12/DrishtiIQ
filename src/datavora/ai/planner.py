"""AI planning workflows using structured LLM outputs."""

from __future__ import annotations

import json
from collections.abc import Sequence

from datavora.ai.models import SuggestedKPI
from datavora.ai.understanding import load_prompt_template
from datavora.etl.models import TransformPlan
from datavora.llm.client import LLMClient, create_llm_client
from datavora.profiling.models import DatasetProfile
from datavora.profiling.profiler import build_llm_summary
from datavora.utils.logging import get_logger

logger = get_logger(__name__)


def plan_transforms(
    profile: DatasetProfile,
    approved_kpis: Sequence[SuggestedKPI] | None = None,
    llm_client: LLMClient | None = None,
) -> TransformPlan:
    """Generate a typed `TransformPlan` from a dataset profile and approved KPIs."""
    summary_json = build_llm_summary(profile, max_samples=5)
    kpis_payload = json.dumps(
        [kpi.model_dump() for kpi in (approved_kpis or ())],
        separators=(",", ":"),
    )

    system_prompt = load_prompt_template("transform_system.md")
    user_template = load_prompt_template("transform_user.md")
    user_prompt = (
        user_template.replace("{dataset_name}", profile.dataset_name)
        .replace("{approved_kpis}", kpis_payload)
        .replace("{dataset_summary}", summary_json)
    )

    client = llm_client or create_llm_client()
    logger.info(f"Generating TransformPlan for '{profile.dataset_name}'")
    return client.generate_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=TransformPlan,
    )
