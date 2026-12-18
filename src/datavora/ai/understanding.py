"""AI dataset understanding and human-in-the-loop KPI review."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from datavora.ai.client import LLMClient, create_llm_client
from datavora.ai.models import (
    ColumnDescription,
    DatasetUnderstanding,
    KPIEdit,
    SuggestedKPI,
)
from datavora.etl.models import TransformPlan
from datavora.logging_setup import get_logger
from datavora.profiling.models import DatasetProfile
from datavora.profiling.profiler import build_llm_summary

logger = get_logger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_MAX_ALLOWED_SAMPLES = 5


def load_prompt_template(filename: str) -> str:
    """Load a prompt template from `src/datavora/ai/prompts/`."""
    try:
        resource = resources.files("datavora.ai").joinpath("prompts", filename)
        if resource.is_file():
            return resource.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, ModuleNotFoundError):
        pass
    path = _PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _render_user_prompt(template: str, user_prompt: str, dataset_summary: str) -> str:
    """Substitute placeholders without interpreting JSON braces in `dataset_summary`."""
    rendered = template.replace("{user_prompt}", user_prompt.strip())
    return rendered.replace("{dataset_summary}", dataset_summary)


def _validate_against_profile(
    understanding: DatasetUnderstanding,
    profile: DatasetProfile,
) -> DatasetUnderstanding:
    """Ensure AI-suggested column references exist in the profiled dataset."""
    valid_cols = {col.name for col in profile.columns}

    filtered_descriptions: list[ColumnDescription] = []
    for item in understanding.column_descriptions:
        if item.column_name in valid_cols:
            filtered_descriptions.append(item)
        else:
            logger.warning(f"Dropping unknown column description '{item.column_name}'")

    filtered_dims: list[str] = []
    for dim in understanding.recommended_dimensions:
        if dim in valid_cols:
            filtered_dims.append(dim)
        else:
            logger.warning(f"Dropping unknown recommended dimension '{dim}'")

    date_col = understanding.recommended_date_column
    if date_col is not None and date_col not in valid_cols:
        logger.warning(f"Clearing unknown recommended_date_column '{date_col}'")
        date_col = None

    validated_kpis: list[SuggestedKPI] = []
    for kpi in understanding.suggested_kpis:
        clean_req = [c for c in kpi.required_columns if c in valid_cols]
        if len(clean_req) != len(kpi.required_columns):
            dropped = set(kpi.required_columns) - set(clean_req)
            logger.warning(f"KPI '{kpi.name}' referenced unknown columns {sorted(dropped)}")
        validated_kpis.append(kpi.model_copy(update={"required_columns": clean_req}))

    return understanding.model_copy(
        update={
            "column_descriptions": filtered_descriptions,
            "recommended_dimensions": filtered_dims,
            "recommended_date_column": date_col,
            "suggested_kpis": validated_kpis,
        }
    )


def understand_dataset(
    profile: DatasetProfile,
    user_prompt: str,
    llm_client: LLMClient | None = None,
    *,
    max_samples: int = _MAX_ALLOWED_SAMPLES,
) -> DatasetUnderstanding:
    """Interpret a compact `DatasetProfile` summary and user prompt via structured LLM output."""
    if not user_prompt or not user_prompt.strip():
        raise ValueError("user_prompt must not be empty.")
    if not 1 <= max_samples <= _MAX_ALLOWED_SAMPLES:
        raise ValueError(f"max_samples must be between 1 and {_MAX_ALLOWED_SAMPLES}.")

    summary_json = build_llm_summary(profile, max_samples=max_samples)
    system_prompt = load_prompt_template("understanding_system.md")
    user_template = load_prompt_template("understanding_user.md")
    rendered_user_prompt = _render_user_prompt(user_template, user_prompt, summary_json)

    client = llm_client or create_llm_client()
    logger.info(f"Running AI dataset understanding for '{profile.dataset_name}'")
    raw_understanding = client.generate_structured(
        system_prompt=system_prompt,
        user_prompt=rendered_user_prompt,
        response_model=DatasetUnderstanding,
    )
    return _validate_against_profile(raw_understanding, profile)


def _find_kpi_index(kpis: list[SuggestedKPI], target_name: str | None) -> int:
    """Locate a KPI by exact name or raise ValueError."""
    if not target_name:
        raise ValueError("target_name is required for approve, reject, and edit actions.")
    for idx, kpi in enumerate(kpis):
        if kpi.name == target_name:
            return idx
    raise ValueError(f"KPI '{target_name}' not found in suggested_kpis.")


def review_kpis(
    understanding: DatasetUnderstanding,
    edits: Sequence[KPIEdit] | None = None,
    *,
    approved_names: Sequence[str] | None = None,
    valid_columns: set[str] | None = None,
) -> DatasetUnderstanding:
    """Apply user approvals, rejections, edits, or additions to suggested KPIs."""
    updated_kpis = [kpi.model_copy(deep=True) for kpi in understanding.suggested_kpis]

    if approved_names is not None:
        approved_set = set(approved_names)
        updated_kpis = [
            kpi.model_copy(update={"approved": kpi.name in approved_set}) for kpi in updated_kpis
        ]

    for edit in edits or ():
        if edit.action == "approve":
            idx = _find_kpi_index(updated_kpis, edit.target_name)
            updated_kpis[idx] = updated_kpis[idx].model_copy(update={"approved": True})
        elif edit.action == "reject":
            idx = _find_kpi_index(updated_kpis, edit.target_name)
            updated_kpis[idx] = updated_kpis[idx].model_copy(update={"approved": False})
        elif edit.action == "edit":
            idx = _find_kpi_index(updated_kpis, edit.target_name)
            patch: dict[str, object] = {"approved": True}
            for field in ("name", "formula", "required_columns", "grain", "description", "unit"):
                val = getattr(edit, field)
                if val is not None:
                    patch[field] = val
            updated_kpis[idx] = updated_kpis[idx].model_copy(update=patch)
        elif edit.action == "add":
            if not edit.name or not edit.formula or not edit.grain:
                raise ValueError("Adding a KPI requires name, formula, and grain.")
            updated_kpis.append(
                SuggestedKPI(
                    name=edit.name,
                    formula=edit.formula,
                    required_columns=edit.required_columns or [],
                    grain=edit.grain,
                    description=edit.description,
                    unit=edit.unit,
                    approved=True,
                )
            )

    if valid_columns is not None:
        for kpi in updated_kpis:
            if kpi.approved:
                unknown = set(kpi.required_columns) - valid_columns
                if unknown:
                    raise ValueError(
                        f"Approved KPI '{kpi.name}' references unknown columns: {sorted(unknown)}"
                    )

    return understanding.model_copy(update={"suggested_kpis": updated_kpis})


def get_approved_kpis(understanding: DatasetUnderstanding) -> list[SuggestedKPI]:
    """Return only the KPIs approved by the user for downstream planning."""
    return [kpi for kpi in understanding.suggested_kpis if kpi.approved]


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
