"""Dashboard Copilot planner translating plain English into `CopilotPlan`."""

from __future__ import annotations

import contextlib
import difflib
import json
import re
from collections.abc import Mapping
from typing import Any

from drishtiiq.ai.client import LLMClient, create_llm_client
from drishtiiq.ai.copilot_models import (
    AddFilterOp,
    AddPageOp,
    AddVisualOp,
    ChangeChartTypeOp,
    ClearFiltersOp,
    CopilotPlan,
    ExplainOp,
    MoveVisualOp,
    RedoOp,
    RemoveFilterOp,
    RemoveVisualOp,
    ResizeVisualOp,
    SetAggregationOp,
    SetDateGrainOp,
    SetSortOp,
    SetTemplateOp,
    SetThemeOp,
    SetTitleOp,
    SetTopNOp,
    UndoOp,
)
from drishtiiq.ai.understanding import load_prompt_template
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import DashboardSpec, VisualChartType
from drishtiiq.report.templates import SUPPORTED_TEMPLATE_IDS, list_templates
from drishtiiq.report.themes import SUPPORTED_THEME_IDS, list_themes

logger = get_logger(__name__)

_CHART_TYPE_SYNONYMS: dict[str, VisualChartType] = {
    "pie chart": "pie",
    "pie": "pie",
    "donut chart": "donut",
    "donut": "donut",
    "doughnut": "donut",
    "bar chart": "bar",
    "column chart": "bar",
    "bar": "bar",
    "column": "bar",
    "stacked bar": "stacked_bar",
    "stacked column": "stacked_bar",
    "100% stacked bar": "stacked_bar_100",
    "line chart": "line",
    "trend chart": "line",
    "line": "line",
    "area chart": "area",
    "area": "area",
    "stacked area": "stacked_area",
    "combo chart": "combo",
    "combo": "combo",
    "scatter plot": "scatter",
    "scatter chart": "scatter",
    "scatter": "scatter",
    "bubble chart": "bubble",
    "bubble": "bubble",
    "treemap": "treemap",
    "sunburst": "sunburst",
    "funnel": "funnel",
    "waterfall": "waterfall",
    "pareto": "pareto",
    "histogram": "histogram",
    "box plot": "box",
    "boxplot": "box",
    "violin plot": "violin",
    "violin": "violin",
    "correlation heatmap": "correlation_heatmap",
    "calendar heatmap": "calendar_heatmap",
    "heatmap": "heatmap",
    "map": "map",
    "radar": "radar",
    "sankey": "sankey",
    "kpi card": "card",
    "card": "card",
    "kpi": "card",
    "gauge": "gauge",
    "matrix": "matrix",
    "pivot table": "matrix",
    "table": "table",
}

_STOP_TOKENS = {
    "a",
    "an",
    "the",
    "of",
    "by",
    "for",
    "with",
    "on",
    "in",
    "to",
    "vs",
    "versus",
    "over",
    "per",
    "chart",
    "plot",
    "graph",
    "visual",
    "card",
    "kpi",
    "table",
    "show",
    "showing",
    "add",
    "create",
    "make",
    "new",
    "please",
    "me",
    "only",
    "values",
    "data",
    "breakdown",
    "trend",
    "distribution",
}


def build_schema_dict(schema: Mapping[str, str] | Mapping[str, Any]) -> dict[str, str]:
    """Normalize schema metadata into `{column_name: dtype_str}`."""
    return {str(col): str(dtype) for col, dtype in schema.items()}


def _numeric_columns(schema: Mapping[str, str]) -> list[str]:
    return [
        c
        for c, t in schema.items()
        if any(k in t.lower() for k in ("int", "float", "double", "decimal", "numeric", "measure"))
        and "bool" not in t.lower()
    ]


def _date_columns(schema: Mapping[str, str]) -> list[str]:
    return [
        c
        for c, t in schema.items()
        if any(k in t.lower() for k in ("date", "time")) or "date" in c.lower()
    ]


def _category_columns(schema: Mapping[str, str]) -> list[str]:
    nums = set(_numeric_columns(schema))
    dates = set(_date_columns(schema))
    return [c for c in schema if c not in nums and c not in dates]


def _resolve_column_phrase(
    phrase: str,
    columns: list[str],
    *,
    allow_sales_revenue_alias: bool = True,
) -> tuple[str | None, list[str], bool]:
    """Resolve a natural-language column mention against `columns`.

    Returns `(resolved_col, candidate_matches, is_ambiguous)`.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9_ ]+", " ", phrase).strip().lower()
    if not cleaned:
        return None, [], False

    col_by_lower = {c.lower(): c for c in columns}
    snake = cleaned.replace(" ", "_")
    if cleaned in col_by_lower:
        return col_by_lower[cleaned], [col_by_lower[cleaned]], False
    if snake in col_by_lower:
        return col_by_lower[snake], [col_by_lower[snake]], False

    # Singular/plural match (e.g., "products" -> "product", "regions" -> "region")
    singular = snake[:-1] if snake.endswith("s") and len(snake) > 3 else snake
    if singular in col_by_lower:
        return col_by_lower[singular], [col_by_lower[singular]], False

    # Substring / word-overlap matches (e.g., "sales" matching multiple sales columns)
    tokens = [t for t in cleaned.split() if t not in _STOP_TOKENS]
    if tokens:
        joined = "_".join(tokens)
        if joined in col_by_lower:
            return col_by_lower[joined], [col_by_lower[joined]], False
        matches = [c for c in columns if any(tok in c.lower().split("_") for tok in tokens)]
        if len(matches) == 1:
            return matches[0], matches, False
        if len(matches) > 1:
            return None, matches, True

    # Semantic alias for demo usability ("sales" -> "revenue" when unambiguous)
    if allow_sales_revenue_alias and cleaned in {"sales", "sale"}:
        if "revenue" in col_by_lower:
            return col_by_lower["revenue"], [col_by_lower["revenue"]], False
        if "total_sales" in col_by_lower:
            return col_by_lower["total_sales"], [col_by_lower["total_sales"]], False

    close = difflib.get_close_matches(snake, columns, n=3, cutoff=0.45)
    if not close:
        close = difflib.get_close_matches(cleaned, [c.lower() for c in columns], n=3, cutoff=0.45)
        close = [col_by_lower[c] for c in close if c in col_by_lower]
    return None, close, False


def _detect_chart_type(text_lower: str) -> VisualChartType | None:
    for phrase in sorted(_CHART_TYPE_SYNONYMS.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", text_lower):
            return _CHART_TYPE_SYNONYMS[phrase]
    return None


def _detect_target_hint(
    text_lower: str, spec_dict: dict[str, Any] | None
) -> tuple[str | None, str | None]:
    """Extract target `visual_id` or descriptive `target_hint` from command text."""
    visuals_raw = list((spec_dict or {}).get("visuals", []))
    wants_kpi = any(k in text_lower for k in ("kpi", "card", "gauge"))
    visuals = sorted(
        visuals_raw,
        key=lambda v: (
            1
            if (not wants_kpi and str(v.get("chart_type", "")) in {"card", "kpi_card", "gauge"})
            else 0
        ),
    )
    for vis in visuals:
        vid = str(vis.get("visual_id", ""))
        if vid and vid.lower() in text_lower:
            return vid, vid
        title = str(vis.get("title", "")).lower()
        if title and len(title) >= 4 and title in text_lower:
            return vid, vis.get("title")

    for keyword in (
        "table",
        "matrix",
        "line",
        "area",
        "bar",
        "pie",
        "donut",
        "scatter",
        "treemap",
        "heatmap",
        "funnel",
        "waterfall",
        "pareto",
        "gauge",
        "card",
        "kpi",
    ):
        if re.search(rf"\b{keyword}\b", text_lower):
            for vis in visuals:
                if (
                    keyword in str(vis.get("chart_type", "")).lower()
                    or keyword in str(vis.get("title", "")).lower()
                ):
                    return str(vis["visual_id"]), keyword
            return None, keyword

    # Try matching column names mentioned in target phrase
    for vis in visuals:
        x_col = str(vis.get("x_column") or "").lower()
        y_cols = [str(y).lower() for y in vis.get("y_columns", [])]
        if (x_col and re.search(rf"\b{re.escape(x_col)}\b", text_lower)) or any(
            re.search(rf"\b{re.escape(y)}\b", text_lower) for y in y_cols
        ):
            return str(vis["visual_id"]), x_col or (y_cols[0] if y_cols else None)
    return None, None


def _extract_prompt_context(raw_prompt: str) -> tuple[str, dict[str, Any] | None, dict[str, str]]:
    """Extract user request, spec dict, and schema dict from prompt or raw message."""
    user_match = re.search(
        r"User Request:\s*\n(.*?)\n\s*\nCurrent DashboardSpec",
        raw_prompt,
        re.DOTALL,
    )
    user_message = user_match.group(1).strip() if user_match else raw_prompt.strip()

    fenced = re.findall(r"```json\s*(\{.*?\})\s*```", raw_prompt, re.DOTALL)
    spec_dict: dict[str, Any] | None = None
    schema_dict: dict[str, str] = {}
    if len(fenced) >= 2:
        with contextlib.suppress(json.JSONDecodeError):
            spec_dict = json.loads(fenced[0])
            schema_dict = build_schema_dict(json.loads(fenced[1]))
    elif len(fenced) == 1:
        with contextlib.suppress(json.JSONDecodeError):
            schema_dict = build_schema_dict(json.loads(fenced[0]))
    return user_message, spec_dict, schema_dict


def _resolve_theme_id(text_lower: str) -> str | None:
    for theme in list_themes():
        if theme.theme_id in text_lower or theme.name.lower() in text_lower:
            return theme.theme_id
    alias_hits = {
        "dark": "dark_mode",
        "night": "dark_mode",
        "classic": "powerbi_classic",
        "power bi": "powerbi_classic",
        "powerbi": "powerbi_classic",
        "blue": "corporate_blue",
        "corporate": "corporate_blue",
        "pastel": "pastel",
        "contrast": "high_contrast",
        "minimal": "minimal_mono",
        "mono": "minimal_mono",
        "sunset": "sunset",
        "warm": "sunset",
        "forest": "forest",
        "green": "forest",
    }
    for kw, tid in alias_hits.items():
        if re.search(rf"\b{re.escape(kw)}\b", text_lower):
            return tid
    return None


def _resolve_template_id(text_lower: str) -> str | None:
    for tpl in list_templates():
        if tpl.template_id in text_lower or tpl.name.lower() in text_lower:
            return tpl.template_id
    if "executive" in text_lower:
        return "executive_summary"
    if "sales" in text_lower:
        return "sales_performance"
    if "financial" in text_lower or "finance" in text_lower:
        return "financial_overview"
    if "operations" in text_lower or "quality" in text_lower:
        return "operations_quality"
    if "marketing" in text_lower or "funnel" in text_lower:
        return "marketing_funnel"
    if "hr" in text_lower or "people" in text_lower:
        return "hr_analytics"
    if "minimal" in text_lower or "one-page" in text_lower:
        return "minimal_one_page"
    if "exploratory" in text_lower:
        return "exploratory"
    return None


def _check_ambiguous_or_missing(
    phrase: str,
    columns: list[str],
    *,
    allow_sales_revenue_alias: bool = True,
) -> tuple[str | None, CopilotPlan | None]:
    resolved, candidates, is_ambiguous = _resolve_column_phrase(
        phrase, columns, allow_sales_revenue_alias=allow_sales_revenue_alias
    )
    if is_ambiguous:
        return None, CopilotPlan(
            status="clarify",
            operations=[],
            suggested_columns=candidates,
            clarifying_question=(
                f"Multiple columns match '{phrase}': {', '.join(candidates)}. "
                "Which one would you like to use?"
            ),
            summary="Clarification needed to select the right column.",
        )
    if resolved is None:
        hint = f" Closest match: {', '.join(candidates)}." if candidates else ""
        return None, CopilotPlan(
            status="invalid",
            operations=[],
            suggested_columns=candidates,
            summary=f"Column '{phrase}' does not exist in this dataset.{hint}",
        )
    return resolved, None


def parse_copilot_command_offline(
    user_prompt_or_message: str,
    *,
    spec: DashboardSpec | None = None,
    schema: Mapping[str, str] | None = None,
) -> CopilotPlan:
    """Deterministically parse a plain-English dashboard command into a `CopilotPlan`."""
    extracted_msg, extracted_spec, extracted_schema = _extract_prompt_context(
        user_prompt_or_message
    )
    message = extracted_msg.strip()
    spec_dict = spec.model_dump() if spec is not None else extracted_spec
    schema_map = build_schema_dict(schema) if schema is not None else extracted_schema
    columns = list(schema_map.keys())
    num_cols = _numeric_columns(schema_map)
    date_cols = _date_columns(schema_map)
    cat_cols = _category_columns(schema_map)

    if not message:
        return CopilotPlan(status="invalid", summary="Please enter a dashboard command.")

    lower = message.lower().strip()

    # 1. Undo / Redo
    if re.fullmatch(r"(please\s+)?undo(\s+last(\s+change)?)?\.?", lower):
        return CopilotPlan(
            status="ready",
            operations=[UndoOp()],
            summary="Reverted the last dashboard edit.",
        )
    if re.fullmatch(r"(please\s+)?redo(\s+last(\s+change)?)?\.?", lower):
        return CopilotPlan(
            status="ready",
            operations=[RedoOp()],
            summary="Re-applied the undone dashboard edit.",
        )

    # 2. Clear / Remove filters
    if re.search(r"\b(clear|reset|remove)\s+(all\s+)?filters?\b", lower):
        return CopilotPlan(
            status="ready",
            operations=[ClearFiltersOp()],
            summary="Cleared all active dashboard filters.",
        )
    rem_flt = re.match(r"^(?:remove|clear)\s+(?:the\s+)?(.+?)\s+filter$", lower)
    if rem_flt:
        col_phrase = rem_flt.group(1).strip()
        if col_phrase == "search":
            return CopilotPlan(
                status="ready",
                operations=[RemoveFilterOp(filter_kind="search")],
                summary="Removed search filter.",
            )
        col, err_plan = _check_ambiguous_or_missing(col_phrase, columns)
        if err_plan is not None:
            return err_plan
        return CopilotPlan(
            status="ready",
            operations=[RemoveFilterOp(column=col)],
            summary=f"Removed filter on '{col}'.",
        )

    # 3. Analytical / Data questions -> ExplainOp (SQL engine)
    if lower.endswith("?") or re.match(
        r"^(which|what|who|where|how\s+many|how\s+much|compare|explain|summarize)\b", lower
    ):
        metric: str | None = None
        group: str | None = None
        agg: str = "sum"
        if any(w in lower for w in ("average", "avg", "mean")):
            agg = "avg"
        elif any(w in lower for w in ("count", "how many")):
            agg = "count"
        elif any(w in lower for w in ("lowest", "minimum", "min")):
            agg = "min"
        elif any(w in lower for w in ("highest", "maximum", "max", "top", "most", "best")):
            agg = "sum"

        for c in num_cols:
            if re.search(rf"\b{re.escape(c.lower())}\b", lower):
                metric = c
                break
        if metric is None:
            if "sales" in lower:
                resolved, plan_err = _check_ambiguous_or_missing("sales", columns)
                if plan_err is not None:
                    return plan_err
                metric = resolved
            elif num_cols:
                metric = num_cols[0]

        for c in cat_cols:
            if re.search(rf"\b{re.escape(c.lower())}\b", lower):
                group = c
                break
        if group is None and cat_cols:
            group = cat_cols[0]

        return CopilotPlan(
            status="ready",
            operations=[
                ExplainOp(
                    question=message,
                    metric_column=metric,
                    group_column=group,
                    aggregation=agg,  # type: ignore[arg-type]
                )
            ],
            summary=f"Answered question using validated SQL: {message}",
        )

    # 4. Rename / set dashboard title or subtitle
    title_match = re.match(
        r"^(?:rename|change|set|update)\s+(?:dashboard\s+)?title\s+to\s+[\"']?(.+?)[\"']?\.?$",
        message,
        re.IGNORECASE,
    )
    if title_match:
        new_title = title_match.group(1).strip()
        return CopilotPlan(
            status="ready",
            operations=[SetTitleOp(title=new_title)],
            summary=f"Renamed dashboard title to '{new_title}'.",
        )
    sub_match = re.match(
        r"^(?:set|change|update)\s+subtitle\s+to\s+[\"']?(.+?)[\"']?\.?$",
        message,
        re.IGNORECASE,
    )
    if sub_match:
        cur_title = str((spec_dict or {}).get("title") or "Analytics Dashboard")
        new_sub = sub_match.group(1).strip()
        return CopilotPlan(
            status="ready",
            operations=[SetTitleOp(title=cur_title, subtitle=new_sub)],
            summary=f"Updated dashboard subtitle to '{new_sub}'.",
        )

    # 5. Theme / Density / Template
    if "template" in lower or re.search(r"\b(layout|preset)\b", lower):
        tpl_id = _resolve_template_id(lower)
        if tpl_id:
            return CopilotPlan(
                status="ready",
                operations=[SetTemplateOp(template_id=tpl_id)],
                summary=f"Switched dashboard template to '{tpl_id}'.",
            )
    if any(w in lower for w in ("theme", "dark mode", "light mode")) or re.search(
        r"\bmake it\s+(dark|blue|pastel|minimal|sunset|forest|classic|high contrast)\b", lower
    ):
        theme_id = _resolve_theme_id(lower)
        density = (
            "compact" if "compact" in lower else ("comfortable" if "comfortable" in lower else None)
        )
        if theme_id or density:
            return CopilotPlan(
                status="ready",
                operations=[SetThemeOp(theme_id=theme_id, density=density)],
                summary=f"Updated appearance (theme={theme_id or 'unchanged'}).",
            )
    if "compact" in lower and any(w in lower for w in ("density", "layout", "spacing", "make it")):
        return CopilotPlan(
            status="ready",
            operations=[SetThemeOp(density="compact")],
            summary="Switched layout density to compact.",
        )
    if "comfortable" in lower and any(
        w in lower for w in ("density", "layout", "spacing", "make it")
    ):
        return CopilotPlan(
            status="ready",
            operations=[SetThemeOp(density="comfortable")],
            summary="Switched layout density to comfortable.",
        )

    # 6. Add page
    add_page_m = re.match(
        r"^(?:add|create)\s+(?:a\s+)?(?:new\s+)?page\s+(?:called|named|titled)?\s*[\"']?(.+?)[\"']?\.?$",
        message,
        re.IGNORECASE,
    )
    if add_page_m:
        page_title = add_page_m.group(1).strip()
        return CopilotPlan(
            status="ready",
            operations=[AddPageOp(title=page_title)],
            summary=f"Added dashboard page '{page_title}'.",
        )

    # 7. Filters: "Filter to 2025 only", "Filter region to North", "Search North"
    year_flt = re.search(r"\bfilter\b.*\b(20\d{2}|19\d{2})\b", lower)
    if year_flt:
        yr = year_flt.group(1)
        if not date_cols:
            return CopilotPlan(
                status="invalid",
                summary="Cannot apply year filter: no date column was found in this dataset.",
            )
        return CopilotPlan(
            status="ready",
            operations=[
                AddFilterOp(
                    column=date_cols[0],
                    filter_kind="date_range",
                    date_start=f"{yr}-01-01",
                    date_end=f"{yr}-12-31",
                )
            ],
            summary=f"Filtered '{date_cols[0]}' to {yr}.",
        )

    col_val_flt = re.match(
        r"^filter\s+(?:the\s+)?(.+?)\s+(?:to|=|is|equals)\s+[\"']?(.+?)[\"']?\.?$",
        message,
        re.IGNORECASE,
    )
    if col_val_flt:
        col_phrase = col_val_flt.group(1).strip()
        raw_vals = [v.strip() for v in re.split(r",|\band\b", col_val_flt.group(2)) if v.strip()]
        col, err_plan = _check_ambiguous_or_missing(col_phrase, columns)
        if err_plan is not None:
            return err_plan
        return CopilotPlan(
            status="ready",
            operations=[AddFilterOp(column=col, filter_kind="category", values=raw_vals)],
            summary=f"Filtered '{col}' to {', '.join(raw_vals)}.",
        )

    search_m = re.match(
        r"^(?:search|find)\s+(?:for\s+)?[\"']?(.+?)[\"']?\.?$", message, re.IGNORECASE
    )
    if search_m:
        q = search_m.group(1).strip()
        return CopilotPlan(
            status="ready",
            operations=[AddFilterOp(filter_kind="search", search_query=q)],
            summary=f"Applied global search filter '{q}'.",
        )

    # 8. Remove visual
    if re.match(r"^(?:remove|delete|hide|drop)\s+", lower):
        vid, hint = _detect_target_hint(lower, spec_dict)
        if vid or hint:
            return CopilotPlan(
                status="ready",
                operations=[RemoveVisualOp(visual_id=vid, target_hint=hint)],
                summary=f"Removed visual '{hint or vid}'.",
            )
        return CopilotPlan(
            status="invalid",
            summary=f"Could not identify which visual to remove from '{message}'.",
        )

    # 9. Change chart type: "Change revenue chart to area" / "Convert bar chart to donut"
    change_m = re.match(
        r"^(?:change|convert|switch|turn)\s+(.+?)\s+(?:to|into)\s+(?:an?\s+)?(.+?)\.?$",
        lower,
    )
    if change_m and any(k in change_m.group(2) for k in _CHART_TYPE_SYNONYMS):
        target_part = change_m.group(1).strip()
        new_type = _detect_chart_type(change_m.group(2).strip())
        if new_type:
            vid, hint = _detect_target_hint(target_part, spec_dict)
            if vid is None and hint is None:
                hint = re.sub(r"\b(the|chart|visual|graph|plot)\b", "", target_part).strip()
            return CopilotPlan(
                status="ready",
                operations=[
                    ChangeChartTypeOp(visual_id=vid, target_hint=hint, chart_type=new_type)
                ],
                summary=f"Changed visual '{hint or vid}' to '{new_type}'.",
            )

    # 10. Resize visual: "Make the line chart bigger", "Resize revenue chart to full width"
    if any(w in lower for w in ("bigger", "larger", "wider", "smaller", "narrower", "resize")):
        vid, hint = _detect_target_hint(lower, spec_dict)
        if any(w in lower for w in ("bigger", "larger", "wider")):
            return CopilotPlan(
                status="ready",
                operations=[
                    ResizeVisualOp(visual_id=vid, target_hint=hint, scale_direction="bigger")
                ],
                summary=f"Made '{hint or vid or 'visual'}' larger.",
            )
        if any(w in lower for w in ("smaller", "narrower")):
            return CopilotPlan(
                status="ready",
                operations=[
                    ResizeVisualOp(visual_id=vid, target_hint=hint, scale_direction="smaller")
                ],
                summary=f"Made '{hint or vid or 'visual'}' smaller.",
            )
        size_map = {"full": "full", "large": "lg", "medium": "md", "small": "sm"}
        chosen_size = next((v for k, v in size_map.items() if k in lower), "md")
        return CopilotPlan(
            status="ready",
            operations=[ResizeVisualOp(visual_id=vid, target_hint=hint, size=chosen_size)],  # type: ignore[arg-type]
            summary=f"Resized '{hint or vid or 'visual'}' to {chosen_size}.",
        )

    # 11. Move visual
    move_m = re.search(r"\bmove\b", lower)
    if move_m:
        vid, hint = _detect_target_hint(lower, spec_dict)
        row_m = re.search(r"\brow\s+(\d+)\b", lower)
        col_m = re.search(r"\bcol(?:umn)?\s+(\d+)\b", lower)
        row_val = max(0, int(row_m.group(1))) if row_m else 0
        col_val = min(11, max(0, int(col_m.group(1)))) if col_m else None
        return CopilotPlan(
            status="ready",
            operations=[MoveVisualOp(visual_id=vid, target_hint=hint, row=row_val, col=col_val)],
            summary=f"Moved '{hint or vid or 'visual'}' to row {row_val}.",
        )

    # 12. Top-N: "Show top 5 products", "Limit bar chart to top 10"
    top_m = re.search(r"\btop\s+(\d+)\b(?:\s+([a-zA-Z0-9_ ]+))?", lower)
    if top_m:
        n_val = max(1, int(top_m.group(1)))
        tail = (top_m.group(2) or "").strip()
        vid, hint = _detect_target_hint(lower, spec_dict)
        if tail and tail not in {"items", "rows", "categories", "records"}:
            col, _candidates, is_ambig = _resolve_column_phrase(tail, columns)
            if is_ambig:
                return CopilotPlan(
                    status="clarify",
                    suggested_columns=_candidates,
                    clarifying_question=(
                        f"Multiple columns match '{tail}': {', '.join(_candidates)}. "
                        "Which column should I rank?"
                    ),
                    summary="Clarification needed.",
                )
            if col and col in cat_cols and num_cols:
                # Update existing visual on that x_column if present, else set top_n via hint
                hint = hint or col
        return CopilotPlan(
            status="ready",
            operations=[SetTopNOp(visual_id=vid, target_hint=hint, top_n=n_val, sort="desc")],
            summary=f"Applied Top {n_val} filter to visual.",
        )

    # 13. Sort order: "Sort bar chart ascending" / "Sort descending"
    if re.search(r"\bsort\b", lower):
        vid, hint = _detect_target_hint(lower, spec_dict)
        sort_dir: str = "asc" if any(w in lower for w in ("asc", "ascending", "lowest")) else "desc"
        return CopilotPlan(
            status="ready",
            operations=[SetSortOp(visual_id=vid, target_hint=hint, sort=sort_dir)],  # type: ignore[arg-type]
            summary=f"Sorted visual {sort_dir}.",
        )

    # 14. Aggregation: "Change aggregation to average", "Use avg instead of sum"
    if (
        any(
            w in lower
            for w in ("aggregation", "average", "avg", "mean", "count", "sum", "min", "max")
        )
        and any(act in lower for act in ("change", "set", "use", "switch", "show"))
        and "add " not in lower
    ):
        agg_choice: str | None = None
        for kw, mapped in (
            ("count distinct", "count_distinct"),
            ("distinct", "count_distinct"),
            ("average", "avg"),
            ("mean", "avg"),
            ("avg", "avg"),
            ("count", "count"),
            ("minimum", "min"),
            ("min", "min"),
            ("maximum", "max"),
            ("max", "max"),
            ("sum", "sum"),
        ):
            if re.search(rf"\b{kw}\b", lower):
                agg_choice = mapped
                break
        if (agg_choice and _detect_chart_type(lower) is None) or (
            agg_choice and "aggregation" in lower
        ):
            vid, hint = _detect_target_hint(lower, spec_dict)
            return CopilotPlan(
                status="ready",
                operations=[
                    SetAggregationOp(
                        visual_id=vid,
                        target_hint=hint,
                        aggregation=agg_choice,  # type: ignore[arg-type]
                    )
                ],
                summary=f"Updated aggregation to '{agg_choice}'.",
            )

    # 15. Date grain: "Show trend by quarter", "Set date grain to week"
    grain_m = re.search(
        r"\b(daily|day|weekly|week|monthly|month|quarterly|quarter|yearly|year)\b", lower
    )
    if (
        grain_m
        and (
            "grain" in lower
            or any(w in lower for w in ("by ", "group by ", "trend", "line", "area", "per "))
        )
        and not lower.startswith("add ")
    ):
        grain_norm = {
            "daily": "day",
            "day": "day",
            "weekly": "week",
            "week": "week",
            "monthly": "month",
            "month": "month",
            "quarterly": "quarter",
            "quarter": "quarter",
            "yearly": "year",
            "year": "year",
        }[grain_m.group(1)]
        vid, hint = _detect_target_hint(lower, spec_dict)
        return CopilotPlan(
            status="ready",
            operations=[
                SetDateGrainOp(
                    visual_id=vid,
                    target_hint=hint,
                    date_grain=grain_norm,  # type: ignore[arg-type]
                )
            ],
            summary=f"Updated date grain to '{grain_norm}'.",
        )

    # 16. Add visual: "Add a pie chart of sales by region", "Show sales", etc.
    detected_type = _detect_chart_type(lower)
    is_add_intent = bool(re.match(r"^(?:add|create|plot|build|show|draw|make)\b", lower))
    if is_add_intent or detected_type is not None:
        # Handle "add table" quickly
        if detected_type == "table":
            return CopilotPlan(
                status="ready",
                operations=[
                    AddVisualOp(
                        title="Detail Table",
                        chart_type="table",
                        y_columns=columns[:6],
                        top_n=50,
                        size="full",
                    )
                ],
                summary="Added a Detail Table visual.",
            )
        if detected_type == "correlation_heatmap":
            return CopilotPlan(
                status="ready",
                operations=[
                    AddVisualOp(
                        title="Correlation Matrix",
                        chart_type="correlation_heatmap",
                        y_columns=num_cols[:5],
                        size="md",
                    )
                ],
                summary="Added a Correlation Heatmap visual.",
            )

        # Pattern: "<chart> of <metric> by <dimension>"
        of_by = re.search(
            r"\bof\s+(.+?)\s+(?:by|per|across)\s+(.+?)(?:\s+colored\s+by\s+(.+))?\.?$",
            lower,
        )
        vs_m = re.search(r"\bof\s+(.+?)\s+(?:vs|versus|against)\s+(.+?)\.?$", lower)
        of_only = re.search(r"\b(?:of|for|show)\s+(.+?)\.?$", lower)

        y_col: str | None = None
        x_col: str | None = None
        color_col: str | None = None
        chart_type: VisualChartType = detected_type or "bar"

        if vs_m:
            y_cand, err_p = _check_ambiguous_or_missing(vs_m.group(1).strip(), columns)
            if err_p is not None:
                return err_p
            x_cand, err_p2 = _check_ambiguous_or_missing(vs_m.group(2).strip(), columns)
            if err_p2 is not None:
                return err_p2
            x_col, y_col = x_cand, y_cand
            chart_type = detected_type or "scatter"
        elif of_by:
            metric_phrase = of_by.group(1).strip()
            dim_phrase = of_by.group(2).strip()
            y_col, err_p = _check_ambiguous_or_missing(metric_phrase, columns)
            if err_p is not None:
                return err_p
            x_col, err_p2 = _check_ambiguous_or_missing(dim_phrase, columns)
            if err_p2 is not None:
                return err_p2
            if of_by.group(3):
                color_col, err_p3 = _check_ambiguous_or_missing(of_by.group(3).strip(), columns)
                if err_p3 is not None:
                    return err_p3
        elif of_only:
            target_phrase = re.sub(
                r"\b(a|an|the|pie|bar|line|area|donut|kpi|card|chart|plot|histogram)\b",
                "",
                of_only.group(1),
            ).strip()
            if target_phrase:
                col_cand, err_p = _check_ambiguous_or_missing(target_phrase, columns)
                if err_p is not None:
                    return err_p
                if col_cand in num_cols:
                    y_col = col_cand
                    if chart_type in {"line", "area"} and date_cols:
                        x_col = date_cols[0]
                    elif chart_type not in {
                        "card",
                        "kpi_card",
                        "gauge",
                        "histogram",
                        "box",
                        "violin",
                    }:
                        x_col = cat_cols[0] if cat_cols else (date_cols[0] if date_cols else None)
                else:
                    x_col = col_cand
                    y_col = num_cols[0] if num_cols else None

        if y_col is None and num_cols:
            y_col = num_cols[0]
        if x_col is None and chart_type not in {
            "card",
            "kpi_card",
            "gauge",
            "histogram",
            "box",
            "violin",
        }:
            x_col = (
                date_cols[0]
                if chart_type in {"line", "area", "stacked_area"} and date_cols
                else (cat_cols[0] if cat_cols else None)
            )

        if y_col is None:
            return CopilotPlan(
                status="invalid",
                summary="Could not add chart because no numeric metric column was found.",
            )

        title = (
            f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}"
            if x_col
            else f"{y_col.replace('_', ' ').title()} ({chart_type})"
        )
        return CopilotPlan(
            status="ready",
            operations=[
                AddVisualOp(
                    title=title,
                    chart_type=chart_type,
                    x_column=x_col,
                    y_columns=[y_col],
                    color_column=color_col,
                    aggregation="none"
                    if chart_type in {"scatter", "histogram", "box", "violin"}
                    else "sum",
                    sort="asc" if x_col in date_cols else "desc",
                )
            ],
            summary=f"Added {chart_type} chart '{title}'.",
        )

    return CopilotPlan(
        status="invalid",
        summary=(
            f"I could not understand '{message}'. Try commands like "
            "'Add a pie chart of sales by region', 'Make it dark theme', or 'Undo'."
        ),
    )


def plan_dashboard_edit(
    user_message: str,
    spec: DashboardSpec,
    schema: Mapping[str, str],
    *,
    llm_client: LLMClient | None = None,
) -> CopilotPlan:
    """Translate a user's natural-language dashboard request into a validated `CopilotPlan`."""
    client = llm_client or create_llm_client()
    system_prompt = load_prompt_template("copilot_system.md")
    user_template = load_prompt_template("copilot_user.md")

    compact_spec = {
        "title": spec.title,
        "subtitle": spec.subtitle,
        "theme_id": spec.theme_id,
        "template_id": spec.template_id,
        "density": spec.density,
        "pages": [{"page_id": p.page_id, "title": p.title} for p in spec.pages],
        "global_filters": [f.model_dump() for f in spec.global_filters],
        "visuals": [
            {
                "visual_id": v.visual_id,
                "title": v.title,
                "chart_type": v.chart_type,
                "x_column": v.x_column,
                "y_columns": v.y_columns,
                "color_column": v.color_column,
                "aggregation": v.aggregation,
                "top_n": v.top_n,
                "date_grain": v.date_grain,
                "width": v.position.width,
            }
            for v in spec.visuals
        ],
    }

    user_prompt = (
        user_template.replace("{user_message}", user_message.strip())
        .replace("{dashboard_spec_json}", json.dumps(compact_spec, separators=(",", ":")))
        .replace("{schema_json}", json.dumps(build_schema_dict(schema), separators=(",", ":")))
        .replace("{allowed_themes}", ", ".join(SUPPORTED_THEME_IDS))
        .replace("{allowed_templates}", ", ".join(SUPPORTED_TEMPLATE_IDS))
    )

    plan = client.generate_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=CopilotPlan,
    )
    logger.info(
        f"Copilot planned status={plan.status} with {len(plan.operations)} operation(s) "
        f"for request='{user_message.strip()}'"
    )
    return plan
