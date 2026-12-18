"""Provider-agnostic LLM wrapper enforcing Pydantic structured outputs."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from datavora.config.settings import Settings, get_settings
from datavora.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns invalid structured output."""


class LLMClient(Protocol):
    """Protocol implemented by all Datavora LLM clients."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Generate and validate a Pydantic structured response."""


@dataclass(frozen=True)
class RecordedLLMCall:
    """Audit record of a single LLM call captured by `MockLLM`."""

    system_prompt: str
    user_prompt: str
    response_model_name: str


def _extract_json_text(raw_text: str) -> str:
    """Strip optional markdown code fences around JSON output."""
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def _validate_structured_payload(raw_text: str, response_model: type[T]) -> T:
    """Parse raw LLM output text as JSON and validate against `response_model`."""
    cleaned = _extract_json_text(raw_text)
    try:
        return response_model.model_validate_json(cleaned)
    except ValidationError as exc:
        raise LLMError(f"Structured output validation failed: {exc}") from exc


class ProviderLLMClient:
    """Provider-agnostic HTTP LLM client with retries, timeout, and JSON-schema validation."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 30,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        transport: Callable[[str, dict[str, str], dict[str, Any], int], str] | None = None,
    ) -> None:
        self.provider = provider.lower().strip()
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._transport = transport or self._http_post

    def _build_request(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build provider-specific endpoint, headers, and JSON-schema request body."""
        if not self.api_key and self.provider != "ollama":
            raise LLMError(f"Missing API key for LLM provider '{self.provider}'.")

        schema = response_model.model_json_schema()
        schema_instruction = (
            f"{system_prompt}\n\n"
            "Respond strictly with valid JSON conforming to this JSON Schema:\n"
            f"{json.dumps(schema, separators=(',', ':'))}"
        )

        if self.provider in {"openai", "groq", "ollama", "openai_compatible"}:
            default_urls = {
                "openai": "https://api.openai.com/v1",
                "groq": "https://api.groq.com/openai/v1",
                "ollama": "http://localhost:11434/v1",
                "openai_compatible": "https://api.openai.com/v1",
            }
            root = self.base_url or default_urls[self.provider]
            url = f"{root}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            body: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": schema_instruction},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            return url, headers, body

        if self.provider == "gemini":
            root = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
            url = f"{root}/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key or "",
            }
            body = {
                "systemInstruction": {"parts": [{"text": schema_instruction}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, body

        if self.provider == "anthropic":
            root = self.base_url or "https://api.anthropic.com/v1"
            url = f"{root}/messages"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key or "",
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model,
                "max_tokens": 4096,
                "temperature": 0.1,
                "system": schema_instruction,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            return url, headers, body

        raise LLMError(f"Unsupported LLM provider: '{self.provider}'.")

    def _extract_content_text(self, raw_response: str) -> str:
        """Extract assistant text content from provider JSON response envelopes."""
        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Provider returned non-JSON HTTP response: {exc}") from exc

        if self.provider in {"openai", "groq", "ollama", "openai_compatible"}:
            choices = payload.get("choices") or []
            if not choices:
                raise LLMError("OpenAI-compatible response contained no choices.")
            content = choices[0].get("message", {}).get("content", "")
            if not isinstance(content, str) or not content.strip():
                raise LLMError("OpenAI-compatible response contained empty message content.")
            return content

        if self.provider == "gemini":
            candidates = payload.get("candidates") or []
            if not candidates:
                raise LLMError("Gemini response contained no candidates.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
            if not text.strip():
                raise LLMError("Gemini response contained empty text parts.")
            return text

        if self.provider == "anthropic":
            blocks = payload.get("content") or []
            text = "".join(
                block.get("text", "")
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
            if not text.strip():
                raise LLMError("Anthropic response contained empty content blocks.")
            return text

        raise LLMError(f"Unsupported LLM provider: '{self.provider}'.")

    @staticmethod
    def _http_post(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_seconds: int,
    ) -> str:
        """Execute an HTTP POST request with timeout enforcement."""
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise LLMError(f"LLM request timed out after {timeout_seconds}s.") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"LLM network error: {exc.reason}") from exc

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Call the configured LLM with retries, timeout, and Pydantic validation."""
        url, headers, body = self._build_request(system_prompt, user_prompt, response_model)
        last_error: Exception | None = None
        attempts = self.max_retries + 1

        for attempt in range(1, attempts + 1):
            try:
                logger.debug(
                    f"LLM request attempt {attempt}/{attempts} "
                    f"(provider={self.provider}, model={self.model})"
                )
                raw_response = self._transport(url, headers, body, self.timeout_seconds)
                content_text = self._extract_content_text(raw_response)
                return _validate_structured_payload(content_text, response_model)
            except (LLMError, TimeoutError) as exc:
                last_error = exc
                logger.warning(f"LLM attempt {attempt}/{attempts} failed: {exc}")
                if attempt < attempts and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempt)

        raise LLMError(f"LLM failed after {attempts} attempt(s): {last_error}")


class MockLLM:
    """Deterministic mock LLM client for unit tests and offline demo mode."""

    def __init__(
        self,
        responses: Sequence[BaseModel | str | dict[str, Any] | Exception] | None = None,
        responder: Callable[[str, str, type[BaseModel]], BaseModel | str | dict[str, Any]]
        | None = None,
        max_retries: int = 2,
    ) -> None:
        self._responses = list(responses) if responses is not None else []
        self._responder = responder
        self.max_retries = max_retries
        self.calls: list[RecordedLLMCall] = []

    def _next_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> BaseModel | str | dict[str, Any]:
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if self._responder is not None:
            return self._responder(system_prompt, user_prompt, response_model)
        return self._default_offline_response(user_prompt, response_model)

    @staticmethod
    def _default_offline_response(user_prompt: str, response_model: type[T]) -> T:
        """Build a deterministic schema-valid response for offline demo mode."""
        if response_model.__name__ == "DatasetUnderstanding":
            payload = _build_demo_understanding_payload(user_prompt)
            return response_model.model_validate(payload)
        if response_model.__name__ == "TransformPlan":
            payload = _build_demo_transform_plan_payload(user_prompt)
            return response_model.model_validate(payload)
        if response_model.__name__ == "GeneratedSQL":
            payload = _build_demo_sql_payload(user_prompt)
            return response_model.model_validate(payload)
        if response_model.__name__ in {"DashboardSpec", "ReportSpec"}:
            payload = _build_demo_report_payload(user_prompt)
            return response_model.model_validate(payload)
        if response_model.__name__ == "CopilotPlan":
            from datavora.copilot.planner import parse_copilot_command_offline

            plan = parse_copilot_command_offline(user_prompt)
            return response_model.model_validate(plan.model_dump())
        raise LLMError(
            f"MockLLM has no queued response or offline generator for {response_model.__name__}."
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Return a validated structured response using queued/demo outputs with retries."""
        last_error: Exception | None = None
        attempts = self.max_retries + 1

        for attempt in range(1, attempts + 1):
            self.calls.append(
                RecordedLLMCall(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model_name=response_model.__name__,
                )
            )
            try:
                raw = self._next_payload(system_prompt, user_prompt, response_model)
                if isinstance(raw, response_model):
                    return raw
                if isinstance(raw, BaseModel):
                    return response_model.model_validate(raw.model_dump())
                if isinstance(raw, dict):
                    return response_model.model_validate(raw)
                if isinstance(raw, str):
                    return _validate_structured_payload(raw, response_model)
                raise LLMError(f"Unsupported MockLLM payload type: {type(raw).__name__}")
            except (LLMError, ValidationError, TimeoutError) as exc:
                last_error = exc
                logger.warning(f"MockLLM attempt {attempt}/{attempts} failed: {exc}")

        raise LLMError(f"MockLLM failed after {attempts} attempt(s): {last_error}")


def _extract_fenced_json_objects(user_prompt: str) -> list[dict[str, Any]]:
    """Extract parsed JSON dict objects from fenced ```json blocks in a prompt."""
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
    parsed_list: list[dict[str, Any]] = []
    for block in blocks:
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            parsed_list.append(obj)
    return parsed_list


def _build_demo_understanding_payload(user_prompt: str) -> dict[str, Any]:
    """Derive a realistic DatasetUnderstanding payload from the serialized summary in prompt."""
    fenced = _extract_fenced_json_objects(user_prompt)
    summary_data: dict[str, Any] = fenced[-1] if fenced else {}
    if not summary_data:
        match = re.search(r"\{.*\}", user_prompt, re.DOTALL)
        if match:
            try:
                summary_data = json.loads(match.group(0))
            except json.JSONDecodeError:
                summary_data = {}
    columns: list[dict[str, Any]] = list(summary_data.get("columns", []))

    date_cols = [c["name"] for c in columns if c.get("semantic") == "date"]
    dim_cols = [c["name"] for c in columns if c.get("semantic") == "category"]
    measure_cols = [c["name"] for c in columns if c.get("semantic") == "measure"]

    descriptions = [
        {
            "column_name": c["name"],
            "description": (
                f"{str(c.get('semantic', 'field')).capitalize()} column "
                f"({c.get('dtype', 'unknown')})."
            ),
        }
        for c in columns
        if "name" in c
    ]

    kpis: list[dict[str, Any]] = []
    for col_name in measure_cols[:2]:
        kpis.append(
            {
                "name": f"total_{col_name}",
                "formula": f"Sum of {col_name} across all records",
                "required_columns": [col_name],
                "grain": "overall and by dimension",
                "description": f"Aggregate {col_name} metric.",
                "approved": True,
            }
        )
    if not kpis:
        kpis.append(
            {
                "name": "record_count",
                "formula": "Count of total records",
                "required_columns": [columns[0]["name"]] if columns else [],
                "grain": "overall",
                "description": "Total row count.",
                "approved": True,
            }
        )

    warnings: list[str] = []
    for c in columns:
        if float(c.get("null_pct", 0.0)) > 0:
            warnings.append(f"Column '{c['name']}' contains {c['null_pct']}% null values.")
        if int(c.get("outliers", 0)) > 0:
            warnings.append(f"Column '{c['name']}' has {c['outliers']} IQR outlier candidate(s).")
    if int(summary_data.get("dup_rows", 0)) > 0:
        warnings.append(f"Dataset has {summary_data['dup_rows']} duplicate row(s).")

    return {
        "business_domain": "general_analytics",
        "business_summary": (
            "Offline demo interpretation generated from deterministic dataset profile."
        ),
        "column_descriptions": descriptions,
        "suggested_kpis": kpis,
        "recommended_dimensions": dim_cols[:5],
        "recommended_date_column": date_cols[0] if date_cols else None,
        "data_quality_warnings": warnings,
        "clarifying_questions": (
            [] if date_cols else ["Which column should be used as the primary time axis?"]
        ),
    }


def _build_demo_transform_plan_payload(user_prompt: str) -> dict[str, Any]:
    """Build a deterministic demo TransformPlan from the summary JSON in `user_prompt`."""
    fenced = _extract_fenced_json_objects(user_prompt)
    summary_data: dict[str, Any] = next(
        (obj for obj in reversed(fenced) if "columns" in obj),
        {},
    )

    dataset_name = str(summary_data.get("dataset", "dataset"))
    columns = list(summary_data.get("columns", []))
    steps: list[dict[str, Any]] = []

    if int(summary_data.get("dup_rows", 0)) > 0:
        steps.append(
            {
                "step_id": f"step_{len(steps) + 1}",
                "operation": "drop_duplicates",
                "target_columns": [],
                "parameters": {"keep": "first"},
                "rationale": "Remove exact duplicate rows detected during profiling.",
            }
        )

    text_cols = [c["name"] for c in columns if c.get("semantic") in {"category", "text"}]
    if text_cols:
        steps.append(
            {
                "step_id": f"step_{len(steps) + 1}",
                "operation": "trim_text",
                "target_columns": text_cols,
                "parameters": {"case": "none", "collapse_spaces": True},
                "rationale": "Normalize leading/trailing whitespace on text and category fields.",
            }
        )

    date_cols = [c["name"] for c in columns if c.get("semantic") == "date"]
    if date_cols:
        steps.append(
            {
                "step_id": f"step_{len(steps) + 1}",
                "operation": "parse_date",
                "target_columns": date_cols,
                "parameters": {"errors": "coerce"},
                "rationale": "Parse detected date columns to standardized datetime.",
            }
        )

    return {
        "dataset_name": dataset_name,
        "steps": steps,
        "notes": "Offline demo transformation plan generated from profile summary.",
    }


def _build_demo_sql_payload(user_prompt: str) -> dict[str, Any]:
    """Build a valid SELECT query against the first analytics table found in `user_prompt`."""
    schema_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
    tables: dict[str, list[Any]] = {}
    for candidate in reversed(schema_blocks):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed:
            first_val = next(iter(parsed.values()))
            if isinstance(first_val, list):
                tables = parsed
                break

    if not tables:
        return {
            "sql": "SELECT 1 AS ok LIMIT 1",
            "explanation": "Fallback demo query when no table schema was supplied.",
            "source_tables": [],
        }

    table_name = next(iter(tables.keys()))
    raw_cols = tables[table_name]
    col_names = [
        c["name"] if isinstance(c, dict) else (c[0] if isinstance(c, list | tuple) else str(c))
        for c in raw_cols
    ]
    select_list = ", ".join(f'"{c}"' for c in col_names[:5]) if col_names else "*"
    return {
        "sql": f'SELECT {select_list} FROM "{table_name}" LIMIT 100',
        "explanation": f"Offline demo query selecting sample columns from {table_name}.",
        "source_tables": [table_name],
    }


def _build_demo_report_payload(user_prompt: str) -> dict[str, Any]:
    """Build a valid offline demo ReportSpec payload from query metadata in `user_prompt`."""
    json_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
    metadata_map: dict[str, dict[str, Any]] = {}
    for block in reversed(json_blocks):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed:
            first_val = next(iter(parsed.values()))
            if isinstance(first_val, dict) and "columns" in first_val:
                metadata_map = parsed
                break

    if not metadata_map:
        return {
            "report_id": "rep_demo",
            "title": "Demo Analytics Report",
            "dataset_name": "dataset",
            "visuals": [],
            "pages": [],
            "filters": [],
        }

    qid = next(iter(metadata_map.keys()))
    meta = metadata_map[qid]
    cols: list[str] = list(meta.get("columns", []))
    dtypes: dict[str, str] = dict(meta.get("dtypes", {}))
    cards: dict[str, int] = dict(meta.get("cardinality", {}))

    num_cols = [
        c
        for c in cols
        if any(t in dtypes.get(c, "").lower() for t in ("int", "float", "double", "decimal"))
        and "bool" not in dtypes.get(c, "").lower()
    ]
    date_cols = [
        c
        for c in cols
        if any(t in dtypes.get(c, "").lower() for t in ("datetime", "date", "timestamp"))
        or ("date" in c.lower() or "month" in c.lower())
    ]
    cat_cols = [
        c for c in cols if c not in num_cols and c not in date_cols and cards.get(c, 0) <= 20
    ]

    visuals: list[dict[str, Any]] = []
    if num_cols:
        visuals.append(
            {
                "visual_id": "kpi_1",
                "title": f"Total {num_cols[0].replace('_', ' ').title()}",
                "chart_type": "card",
                "query_id": qid,
                "y_columns": [num_cols[0]],
                "aggregation": "sum",
                "size": "sm",
                "layout_width": "third",
            }
        )
    if date_cols and num_cols:
        visuals.append(
            {
                "visual_id": "trend_1",
                "title": f"{num_cols[0].replace('_', ' ').title()} Over Time",
                "chart_type": "line",
                "query_id": qid,
                "x_column": date_cols[0],
                "y_columns": [num_cols[0]],
                "aggregation": "sum",
                "sort": "asc",
                "size": "full",
                "layout_width": "full",
            }
        )
    if cat_cols and num_cols:
        visuals.append(
            {
                "visual_id": "bar_1",
                "title": f"{num_cols[0].replace('_', ' ').title()} by {cat_cols[0].title()}",
                "chart_type": "bar",
                "query_id": qid,
                "x_column": cat_cols[0],
                "y_columns": [num_cols[0]],
                "aggregation": "sum",
                "sort": "desc",
                "top_n": 10,
                "size": "md",
                "layout_width": "half",
                "interactions": {"cross_filter": True, "drill_path": []},
            }
        )
    visuals.append(
        {
            "visual_id": "table_1",
            "title": "Detail Table",
            "chart_type": "table",
            "query_id": qid,
            "y_columns": cols[:8],
            "top_n": 50,
            "size": "full",
            "layout_width": "full",
        }
    )

    global_filters = [{"column": c, "filter_type": "date_range"} for c in date_cols[:1]] + [
        {"column": c, "filter_type": "multiselect"} for c in cat_cols[:2]
    ]

    return {
        "report_id": "dash_demo",
        "title": "Analytics Overview Dashboard",
        "dataset_name": qid,
        "theme_id": "clean_light",
        "template_id": "executive_overview",
        "pages": [
            {
                "page_id": "overview",
                "title": "Overview",
                "visual_ids": [v["visual_id"] for v in visuals],
            }
        ],
        "visuals": visuals,
        "global_filters": global_filters,
    }


def create_llm_client(
    settings: Settings | None = None,
    *,
    offline_demo: bool = False,
) -> LLMClient:
    """Instantiate either `MockLLM` (offline demo) or `ProviderLLMClient` from settings."""
    cfg = settings or get_settings()
    if offline_demo or cfg.llm_provider.lower() == "mock":
        logger.info("Using MockLLM client (offline demo mode)")
        return MockLLM(max_retries=cfg.llm_max_retries)

    return ProviderLLMClient(
        provider=cfg.llm_provider,
        model=cfg.llm_model,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )
