"""Provider-agnostic LLM wrapper enforcing Pydantic structured outputs."""

from __future__ import annotations

import difflib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from drishtiiq.logging_setup import get_logger
from drishtiiq.settings import Settings, get_settings

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns invalid structured output."""


class LLMClient(Protocol):
    """Protocol implemented by all DrishtiIQ LLM clients."""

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
            from drishtiiq.ai.copilot_planner import parse_copilot_command_offline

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
    id_cols = [c["name"] for c in columns if c.get("semantic") == "id"]
    raw_measures = [c["name"] for c in columns if c.get("semantic") == "measure"]
    measure_cols = [
        c
        for c in raw_measures
        if c.lower() not in {"id", "idx", "index", "column_0", "rowid", "row_id"}
        and not c.lower().endswith("_id")
        and not c.lower().startswith("unnamed")
    ] or raw_measures

    descriptions = []
    for c in columns:
        if "name" not in c:
            continue
        cname = str(c["name"])
        if cname.lower() == "column_0" or cname.lower().startswith("unnamed"):
            desc = f"Auto-generated row index column ({c.get('dtype', 'int64')})."
        else:
            desc = (
                f"{str(c.get('semantic', 'field')).capitalize()} column "
                f"({c.get('dtype', 'unknown')})."
            )
        descriptions.append({"column_name": cname, "description": desc})

    avg_tokens = ("price", "mrp", "rate", "rating", "score", "discount", "pct", "salary", "age")
    kpis: list[dict[str, Any]] = []
    for col_name in measure_cols[:3]:
        clean = col_name.replace("_", " ").title()
        is_avg = any(tok in col_name.lower() for tok in avg_tokens)
        kpis.append(
            {
                "name": f"Average {clean}" if is_avg else f"Total {clean}",
                "formula": (
                    f"Average of {col_name} across records"
                    if is_avg
                    else f"Sum of {col_name} across all records"
                ),
                "required_columns": [col_name],
                "grain": "overall and by dimension",
                "description": f"{'Mean' if is_avg else 'Cumulative'} {clean} performance metric.",
                "approved": True,
            }
        )
    if not kpis and id_cols:
        id_name = id_cols[0]
        clean_id = id_name.replace("_", " ").title()
        kpis.append(
            {
                "name": f"Unique {clean_id} Count",
                "formula": f"Count distinct {id_name}",
                "required_columns": [id_name],
                "grain": "overall",
                "description": f"Total unique {clean_id} records.",
                "approved": True,
            }
        )
    if not kpis:
        kpis.append(
            {
                "name": "Total Records",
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


_DEMO_SQL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "all",
        "an",
        "and",
        "are",
        "as",
        "at",
        "average",
        "avg",
        "ascending",
        "best",
        "between",
        "bottom",
        "by",
        "column",
        "columns",
        "compare",
        "count",
        "data",
        "dataset",
        "day",
        "days",
        "descending",
        "describe",
        "distinct",
        "each",
        "entries",
        "equals",
        "every",
        "field",
        "fields",
        "filter",
        "find",
        "first",
        "for",
        "from",
        "give",
        "group",
        "grouped",
        "growth",
        "hai",
        "have",
        "highest",
        "how",
        "in",
        "is",
        "ka",
        "kam",
        "ke",
        "ki",
        "kitna",
        "kitne",
        "largest",
        "last",
        "least",
        "limit",
        "list",
        "lowest",
        "many",
        "max",
        "maximum",
        "mean",
        "me",
        "metrics",
        "min",
        "minimum",
        "missing",
        "month",
        "monthly",
        "most",
        "name",
        "names",
        "null",
        "nulls",
        "number",
        "numbers",
        "of",
        "on",
        "only",
        "or",
        "orders",
        "overall",
        "overview",
        "per",
        "preview",
        "quarter",
        "quarterly",
        "records",
        "report",
        "row",
        "rows",
        "sabse",
        "sample",
        "show",
        "size",
        "smallest",
        "stats",
        "statistics",
        "sum",
        "summarize",
        "summary",
        "table",
        "tell",
        "the",
        "this",
        "time",
        "top",
        "total",
        "trend",
        "trends",
        "unique",
        "value",
        "values",
        "week",
        "weekly",
        "what",
        "where",
        "which",
        "wise",
        "with",
        "worst",
        "year",
        "yearly",
        "zyada",
    }
)


def _extract_sql_prompt_parts(
    user_prompt: str,
) -> tuple[str, list[dict[str, Any]], dict[str, list[dict[str, str]]]]:
    """Extract user question, approved KPIs, and analytics schema from `sql_user.md` prompt."""
    q_match = re.search(
        r"##\s*User Question\s*\n(.*?)(?:\n##\s*|\Z)", user_prompt, re.DOTALL | re.IGNORECASE
    )
    question = q_match.group(1).strip() if q_match else user_prompt.strip()

    kpis: list[dict[str, Any]] = []
    tables: dict[str, list[dict[str, str]]] = {}
    for block in re.findall(r"```json\s*(.*?)\s*```", user_prompt, re.DOTALL):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            kpis = [k for k in parsed if isinstance(k, dict)]
        elif isinstance(parsed, dict) and parsed:
            first_val = next(iter(parsed.values()))
            if isinstance(first_val, list):
                tables = {
                    str(tbl): [
                        c if isinstance(c, dict) else {"name": str(c), "type": "VARCHAR"}
                        for c in cols
                    ]
                    for tbl, cols in parsed.items()
                }
    return question, kpis, tables


def _classify_schema_columns(
    cols: Sequence[dict[str, str]],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Partition schema columns into `(all_cols, num_cols, date_cols, cat_cols)`."""
    all_cols = [c["name"] for c in cols if c.get("name")]
    num_cols: list[str] = []
    date_cols: list[str] = []
    cat_cols: list[str] = []

    for col in cols:
        name = col.get("name", "")
        dtype = str(col.get("type", "")).upper()
        lower = name.lower()
        if any(t in dtype for t in ("DATE", "TIMESTAMP", "TIME")) or any(
            kw in lower for kw in ("date", "month", "year", "timestamp", "created_at")
        ):
            date_cols.append(name)
        elif (
            any(
                t in dtype
                for t in (
                    "INT",
                    "DOUBLE",
                    "FLOAT",
                    "DECIMAL",
                    "REAL",
                    "NUMERIC",
                    "BIGINT",
                    "HUGEINT",
                )
            )
            and "BOOL" not in dtype
        ):
            num_cols.append(name)
        else:
            cat_cols.append(name)

    # Prefer business measure columns ahead of numeric ID / auto-generated index columns.
    index_like = {"id", "idx", "index", "rowid", "row_id", "s_no", "sr_no", "sl_no", "column_0"}
    non_id_nums = [
        c
        for c in num_cols
        if not c.lower().endswith("_id")
        and c.lower() not in index_like
        and not c.lower().startswith("unnamed")
    ]
    id_nums = [c for c in num_cols if c not in non_id_nums]
    return all_cols, [*non_id_nums, *id_nums], date_cols, cat_cols


def _match_columns_in_question(
    question: str,
    all_cols: Sequence[str],
    kpis: Sequence[dict[str, Any]],
) -> tuple[list[str], str | None]:
    """Identify columns referenced in `question` and optional KPI aggregation hint."""
    q_lower = question.lower()
    # Strip metadata phrasing ("columns name") so a column literally named `Name` isn't matched.
    q_clean = re.sub(r"\bcolumns?\s+names?\b", "columns", q_lower)
    q_norm = re.sub(r"[_\s]+", " ", q_clean)
    matched: list[str] = []

    # Longer column names checked first so `order_date` precedes `date`.
    for col in sorted(all_cols, key=len, reverse=True):
        c_lower = col.lower()
        c_norm = re.sub(r"[_\s]+", " ", c_lower)
        if re.search(rf"\b{re.escape(c_lower)}\b", q_clean) or re.search(
            rf"\b{re.escape(c_norm)}\b", q_norm
        ):
            matched.append(col)

    kpi_agg: str | None = None
    for kpi in kpis:
        k_name = str(kpi.get("name", "")).lower().strip()
        if k_name and (k_name in q_lower or k_name.replace("_", " ") in q_norm):
            for req in kpi.get("required_columns", []):
                if req in all_cols and req not in matched:
                    matched.append(req)
            formula = str(kpi.get("formula", "")).lower()
            if any(w in formula for w in ("avg", "average", "mean")):
                kpi_agg = "AVG"
            elif "distinct" in formula or "unique" in formula:
                kpi_agg = "COUNT_DISTINCT"
            elif "count" in formula:
                kpi_agg = "COUNT"
            elif "sum" in formula:
                kpi_agg = "SUM"

    if not matched:
        tokens = [t for t in re.findall(r"[a-zA-Z0-9_]+", q_lower) if t not in _DEMO_SQL_STOPWORDS]
        norm_map = {re.sub(r"[_\s]+", " ", c.lower()): c for c in all_cols}
        for tok in tokens:
            hits = difflib.get_close_matches(tok, list(norm_map.keys()), n=1, cutoff=0.82)
            if hits and norm_map[hits[0]] not in matched:
                matched.append(norm_map[hits[0]])

    return matched, kpi_agg


def _extract_where_clauses(
    question: str,
    all_cols: Sequence[str],
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
    matched_cols: Sequence[str],
) -> list[str]:
    """Extract safe allowlisted SQL `WHERE` conditions from numeric/categorical cues."""
    clauses: list[str] = []
    q_lower = question.lower()
    target_num = next((c for c in matched_cols if c in num_cols), num_cols[0] if num_cols else None)

    if target_num:
        between_m = re.search(r"\bbetween\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)\b", q_lower)
        if between_m:
            lo, hi = between_m.group(1), between_m.group(2)
            clauses.append(f'"{target_num}" BETWEEN {lo} AND {hi}')
        else:
            cmp_patterns = [
                (r"(?:>=|at least)\s*(-?\d+(?:\.\d+)?)", ">="),
                (r"(?:<=|at most)\s*(-?\d+(?:\.\d+)?)", "<="),
                (r"(?:>|above|greater than|more than|over|zyada)\s*(-?\d+(?:\.\d+)?)", ">"),
                (r"(?:<|below|less than|under|fewer than|kam)\s*(-?\d+(?:\.\d+)?)", "<"),
            ]
            for pattern, op in cmp_patterns:
                m = re.search(pattern, q_lower)
                if m:
                    clauses.append(f'"{target_num}" {op} {m.group(1)}')
                    break

    col_lookup = {c.lower(): c for c in all_cols}
    used_vals: set[str] = set()

    # 1. Explicit `<col> = <val>` or `<col> is <val>`
    for m in re.finditer(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|equals|is)\s*['\"]?([a-zA-Z0-9 _-]+?)['\"]?"
        r"(?=\s+(?:and|or|by|order|limit|$)|[,.;]|$)",
        question,
        re.IGNORECASE,
    ):
        raw_col, raw_val = m.group(1).lower(), m.group(2).strip()
        if raw_col in col_lookup and raw_val and raw_val.lower() not in _DEMO_SQL_STOPWORDS:
            col_actual = col_lookup[raw_col]
            esc = raw_val.lower().replace("'", "''")
            clauses.append(f"LOWER(CAST(\"{col_actual}\" AS VARCHAR)) LIKE '%{esc}%'")
            used_vals.add(raw_val.lower())

    # 2. Quoted strings like 'North' or "Direct"
    for m in re.finditer(r"['\"]([^'\"]{2,40})['\"]", question):
        raw_val = m.group(1).strip()
        if raw_val.lower() in used_vals or not cat_cols:
            continue
        esc = raw_val.lower().replace("'", "''")
        or_parts = [f"LOWER(CAST(\"{c}\" AS VARCHAR)) LIKE '%{esc}%'" for c in cat_cols[:6]]
        clauses.append("(" + " OR ".join(or_parts) + ")")
        used_vals.add(raw_val.lower())

    # 3. `in/for/only/from/with <Value>` or `<cat_col> <Value>` (case-insensitive)
    text_clause_added = bool(used_vals)
    if not text_clause_added and cat_cols:
        for cat_c in matched_cols:
            if cat_c not in cat_cols:
                continue
            m = re.search(
                rf"\b{re.escape(cat_c.lower())}\s+([a-zA-Z0-9_-]{{2,30}})\b",
                q_lower,
            )
            if m:
                tok = m.group(1).strip()
                if tok not in _DEMO_SQL_STOPWORDS and tok not in col_lookup and not tok.isdigit():
                    esc = tok.replace("'", "''")
                    clauses.append(f"LOWER(CAST(\"{cat_c}\" AS VARCHAR)) LIKE '%{esc}%'")
                    used_vals.add(tok)
                    text_clause_added = True
                    break

    if not text_clause_added and cat_cols:
        for m in re.finditer(
            r"\b(?:in|for|only|from|with)\s+([a-zA-Z][a-zA-Z0-9_-]{1,30})\b",
            question,
            re.IGNORECASE,
        ):
            tok = m.group(1).strip()
            low = tok.lower()
            if low in _DEMO_SQL_STOPWORDS or low in col_lookup or low in used_vals:
                continue
            esc = low.replace("'", "''")
            target_cats = [c for c in matched_cols if c in cat_cols] or cat_cols[:6]
            or_parts = [f"LOWER(CAST(\"{c}\" AS VARCHAR)) LIKE '%{esc}%'" for c in target_cats]
            clauses.append("(" + " OR ".join(or_parts) + ")")
            break

    return clauses


def _build_demo_sql_payload(user_prompt: str) -> dict[str, Any]:
    """Build schema-aware DuckDB SQL answering natural-language dataset questions."""
    question, kpis, tables = _extract_sql_prompt_parts(user_prompt)

    if not tables:
        return {
            "sql": "SELECT 1 AS ok LIMIT 1",
            "explanation": "Fallback demo query when no table schema was supplied.",
            "source_tables": [],
        }

    table_name = next(iter(tables.keys()))
    all_cols, num_cols, date_cols, cat_cols = _classify_schema_columns(tables[table_name])
    if not all_cols:
        return {
            "sql": f'SELECT * FROM "{table_name}" LIMIT 100',
            "explanation": f"Fallback selection on '{table_name}'.",
            "source_tables": [table_name],
        }

    q_lower = question.lower()
    matched_cols, kpi_agg = _match_columns_in_question(question, all_cols, kpis)
    where_clauses = _extract_where_clauses(question, all_cols, num_cols, cat_cols, matched_cols)
    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    matched_nums = [c for c in matched_cols if c in num_cols]
    matched_cats = [c for c in matched_cols if c in cat_cols]
    matched_dates = [c for c in matched_cols if c in date_cols]

    primary_num = matched_nums[0] if matched_nums else (num_cols[0] if num_cols else None)
    primary_cat = matched_cats[0] if matched_cats else (cat_cols[0] if cat_cols else None)
    primary_date = matched_dates[0] if matched_dates else (date_cols[0] if date_cols else None)

    limit_m = re.search(r"\b(?:top|bottom|first|last|limit)\s+(\d{1,3})\b", q_lower)
    req_limit = min(int(limit_m.group(1)), 100) if limit_m else None

    # 1. Explicit sample/preview request
    if any(
        kw in q_lower for kw in ("sample", "preview", "first rows", "starting rows", "show all")
    ):
        lim = req_limit or 25
        cols_sql = ", ".join(f'"{c}"' for c in all_cols[:8])
        return {
            "sql": f'SELECT {cols_sql} FROM "{table_name}"{where_sql} LIMIT {lim}',
            "explanation": f"Sample preview ({lim} rows) from {table_name}.",
            "source_tables": [table_name],
        }

    # 2. Missing / null / data quality count
    if any(kw in q_lower for kw in ("missing", "null", "nulls", "blank", "empty")):
        null_exprs = [
            f'SUM(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}_nulls"' for c in all_cols[:8]
        ]
        return {
            "sql": (
                f"SELECT COUNT(*) AS total_rows, {', '.join(null_exprs)} "
                f'FROM "{table_name}"{where_sql}'
            ),
            "explanation": f"Null/missing value counts across columns in {table_name}.",
            "source_tables": [table_name],
        }

    # 3. Summary / overview / statistics
    if any(
        kw in q_lower
        for kw in (
            "summarize",
            "summary",
            "overview",
            "describe",
            "statistics",
            "stats",
            "about this",
        )
    ):
        metric_parts = ["COUNT(*) AS total_rows"]
        for nc in num_cols[:3]:
            metric_parts.extend(
                [
                    f'ROUND(SUM("{nc}"), 2) AS "{nc}_sum"',
                    f'ROUND(AVG("{nc}"), 2) AS "{nc}_avg"',
                    f'MIN("{nc}") AS "{nc}_min"',
                    f'MAX("{nc}") AS "{nc}_max"',
                ]
            )
        if primary_date:
            metric_parts.extend(
                [
                    f'MIN("{primary_date}") AS earliest_date',
                    f'MAX("{primary_date}") AS latest_date',
                ]
            )
        return {
            "sql": f'SELECT {", ".join(metric_parts)} FROM "{table_name}"{where_sql}',
            "explanation": f"Dataset statistical summary for {table_name}.",
            "source_tables": [table_name],
        }

    # 4. Unique / distinct count or list
    if any(
        kw in q_lower for kw in ("unique", "distinct", "list all", "all categories", "kaun kaun")
    ):
        target_col = (
            primary_cat or matched_cols[0] if (primary_cat or matched_cols) else all_cols[0]
        )
        if any(kw in q_lower for kw in ("how many", "count", "number of", "kitne")):
            return {
                "sql": (
                    f'SELECT COUNT(DISTINCT "{target_col}") AS "unique_{target_col}_count" '
                    f'FROM "{table_name}"{where_sql}'
                ),
                "explanation": f"Count of distinct '{target_col}' values in {table_name}.",
                "source_tables": [table_name],
            }
        return {
            "sql": (
                f'SELECT "{target_col}", COUNT(*) AS row_count '
                f'FROM "{table_name}"{where_sql} '
                f'GROUP BY "{target_col}" ORDER BY row_count DESC LIMIT {req_limit or 50}'
            ),
            "explanation": f"Distinct values and counts for '{target_col}' in {table_name}.",
            "source_tables": [table_name],
        }

    # 5. Row count queries ("how many rows/orders/records...")
    has_row_count_cue = bool(
        re.search(
            r"\b(how many|count of|number of|total rows|row count|total records|kitne)\b", q_lower
        )
    )
    wants_group = bool(re.search(r"\b(by|per|each|wise|across|group)\b", q_lower) or matched_cats)
    if has_row_count_cue and not matched_nums:
        if wants_group and primary_cat:
            return {
                "sql": (
                    f'SELECT "{primary_cat}", COUNT(*) AS row_count '
                    f'FROM "{table_name}"{where_sql} '
                    f'GROUP BY "{primary_cat}" ORDER BY row_count DESC LIMIT {req_limit or 50}'
                ),
                "explanation": f"Row counts grouped by '{primary_cat}' in {table_name}.",
                "source_tables": [table_name],
            }
        return {
            "sql": f'SELECT COUNT(*) AS row_count FROM "{table_name}"{where_sql}',
            "explanation": f"Total matching row count in {table_name}.",
            "source_tables": [table_name],
        }

    # Determine aggregation keyword
    if any(kw in q_lower for kw in ("average", "avg", "mean", "ausat")):
        agg_fn = "AVG"
    elif any(
        kw in q_lower
        for kw in (
            "minimum",
            "min ",
            " min",
            "lowest",
            "cheapest",
            "smallest",
            "sabse kam",
            "sabse sasta",
        )
    ):
        agg_fn = "MIN"
    elif any(
        kw in q_lower
        for kw in (
            "maximum",
            "max ",
            " max",
            "highest",
            "largest",
            "expensive",
            "sabse zyada",
            "sabse mehenga",
        )
    ):
        agg_fn = "MAX"
    elif kpi_agg == "AVG":
        agg_fn = "AVG"
    elif kpi_agg == "COUNT":
        agg_fn = "COUNT"
    elif kpi_agg == "COUNT_DISTINCT":
        agg_fn = "COUNT_DISTINCT"
    else:
        agg_fn = "SUM"

    # 6. Time trend queries
    grain_map = [
        ("day", ("daily", "by day", "per day", "day wise")),
        ("week", ("weekly", "by week", "per week", "week wise")),
        ("quarter", ("quarterly", "by quarter", "per quarter", "quarter wise")),
        ("year", ("yearly", "annual", "by year", "per year", "year wise")),
        (
            "month",
            ("monthly", "by month", "per month", "month wise", "trend", "over time", "growth"),
        ),
    ]
    detected_grain: str | None = None
    for grain_name, keywords in grain_map:
        if any(kw in q_lower for kw in keywords):
            detected_grain = grain_name
            break

    if detected_grain and primary_date and primary_num:
        agg_expr = (
            f'COUNT(DISTINCT "{primary_num}")'
            if agg_fn == "COUNT_DISTINCT"
            else f'ROUND({agg_fn}("{primary_num}"), 2)'
        )
        group_parts = [
            f"DATE_TRUNC('{detected_grain}', CAST(\"{primary_date}\" AS TIMESTAMP)) AS period"
        ]
        group_by_cols = ["period"]
        if matched_cats:
            group_parts.append(f'"{matched_cats[0]}"')
            group_by_cols.append(f'"{matched_cats[0]}"')
        return {
            "sql": (
                f"SELECT {', '.join(group_parts)}, {agg_expr} AS metric_value, "
                f'COUNT(*) AS row_count FROM "{table_name}"{where_sql} '
                f"GROUP BY {', '.join(group_by_cols)} ORDER BY period ASC LIMIT 100"
            ),
            "explanation": (
                f"{detected_grain.title()} trend of {agg_fn}({primary_num}) from {table_name}."
            ),
            "source_tables": [table_name],
        }

    # 7. Ranked / Top-N / Highest / Lowest
    is_ranked = bool(
        req_limit
        or any(
            kw in q_lower
            for kw in (
                "top ",
                "bottom ",
                "highest",
                "lowest",
                "best",
                "worst",
                "most",
                "least",
                "cheapest",
                "expensive",
                "sabse",
            )
        )
    )
    sort_dir = (
        "ASC"
        if any(
            kw in q_lower
            for kw in (
                "bottom",
                "lowest",
                "min",
                "cheapest",
                "smallest",
                "worst",
                "least",
                "sasta",
                "kam",
            )
        )
        else "DESC"
    )
    if is_ranked and primary_num:
        lim = req_limit or 10
        wants_cat_rank = matched_cats or re.search(
            r"\b(by|per|each|wise|which|category|brand|region|segment)\b", q_lower
        )
        if wants_cat_rank and primary_cat:
            group_agg = (
                "SUM"
                if agg_fn in {"SUM", "MAX", "MIN"}
                and "average" not in q_lower
                and "avg" not in q_lower
                else agg_fn
            )
            if group_agg not in {"SUM", "AVG", "MIN", "MAX", "COUNT"}:
                group_agg = "SUM"
            return {
                "sql": (
                    f'SELECT "{primary_cat}", '
                    f'ROUND({group_agg}("{primary_num}"), 2) AS metric_value, '
                    f'COUNT(*) AS row_count FROM "{table_name}"{where_sql} '
                    f'GROUP BY "{primary_cat}" ORDER BY metric_value {sort_dir} LIMIT {lim}'
                ),
                "explanation": (
                    f"Top {lim} '{primary_cat}' ranked by {group_agg}({primary_num}) ({sort_dir})."
                ),
                "source_tables": [table_name],
            }
        display_cols = list(dict.fromkeys([*matched_cats[:2], *cat_cols[:3], primary_num]))[:5]
        cols_sql = ", ".join(f'"{c}"' for c in display_cols)
        return {
            "sql": (
                f'SELECT {cols_sql} FROM "{table_name}"{where_sql} '
                f'ORDER BY "{primary_num}" {sort_dir} LIMIT {lim}'
            ),
            "explanation": f"Top {lim} records ordered by '{primary_num}' ({sort_dir}).",
            "source_tables": [table_name],
        }

    # 8. Grouped aggregation ("total revenue by region", "average price per brand", etc.)
    if primary_num and (matched_cats or (wants_group and primary_cat)):
        dims = matched_cats[:2] if matched_cats else [primary_cat]
        dims = [d for d in dims if d is not None]
        metrics = matched_nums[:3] if matched_nums else [primary_num]
        dim_sql = ", ".join(f'"{d}"' for d in dims)
        metric_sql = ", ".join(
            f'ROUND({agg_fn}("{m}"), 2) AS "{m}_{agg_fn.lower()}"'
            if agg_fn != "COUNT_DISTINCT"
            else f'COUNT(DISTINCT "{m}") AS "{m}_distinct"'
            for m in metrics
        )
        first_alias = (
            f'"{metrics[0]}_{agg_fn.lower()}"'
            if agg_fn != "COUNT_DISTINCT"
            else f'"{metrics[0]}_distinct"'
        )
        return {
            "sql": (
                f"SELECT {dim_sql}, {metric_sql}, COUNT(*) AS row_count "
                f'FROM "{table_name}"{where_sql} '
                f"GROUP BY {dim_sql} ORDER BY {first_alias} DESC LIMIT {req_limit or 50}"
            ),
            "explanation": f"{agg_fn} of {', '.join(metrics)} grouped by {', '.join(dims)}.",
            "source_tables": [table_name],
        }

    # 9. Scalar metric aggregation ("what is total revenue", "average price", "max units")
    if primary_num and (
        matched_nums
        or where_clauses
        or any(
            kw in q_lower
            for kw in ("total", "sum", "average", "avg", "mean", "min", "max", "overall")
        )
    ):
        metrics = matched_nums[:3] if matched_nums else [primary_num]
        metric_sql = ", ".join(
            f'ROUND({agg_fn}("{m}"), 2) AS "{m}_{agg_fn.lower()}"'
            if agg_fn != "COUNT_DISTINCT"
            else f'COUNT(DISTINCT "{m}") AS "{m}_distinct"'
            for m in metrics
        )
        return {
            "sql": f'SELECT {metric_sql}, COUNT(*) AS matching_rows FROM "{table_name}"{where_sql}',
            "explanation": f"Computed {agg_fn} for {', '.join(metrics)} on {table_name}.",
            "source_tables": [table_name],
        }

    # 10. Sensible analytical default instead of dumping 100 raw rows
    if primary_cat and primary_num:
        return {
            "sql": (
                f'SELECT "{primary_cat}", ROUND(SUM("{primary_num}"), 2) AS total_{primary_num}, '
                f'COUNT(*) AS row_count FROM "{table_name}"{where_sql} '
                f'GROUP BY "{primary_cat}" ORDER BY total_{primary_num} DESC LIMIT 15'
            ),
            "explanation": f"Breakdown of {primary_num} by {primary_cat} in {table_name}.",
            "source_tables": [table_name],
        }
    if primary_cat:
        return {
            "sql": (
                f'SELECT "{primary_cat}", COUNT(*) AS row_count '
                f'FROM "{table_name}"{where_sql} '
                f'GROUP BY "{primary_cat}" ORDER BY row_count DESC LIMIT 15'
            ),
            "explanation": f"Category distribution for '{primary_cat}' in {table_name}.",
            "source_tables": [table_name],
        }

    select_list = ", ".join(f'"{c}"' for c in all_cols[:6])
    return {
        "sql": f'SELECT {select_list} FROM "{table_name}"{where_sql} LIMIT 20',
        "explanation": f"Summary sample from {table_name}.",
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

    raw_num_cols = [
        c
        for c in cols
        if any(t in dtypes.get(c, "").lower() for t in ("int", "float", "double", "decimal"))
        and "bool" not in dtypes.get(c, "").lower()
    ]
    num_cols = [
        c
        for c in raw_num_cols
        if c.lower() not in {"id", "idx", "index", "column_0", "rowid", "row_id"}
        and not c.lower().endswith("_id")
        and not c.lower().startswith("unnamed")
    ] or raw_num_cols
    date_cols = [
        c
        for c in cols
        if any(t in dtypes.get(c, "").lower() for t in ("datetime", "date", "timestamp"))
        or ("date" in c.lower() or "month" in c.lower())
    ]
    cat_cols = [
        c for c in cols if c not in raw_num_cols and c not in date_cols and cards.get(c, 0) <= 20
    ]

    avg_tokens = ("price", "mrp", "rate", "rating", "score", "discount", "pct", "salary", "age")
    primary_num = num_cols[0] if num_cols else None
    p_agg = (
        "avg" if primary_num and any(tok in primary_num.lower() for tok in avg_tokens) else "sum"
    )
    p_prefix = "Average" if p_agg == "avg" else "Total"

    visuals: list[dict[str, Any]] = []
    if primary_num:
        visuals.append(
            {
                "visual_id": "kpi_1",
                "title": f"{p_prefix} {primary_num.replace('_', ' ').title()}",
                "chart_type": "card",
                "query_id": qid,
                "y_columns": [primary_num],
                "aggregation": p_agg,
                "size": "sm",
                "layout_width": "third",
            }
        )
    if date_cols and primary_num:
        visuals.append(
            {
                "visual_id": "trend_1",
                "title": f"{p_prefix} {primary_num.replace('_', ' ').title()} Over Time",
                "chart_type": "line",
                "query_id": qid,
                "x_column": date_cols[0],
                "y_columns": [primary_num],
                "aggregation": p_agg,
                "sort": "asc",
                "size": "full",
                "layout_width": "full",
            }
        )
    if cat_cols and primary_num:
        visuals.append(
            {
                "visual_id": "bar_1",
                "title": (
                    f"{p_prefix} {primary_num.replace('_', ' ').title()} by "
                    f"{cat_cols[0].replace('_', ' ').title()}"
                ),
                "chart_type": "bar",
                "query_id": qid,
                "x_column": cat_cols[0],
                "y_columns": [primary_num],
                "aggregation": p_agg,
                "sort": "desc",
                "top_n": 10,
                "size": "md",
                "layout_width": "half",
                "interactions": {"cross_filter": True, "drill_path": []},
            }
        )
    summary_cols = [c for c in cols if c.lower() != "column_0"][:8] or cols[:8]
    visuals.append(
        {
            "visual_id": "table_1",
            "title": f"{qid.replace('_', ' ').title()} Summary Snapshot",
            "chart_type": "table",
            "query_id": qid,
            "y_columns": summary_cols,
            "top_n": 25,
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
