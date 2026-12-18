"""Tests for the provider-agnostic LLM wrapper and MockLLM."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from datavora.config.settings import Settings
from datavora.llm import LLMError, MockLLM, ProviderLLMClient, create_llm_client


class _SamplePlan(BaseModel):
    topic: str
    score: int


def test_provider_client_retries_on_invalid_json_then_succeeds() -> None:
    """ProviderLLMClient retries when JSON validation fails and succeeds on a valid attempt."""
    responses = [
        json.dumps({"choices": [{"message": {"content": "not valid json"}}]}),
        json.dumps({"choices": [{"message": {"content": '{"topic": "sales", "score": 9}'}}]}),
    ]
    recorded_timeouts: list[int] = []

    def fake_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> str:
        recorded_timeouts.append(timeout)
        assert url.endswith("/chat/completions")
        assert headers["Authorization"] == "Bearer test-key"
        assert body["response_format"] == {"type": "json_object"}
        return responses.pop(0)

    client = ProviderLLMClient(
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        timeout_seconds=12,
        max_retries=2,
        retry_backoff_seconds=0.0,
        transport=fake_transport,
    )

    result = client.generate_structured("sys", "user", _SamplePlan)
    assert result == _SamplePlan(topic="sales", score=9)
    assert recorded_timeouts == [12, 12]


def test_provider_client_raises_after_timeout_retries_exhausted() -> None:
    """ProviderLLMClient raises LLMError once retry budget is exhausted on timeouts."""

    def timeout_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> str:
        raise TimeoutError("timed out")

    client = ProviderLLMClient(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="test-key",
        timeout_seconds=5,
        max_retries=1,
        retry_backoff_seconds=0.0,
        transport=timeout_transport,
    )

    with pytest.raises(LLMError, match="failed after 2 attempt"):
        client.generate_structured("sys", "user", _SamplePlan)


def test_provider_client_parses_gemini_envelope_and_requires_api_key() -> None:
    """Gemini envelope parsing works and missing API keys raise LLMError."""

    def gemini_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> str:
        assert "generateContent" in url
        assert headers["x-goog-api-key"] == "gem-key"
        return json.dumps(
            {
                "candidates": [
                    {"content": {"parts": [{"text": '```json\n{"topic":"rev","score":5}\n```'}]}}
                ]
            }
        )

    client = ProviderLLMClient(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="gem-key",
        transport=gemini_transport,
    )
    assert client.generate_structured("sys", "user", _SamplePlan) == _SamplePlan(
        topic="rev", score=5
    )

    no_key_client = ProviderLLMClient(provider="openai", model="gpt-4o-mini", api_key=None)
    with pytest.raises(LLMError, match="Missing API key"):
        no_key_client.generate_structured("sys", "user", _SamplePlan)


def test_mock_llm_retries_and_factory_offline_mode() -> None:
    """MockLLM retries invalid payloads and factory returns MockLLM in offline mode."""
    mock = MockLLM(responses=["{bad json", '{"topic": "demo", "score": 10}'], max_retries=1)
    result = mock.generate_structured("sys", "usr", _SamplePlan)
    assert result == _SamplePlan(topic="demo", score=10)
    assert len(mock.calls) == 2

    offline_client = create_llm_client(Settings(llm_provider="openai"), offline_demo=True)
    assert isinstance(offline_client, MockLLM)
