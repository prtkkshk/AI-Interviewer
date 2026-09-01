from __future__ import annotations

import httpx
import pytest
from pydantic import BaseModel

from app.ai.ollama import OllamaProvider
from app.ai.provider import Message
from app.errors import LLMUnavailable, SchemaRepairFailed


class Verdict(BaseModel):
    answer_quality: str
    addressed_the_challenge: bool


def _provider_with(handler) -> OllamaProvider:
    provider = OllamaProvider(base_url="http://ollama.test", model="mock-model")
    transport = httpx.MockTransport(handler)

    original = httpx.AsyncClient.__init__

    def patched(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["transport"] = transport
        original(self, *args, **kwargs)

    provider._patched = patched  # type: ignore[attr-defined]
    return provider


@pytest.fixture
def patch_client(monkeypatch):
    def _apply(handler):
        transport = httpx.MockTransport(handler)
        original = httpx.AsyncClient.__init__

        def patched(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs.setdefault("transport", transport)
            original(self, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", patched)

    return _apply


def _reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": 10,
            "eval_count": 5,
        },
    )


async def test_plain_chat_returns_text(patch_client):
    patch_client(lambda _request: _reply("What metric would show that?"))
    provider = OllamaProvider(base_url="http://ollama.test", model="m")
    response = await provider.chat([Message("user", "hi")], temperature=0.7)
    assert response.text == "What metric would show that?"
    assert response.repaired is False


async def test_invalid_json_is_repaired_once(patch_client):
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return _reply("Sure! Here you go: {oops")
        return _reply('{"answer_quality": "weak", "addressed_the_challenge": false}')

    patch_client(handler)
    provider = OllamaProvider(base_url="http://ollama.test", model="m")
    response = await provider.chat(
        [Message("user", "classify")], temperature=0.0, json_schema=Verdict
    )
    assert calls["n"] == 2
    assert response.repaired is True
    assert Verdict.model_validate_json(response.text).answer_quality == "weak"


async def test_second_invalid_json_fails_loudly(patch_client):
    patch_client(lambda _request: _reply("still not json"))
    provider = OllamaProvider(base_url="http://ollama.test", model="m")
    with pytest.raises(SchemaRepairFailed):
        await provider.chat([Message("user", "x")], temperature=0.0, json_schema=Verdict)


async def test_unreachable_ollama_raises_llm_unavailable(patch_client):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    patch_client(handler)
    provider = OllamaProvider(base_url="http://ollama.test", model="m")
    with pytest.raises(LLMUnavailable) as exc:
        await provider.chat([Message("user", "x")], temperature=0.0)
    assert "Is the service running" in str(exc.value)


async def test_missing_model_gives_an_actionable_message(patch_client):
    patch_client(lambda _request: httpx.Response(404, json={"error": "model not found"}))
    provider = OllamaProvider(base_url="http://ollama.test", model="qwen2.5:3b-instruct-q4_K_M")
    with pytest.raises(LLMUnavailable) as exc:
        await provider.chat([Message("user", "x")], temperature=0.0)
    assert "ollama pull qwen2.5:3b-instruct-q4_K_M" in str(exc.value)


async def test_health_reports_missing_model(patch_client):
    patch_client(lambda _request: httpx.Response(200, json={"models": [{"name": "llama3:8b"}]}))
    provider = OllamaProvider(base_url="http://ollama.test", model="qwen2.5:3b-instruct-q4_K_M")
    status = await provider.health()
    assert status["ok"] is False
    assert status["reachable"] is True
    assert "ollama pull" in status["hint"]


async def test_timeout_raises_llm_unavailable(patch_client):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    patch_client(handler)
    provider = OllamaProvider(base_url="http://ollama.test", model="m")
    with pytest.raises(LLMUnavailable) as exc:
        await provider.chat([Message("user", "x")], temperature=0.0, timeout_s=1.0)
    assert "timed out" in str(exc.value).lower()
