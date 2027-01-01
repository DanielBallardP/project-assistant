import asyncio
from collections.abc import AsyncIterator, Iterator

import pytest

from project_assistant.config import get_settings
from project_assistant.llm import ChatMessage, StreamDelta
from project_assistant.rate_limit import _cached_rate_limiter


@pytest.fixture(autouse=True)
def _default_demo_auth_for_tests(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep offline tests deterministic regardless of local .env or shell env vars."""
    for var in (
        "PA_LLM_PROVIDER",
        "PA_LLM_API_KEY",
        "PA_EMBEDDING_BASE_URL",
        "PA_EMBEDDING_API_KEY",
        "PA_ENTRA_TENANT_ID",
        "PA_ENTRA_CLIENT_ID",
        "PA_ENTRA_AUDIENCE",
        "PA_ENTRA_API_SCOPE",
        "PA_ENTRA_ISSUER",
        "PA_ENTRA_JWKS_URI",
        "PA_ENTRA_DEV_TOKEN_URL",
        "PA_ENABLE_MOCK_OIDC",
        "PA_RATE_LIMIT_PER_MINUTE",
        "PA_ENABLE_RAW_CHAT",
        "PA_AUDIT_LOG_PATH",
        "PA_REFERENCE_DATE",
        "PA_DOMAIN_CONTEXT_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PA_AUTH_MODE", "demo")
    get_settings.cache_clear()
    _cached_rate_limiter.cache_clear()
    yield
    get_settings.cache_clear()
    _cached_rate_limiter.cache_clear()


class FakeLLM:
    def __init__(self, answer: str = "Dies ist eine simulierte Antwort.") -> None:
        self.answer = answer
        self.received: list[ChatMessage] = []

    async def chat(self, messages: list[ChatMessage]) -> str:
        self.received = messages
        return self.answer

    async def chat_stream(
        self, messages: list[ChatMessage]
    ) -> AsyncIterator[StreamDelta]:
        self.received = messages
        for word in self.answer.split():
            yield StreamDelta(event="message", text=word)
            await asyncio.sleep(0)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(answer="  Dies ist eine simulierte Antwort.  \n")
