import asyncio
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from openai import BadRequestError

from project_assistant import agent, llm
from project_assistant.config import Settings
from project_assistant.llm import (
    ChatMessage,
    OpenAICompatibleClient,
    OpenAICompatibleEmbeddings,
    UsageMeter,
)


class FakeEmbeddingsResource:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        texts = kwargs["input"]
        assert isinstance(texts, list)

        data = [
            SimpleNamespace(index=index, embedding=[float(index + 1)])
            for index in range(len(texts) - 1, -1, -1)
        ]
        return SimpleNamespace(data=data)


class FakeAsyncOpenAI:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddingsResource()


def test_embeddings_batch_and_preserve_input_order() -> None:
    async def run_test() -> None:
        embeddings = OpenAICompatibleEmbeddings(
            base_url="http://test/v1",
            model="test-model",
            batch_size=2,
        )
        embeddings._client = FakeAsyncOpenAI()

        result = await embeddings.embed_documents(["a", "b", "c"])

        assert result == [[1.0], [2.0], [1.0]]
        assert embeddings._client.embeddings.calls == [
            {"model": "test-model", "input": ["a", "b"]},
            {"model": "test-model", "input": ["c"]},
        ]

    asyncio.run(run_test())


def test_embedding_prefixes_are_applied() -> None:
    async def run_test() -> None:
        embeddings = OpenAICompatibleEmbeddings(
            base_url="http://test/v1",
            model="test-model",
            query_prefix="query: ",
            document_prefix="document: ",
            batch_size=2,
        )
        embeddings._client = FakeAsyncOpenAI()

        await embeddings.embed_documents(["one", "two"])
        query = await embeddings.embed_query("question")

        calls = embeddings._client.embeddings.calls
        assert calls[0]["input"] == ["document: one", "document: two"]
        assert calls[1]["input"] == ["query: question"]
        assert query == [1.0]

    asyncio.run(run_test())


def test_empty_document_list_does_not_call_api() -> None:
    async def run_test() -> None:
        embeddings = OpenAICompatibleEmbeddings(
            base_url="http://test/v1",
            model="test-model",
        )
        embeddings._client = FakeAsyncOpenAI()

        assert await embeddings.embed_documents([]) == []
        assert embeddings._client.embeddings.calls == []

    asyncio.run(run_test())


def test_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        OpenAICompatibleEmbeddings(
            base_url="http://test/v1",
            model="test-model",
            batch_size=0,
        )


def test_get_embedding_client_uses_settings_and_returns_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeAsyncOpenAI()
    client_options: dict[str, str] = {}

    def create_fake_client(**kwargs: str) -> FakeAsyncOpenAI:
        client_options.update(kwargs)
        return fake_client

    monkeypatch.setattr(llm, "AsyncOpenAI", create_fake_client)
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            llm_base_url="http://embedding.test/v1",
            embedding_model="configured-model",
            embedding_query_prefix="query: ",
            embedding_document_prefix="document: ",
        ),
    )
    llm.get_embedding_client.cache_clear()

    try:
        embeddings = llm.get_embedding_client()

        async def run_test() -> None:
            documents = await embeddings.embed_documents(["alpha", "beta"])
            query = await embeddings.embed_query("question")

            assert documents == [[1.0], [2.0]]
            assert query == [1.0]

        asyncio.run(run_test())

        assert client_options == {
            "base_url": "http://embedding.test/v1",
            "api_key": "not-needed",
        }
        assert fake_client.embeddings.calls == [
            {
                "model": "configured-model",
                "input": ["document: alpha", "document: beta"],
            },
            {"model": "configured-model", "input": ["query: question"]},
        ]
    finally:
        llm.get_embedding_client.cache_clear()


def test_get_embedding_client_uses_dedicated_embedding_endpoint_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_options: dict[str, str] = {}

    def create_fake_client(**kwargs: str) -> FakeAsyncOpenAI:
        client_options.update(kwargs)
        return FakeAsyncOpenAI()

    monkeypatch.setattr(llm, "AsyncOpenAI", create_fake_client)
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            llm_base_url="http://llm.test/v1",
            llm_api_key="llm-secret",
            embedding_base_url="http://embed.test/v1",
            embedding_api_key="embed-secret",
        ),
    )
    llm.get_embedding_client.cache_clear()
    try:
        llm.get_embedding_client()
        assert client_options == {
            "base_url": "http://embed.test/v1",
            "api_key": "embed-secret",
        }
    finally:
        llm.get_embedding_client.cache_clear()


def test_get_chat_model_is_unified_in_llm_module() -> None:
    assert agent.get_chat_model is llm.get_chat_model


def test_usage_meter_accumulates_tokens_and_latency() -> None:
    now = 10.0
    meter = UsageMeter(clock=lambda: now)

    assert meter.input_tokens is None
    assert meter.output_tokens is None

    meter.record_message_usage(
        AIMessage(
            content="",
            usage_metadata={"input_tokens": 120, "output_tokens": 15, "total_tokens": 135},
        )
    )
    meter.record_message_usage(
        AIMessage(
            content="Fertig.",
            response_metadata={
                "token_usage": {"prompt_tokens": 180, "completion_tokens": 25}
            },
        )
    )
    now = 11.234

    assert meter.input_tokens == 300
    assert meter.output_tokens == 40
    assert meter.latency_s == 1.234


def test_openai_compatible_chat_stream_emits_usage_and_falls_back_on_bad_request() -> (
    None
):
    async def fake_chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hallo"))],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=7),
        )

    calls: list[dict[str, object]] = []

    class FakeCompletions:
        def __init__(self, fail_stream_options: bool = False) -> None:
            self._fail_stream_options = fail_stream_options

        async def create(self, **kwargs: object):
            calls.append(kwargs)
            if self._fail_stream_options and "stream_options" in kwargs:
                request = httpx.Request("POST", "http://llm.test/v1/chat/completions")
                response = httpx.Response(400, request=request)
                raise BadRequestError(
                    "stream_options unsupported", response=response, body=None
                )
            return fake_chunks()

    async def run_test() -> None:
        client = OpenAICompatibleClient(base_url="http://llm.test/v1", model="m")
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        deltas = [
            d
            async for d in client.chat_stream([ChatMessage(role="user", content="Hi")])
        ]
        assert any(d.event == "message" and d.text == "Hallo" for d in deltas)
        assert any(
            d.event == "usage" and d.input_tokens == 42 and d.output_tokens == 7
            for d in deltas
        )
        assert calls[0]["stream_options"] == {"include_usage": True}

        calls.clear()
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions(fail_stream_options=True))
        )
        fallback_deltas = [
            d
            async for d in client.chat_stream([ChatMessage(role="user", content="Hi")])
        ]
        assert any(d.event == "message" and d.text == "Hallo" for d in fallback_deltas)
        assert len(calls) == 2
        assert "stream_options" not in calls[1]

    asyncio.run(run_test())
