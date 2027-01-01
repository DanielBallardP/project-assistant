import time
from collections.abc import AsyncIterator, Callable
from functools import lru_cache
from typing import Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel

from project_assistant.config import get_settings


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class StreamDelta(BaseModel):
    event: Literal["message", "reasoning", "usage"] = "message"
    text: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None


class UsageMeter:
    """Accumulates LLM token usage and wall-clock latency across one request."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._started = clock()
        self._input_tokens = 0
        self._output_tokens = 0
        self._has_usage = False

    def record_tokens(
        self, input_tokens: int | None, output_tokens: int | None
    ) -> None:
        if input_tokens is None and output_tokens is None:
            return
        self._has_usage = True
        self._input_tokens += int(input_tokens or 0)
        self._output_tokens += int(output_tokens or 0)

    def record_message_usage(self, message: object) -> None:
        """Extract token usage from a LangChain AIMessage across providers."""
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict):
            inp = usage.get("input_tokens")
            out = usage.get("output_tokens")
            if inp is not None or out is not None:
                self.record_tokens(inp, out)
                return

        response_metadata = getattr(message, "response_metadata", None)
        if isinstance(response_metadata, dict):
            token_usage = response_metadata.get(
                "token_usage"
            ) or response_metadata.get("usage_metadata")
            if isinstance(token_usage, dict):
                inp = token_usage.get("prompt_tokens")
                if inp is None:
                    inp = token_usage.get("prompt_token_count")
                out = token_usage.get("completion_tokens")
                if out is None:
                    out = token_usage.get("candidates_token_count")
                self.record_tokens(inp, out)

    @property
    def input_tokens(self) -> int | None:
        return self._input_tokens if self._has_usage else None

    @property
    def output_tokens(self) -> int | None:
        return self._output_tokens if self._has_usage else None

    @property
    def latency_s(self) -> float:
        return round(self._clock() - self._started, 3)


class EmbeddingClient(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class OpenAICompatibleEmbeddings:
    def __init__(
        self,
        base_url: str,
        model: str,
        query_prefix: str = "",
        document_prefix: str = "",
        api_key: str = "not-needed",
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float] | None] = [None] * len(texts)

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = await self._client.embeddings.create(
                model=self._model,
                input=batch,
            )

            for position, item in enumerate(response.data):
                index = position if item.index is None else item.index
                if index < 0 or index >= len(batch):
                    raise RuntimeError(
                        f"Embedding response index {index} is outside the batch"
                    )
                vectors[start + index] = list(item.embedding)

        if any(vector is None for vector in vectors):
            raise RuntimeError(
                "Embedding response did not contain a vector for every input"
            )

        return [vector for vector in vectors if vector is not None]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed([f"{self._document_prefix}{text}" for text in texts])

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([f"{self._query_prefix}{text}"])
        return vectors[0]


@lru_cache
def get_embedding_client() -> EmbeddingClient:
    """Return a shared embedding client so requests reuse AsyncOpenAI's HTTP connection pool.

    FastAPI calls dependencies for each request; caching avoids constructing a
    new client and connection pool every time. If LLM settings change at
    runtime, clear this cache and the settings cache before creating a client.
    """
    settings = get_settings()

    return OpenAICompatibleEmbeddings(
        base_url=settings.effective_embedding_base_url,
        model=settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
        document_prefix=settings.embedding_document_prefix,
        api_key=settings.effective_embedding_api_key,
    )


class LLMClient(Protocol):
    async def chat(self, messages: list[ChatMessage]) -> str: ...
    def chat_stream(
        self, messages: list[ChatMessage]
    ) -> AsyncIterator[StreamDelta]: ...


class OpenAICompatibleClient:
    """Talks to any OpenAI-compatible server (LM Studio now, Azure OpenAI later)."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed") -> None:
        # LM Studio ignores the key, but the SDK requires a non-empty one.
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    async def chat(self, messages: list[ChatMessage]) -> str:
        response = await self._client.chat.completions.create(
            model=self._model, messages=[message.model_dump() for message in messages]
        )

        return response.choices[0].message.content or ""

    async def chat_stream(
        self, messages: list[ChatMessage]
    ) -> AsyncIterator[StreamDelta]:
        payload = [message.model_dump() for message in messages]
        try:
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=payload,
                stream=True,
                stream_options={"include_usage": True},
            )
        except BadRequestError:
            # Fallback for OpenAI-compatible servers that reject stream_options.
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=payload,
                stream=True,
            )
        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens = getattr(usage, "prompt_tokens", None)
                completion_tokens = getattr(usage, "completion_tokens", None)
                if prompt_tokens is not None or completion_tokens is not None:
                    yield StreamDelta(
                        event="usage",
                        input_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if not reasoning:
                reasoning = getattr(delta, "reasoning", None)
            if reasoning:
                yield StreamDelta(event="reasoning", text=reasoning)

            if delta.content:
                yield StreamDelta(event="message", text=delta.content)


@lru_cache
def get_llm_client() -> LLMClient:
    """Return a shared client so requests reuse AsyncOpenAI's HTTP connection pool.

    FastAPI calls dependencies for each request; caching avoids constructing a
    new client and connection pool every time. If LLM settings change at
    runtime, clear this cache and the settings cache before creating a client.
    """
    settings = get_settings()

    return OpenAICompatibleClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
    )


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Return the shared LangChain chat model used by the LangGraph agent."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.llm_api_key,
            timeout=600,
        )

    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=600,
    )
