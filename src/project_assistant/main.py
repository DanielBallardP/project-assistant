import json
import logging
from collections.abc import AsyncIterator, Callable
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import httpx
import openai
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from project_assistant import prompts
from project_assistant.agent import build_agent
from project_assistant.audit import (
    AuditLogger,
    AuditRecord,
    AuditSqlQuery,
    get_audit_logger,
)
from project_assistant.auth import (
    JwksTokenVerifier,
    UserContext,
    get_current_user,
    get_token_verifier,
)
from project_assistant.config import Settings, get_settings
from project_assistant.llm import (
    ChatMessage,
    EmbeddingClient,
    LLMClient,
    UsageMeter,
    get_chat_model,
    get_embedding_client,
    get_llm_client,
)
from project_assistant.mock_oidc import create_mock_oidc_app
from project_assistant.rag.answering import (
    ABSTAIN_ANSWER,
    build_messages,
    split_citations,
    to_sources,
)
from project_assistant.rag.retrieval import retrieve
from project_assistant.rag.store import Hit, VectorStoreProtocol, build_vector_store
from project_assistant.rate_limit import enforce_rate_limit
from project_assistant.sql_tool import SqlEvidence

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)

RETRIEVAL_ERROR = "Document retrieval failed. Please try again."
LLM_ERROR = "The language model could not generate a response."
AGENT_LIMIT_ERROR = "The assistant needed too many steps to answer this question."
AGENT_RECURSION_LIMIT = 12


def sse(event: str | None, data: dict) -> str:
    """Format a Server-Sent Event (SSE) string.

    If event is None, the default "message" event type is used.
    """
    event_line = f"event: {event}\n" if event else ""
    data_line = f"data: {json.dumps(data, ensure_ascii=False)}\n"
    return f"{event_line}{data_line}\n"


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, str)
            or (isinstance(part, dict) and part.get("type") == "text")
        ]
        return "".join(parts).strip()
    return ""


async def get_http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        yield client


@lru_cache
def _get_cached_vector_store(
    vector_store: str,
    chroma_path: str,
    qdrant_path: str,
    qdrant_url: str,
    qdrant_api_key: str,
    collection_name: str,
    embedding_model: str,
) -> VectorStoreProtocol:
    """Reuse one vector store client per config so local Qdrant file locks don't collide."""
    return build_vector_store(
        Settings(
            vector_store=vector_store,  # type: ignore[arg-type]
            chroma_path=chroma_path,
            qdrant_path=qdrant_path,
            qdrant_url=qdrant_url,
            qdrant_api_key=qdrant_api_key,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )
    )


def get_vector_store_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[], VectorStoreProtocol]:
    return lambda: _get_cached_vector_store(
        settings.vector_store,
        settings.chroma_path,
        settings.qdrant_path,
        settings.qdrant_url,
        settings.qdrant_api_key,
        settings.collection_name,
        settings.embedding_model,
    )


class HealthResponse(BaseModel):
    status: str
    app_name: str
    llm_base_url: str
    llm_model: str
    embedding_model: str
    reasoning_level: str


class AuthConfigResponse(BaseModel):
    auth_mode: str
    tenant_id: str | None = None
    client_id: str | None = None
    api_scope: str | None = None
    dev_token_url: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str


def create_app() -> FastAPI:
    app = FastAPI(title="Project Assistant")
    startup_settings = get_settings()

    if startup_settings.enable_mock_oidc:
        scope = startup_settings.effective_entra_api_scope.rsplit("/", 1)[-1]
        mock_oidc_app = create_mock_oidc_app(
            issuer=startup_settings.effective_entra_issuer,
            audience=startup_settings.effective_entra_audience,
            scope=scope,
        )
        app.mount("/mock-oidc", mock_oidc_app)

        async def _fetch_embedded_jwks(_uri: str) -> dict:
            transport = httpx.ASGITransport(app=mock_oidc_app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://mock-oidc"
            ) as client:
                response = await client.get("/.well-known/jwks.json")
                response.raise_for_status()
                return response.json()

        embedded_verifier = JwksTokenVerifier(
            issuer=startup_settings.effective_entra_issuer,
            audience=startup_settings.effective_entra_audience,
            jwks_uri="http://mock-oidc/.well-known/jwks.json",
            required_scope=scope,
            jwks_fetcher=_fetch_embedded_jwks,
        )
        app.dependency_overrides[get_token_verifier] = lambda: embedded_verifier

    @app.get("/health")
    def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            llm_base_url=settings.llm_base_url,
            llm_model=settings.llm_model,
            embedding_model=settings.embedding_model,
            reasoning_level=settings.reasoning_level,
        )

    @app.get("/health/llm")
    async def health_llm(
        settings: Annotated[Settings, Depends(get_settings)],
        client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    ) -> list[str]:
        headers = (
            {"Authorization": f"Bearer {settings.llm_api_key}"}
            if settings.llm_api_key and settings.llm_api_key != "not-needed"
            else {}
        )
        try:
            response = await client.get(
                f"{settings.llm_base_url.rstrip('/')}/models",
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503, detail=f"LLM server unreachable: {exc}"
            ) from exc
        return [model["id"] for model in response.json()["data"]]

    @app.get("/auth/config")
    def auth_config(
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> AuthConfigResponse:
        if settings.auth_mode == "demo":
            return AuthConfigResponse(auth_mode="demo")
        dev_token_url = (
            "/mock-oidc/token"
            if settings.enable_mock_oidc
            else (settings.entra_dev_token_url or None)
        )
        return AuthConfigResponse(
            auth_mode="entra",
            tenant_id=settings.entra_tenant_id or None,
            client_id=settings.entra_client_id or None,
            api_scope=settings.effective_entra_api_scope or None,
            dev_token_url=dev_token_url,
        )

    @app.get("/me")
    def me(
        user: Annotated[UserContext, Depends(get_current_user)],
    ) -> UserContext:
        return user

    def _require_raw_chat_enabled(
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> None:
        if not settings.enable_raw_chat:
            raise HTTPException(status_code=404, detail="Not Found")

    @app.post(
        "/chat",
        dependencies=[
            Depends(_require_raw_chat_enabled),
            Depends(enforce_rate_limit),
        ],
    )
    async def chat(
        request: ChatRequest,
        llm: Annotated[LLMClient, Depends(get_llm_client)],
        _user: Annotated[UserContext, Depends(get_current_user)],
    ) -> ChatResponse:
        messages = [
            ChatMessage(role="system", content=prompts.SYSTEM_PROMPT),
            ChatMessage(role="user", content=request.message),
        ]
        try:
            answer = (await llm.chat(messages)).strip()
        except openai.APIConnectionError as exc:
            raise HTTPException(
                status_code=503, detail=f"LLM server unreachable: {exc}"
            ) from exc
        except openai.APIStatusError as exc:
            raise HTTPException(
                status_code=502, detail=f"LLM server error: {exc}"
            ) from exc
        except openai.APIError as exc:
            raise HTTPException(
                status_code=502, detail=f"LLM server error: {exc}"
            ) from exc
        return ChatResponse(answer=answer)

    @app.post("/chat/stream", dependencies=[Depends(enforce_rate_limit)])
    async def chat_stream(
        request: ChatRequest,
        settings: Annotated[Settings, Depends(get_settings)],
        llm: Annotated[LLMClient, Depends(get_llm_client)],
        embeddings: Annotated[EmbeddingClient, Depends(get_embedding_client)],
        store_factory: Annotated[
            Callable[[], VectorStoreProtocol], Depends(get_vector_store_factory)
        ],
        user: Annotated[UserContext, Depends(get_current_user)],
        audit_logger: Annotated[AuditLogger, Depends(get_audit_logger)],
    ) -> StreamingResponse:

        async def event_source() -> AsyncIterator[str]:
            request_id = str(uuid4())
            meter = UsageMeter()

            def _emit_audit(
                *,
                status: str,
                retrieved_doc_ids: list[str] | None = None,
                cited_doc_ids: list[str] | None = None,
                unknown_doc_ids: list[str] | None = None,
                abstained: bool = False,
            ) -> None:
                audit_logger.record(
                    AuditRecord(
                        request_id=request_id,
                        auth_mode=user.auth_mode,
                        subject=user.subject,
                        role=user.role,
                        mode="rag",
                        model=settings.llm_model,
                        search_mode=settings.search_mode,
                        latency_s=meter.latency_s,
                        input_tokens=meter.input_tokens,
                        output_tokens=meter.output_tokens,
                        retrieved_doc_ids=retrieved_doc_ids or [],
                        cited_doc_ids=cited_doc_ids or [],
                        unknown_doc_ids=unknown_doc_ids or [],
                        abstained=abstained,
                        status=status,  # type: ignore[arg-type]
                    )
                )

            try:
                store = store_factory()
                hits = await retrieve(
                    request.message,
                    embeddings=embeddings,
                    store=store,
                    role=user.role,
                    search_mode=settings.search_mode,
                )
            except Exception:
                logger.exception("Document retrieval failed")
                _emit_audit(status="error")
                yield sse("error", {"error": RETRIEVAL_ERROR})
                return

            retrieved_doc_ids = list(dict.fromkeys(hit.doc_id for hit in hits))
            yield sse(
                "sources",
                {"sources": [source.model_dump() for source in to_sources(hits)]},
            )

            if not hits:
                # Nothing to ground an answer on, so the LLM is not called at all.
                yield sse(None, {"token": ABSTAIN_ANSWER})
                yield sse("citations", {"cited": [], "abstained": True})
                _emit_audit(status="ok", abstained=True)
                yield sse("done", {})
                return

            answer_parts: list[str] = []
            try:
                messages = build_messages(request.message, hits)
                async for delta in llm.chat_stream(messages):
                    if delta.event == "usage":
                        meter.record_tokens(delta.input_tokens, delta.output_tokens)
                        continue
                    if not delta.text:
                        continue
                    if delta.event == "reasoning":
                        yield sse("reasoning", {"reasoning": delta.text})
                    else:
                        answer_parts.append(delta.text)
                        yield sse(None, {"token": delta.text})
            except Exception:
                logger.exception("LLM streaming failed")
                _emit_audit(status="error", retrieved_doc_ids=retrieved_doc_ids)
                yield sse("error", {"error": LLM_ERROR})
                return

            answer = "".join(answer_parts)
            cited, unknown = split_citations(answer, hits)
            if unknown:
                logger.warning("Answer cites documents never retrieved: %s", unknown)
            abstained = not cited and ABSTAIN_ANSWER in answer
            yield sse(
                "citations",
                {
                    "cited": cited,
                    "abstained": abstained,
                },
            )
            _emit_audit(
                status="ok",
                retrieved_doc_ids=retrieved_doc_ids,
                cited_doc_ids=cited,
                unknown_doc_ids=unknown,
                abstained=abstained,
            )
            yield sse("done", {})

        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.post("/agent/stream", dependencies=[Depends(enforce_rate_limit)])
    async def agent_stream(
        request: ChatRequest,
        settings: Annotated[Settings, Depends(get_settings)],
        chat_model: Annotated[BaseChatModel, Depends(get_chat_model)],
        embeddings: Annotated[EmbeddingClient, Depends(get_embedding_client)],
        store_factory: Annotated[
            Callable[[], VectorStoreProtocol], Depends(get_vector_store_factory)
        ],
        user: Annotated[UserContext, Depends(get_current_user)],
        audit_logger: Annotated[AuditLogger, Depends(get_audit_logger)],
    ) -> StreamingResponse:

        async def event_source() -> AsyncIterator[str]:
            request_id = str(uuid4())
            meter = UsageMeter()
            collected_hits: list[Hit] = []
            collected_queries: list[SqlEvidence] = []
            answer = ""

            def _emit_audit(
                *,
                status: str,
                cited_doc_ids: list[str] | None = None,
                unknown_doc_ids: list[str] | None = None,
                abstained: bool = False,
            ) -> None:
                audit_logger.record(
                    AuditRecord(
                        request_id=request_id,
                        auth_mode=user.auth_mode,
                        subject=user.subject,
                        role=user.role,
                        mode="agent",
                        model=settings.llm_model,
                        search_mode=settings.search_mode,
                        latency_s=meter.latency_s,
                        input_tokens=meter.input_tokens,
                        output_tokens=meter.output_tokens,
                        retrieved_doc_ids=list(
                            dict.fromkeys(hit.doc_id for hit in collected_hits)
                        ),
                        cited_doc_ids=cited_doc_ids or [],
                        unknown_doc_ids=unknown_doc_ids or [],
                        abstained=abstained,
                        sql_queries=[
                            AuditSqlQuery(
                                sql=q.sql,
                                row_count=q.row_count,
                                truncated=q.truncated,
                                denied=q.denied,
                                error=q.error,
                            )
                            for q in collected_queries
                        ],
                        status=status,  # type: ignore[arg-type]
                    )
                )

            try:
                agent = build_agent(
                    chat_model,
                    user.role,
                    embeddings=embeddings,
                    store_factory=store_factory,
                    collected_hits=collected_hits,
                    collected_queries=collected_queries,
                    search_mode=settings.search_mode,
                    reference_date=settings.effective_reference_date,
                )
                async for update in agent.astream(
                    {"messages": [("user", request.message)]},
                    config={"recursion_limit": AGENT_RECURSION_LIMIT},
                    stream_mode="updates",
                ):
                    for node, payload in update.items():
                        for message in payload["messages"]:
                            if node == "tools":
                                yield sse(
                                    "tool", {"name": message.name, "status": "done"}
                                )
                            else:
                                meter.record_message_usage(message)
                                if message.tool_calls:
                                    for call in message.tool_calls:
                                        yield sse(
                                            "tool",
                                            {"name": call["name"], "status": "start"},
                                        )
                                else:
                                    text = _message_text(message.content)
                                    if text:
                                        answer = text
            except GraphRecursionError:
                logger.exception("Agent stopped at the recursion limit")
                _emit_audit(status="recursion_limit")
                yield sse("error", {"error": AGENT_LIMIT_ERROR})
                return
            except Exception:
                logger.exception("Agent run failed")
                _emit_audit(status="error")
                yield sse("error", {"error": LLM_ERROR})
                return

            if not answer:
                logger.error("Agent finished without an answer")
                _emit_audit(status="error")
                yield sse("error", {"error": LLM_ERROR})
                return

            yield sse(
                "sources",
                {"sources": [s.model_dump() for s in to_sources(collected_hits)]},
            )
            yield sse(None, {"token": answer})
            cited, unknown = split_citations(answer, collected_hits)
            if unknown:
                logger.warning("Answer cites documents never retrieved: %s", unknown)
            abstained = not cited and ABSTAIN_ANSWER in answer
            yield sse(
                "citations",
                {"cited": cited, "abstained": abstained},
            )
            if collected_queries:
                yield sse(
                    "db_evidence",
                    {"queries": [q.model_dump() for q in collected_queries]},
                )
            _emit_audit(
                status="ok",
                cited_doc_ids=cited,
                unknown_doc_ids=unknown,
                abstained=abstained,
            )
            yield sse("done", {})

        return StreamingResponse(event_source(), media_type="text/event-stream")

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


app = create_app()
