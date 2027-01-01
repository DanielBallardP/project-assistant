import sqlite3
from collections.abc import AsyncIterator
from importlib import import_module

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from project_assistant import agent as agent_module
from project_assistant.agent import get_chat_model
from project_assistant.audit import AuditRecord, get_audit_logger
from project_assistant.auth import (
    AuthenticationError,
    AuthorizationError,
    UserContext,
    get_token_verifier,
)
from project_assistant.config import Settings, get_settings
from project_assistant.llm import StreamDelta, get_embedding_client, get_llm_client
from project_assistant.main import create_app, get_http_client, get_vector_store_factory
from project_assistant.rag.answering import ABSTAIN_ANSWER
from project_assistant.rag.store import Hit

main_module = import_module("project_assistant.main")


class FakeEmbeddings:
    async def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2]


class FakeVectorStore:
    def __init__(self) -> None:
        self.query_args: dict | None = None

    def query(self, *, embedding: list[float], k: int, where: dict) -> list[Hit]:
        self.query_args = {"embedding": embedding, "k": k, "where": where}
        return [
            Hit(
                chunk_id="DOC-1#0",
                doc_id="DOC-1",
                title="Test document",
                text="Test context.",
                score=0.9,
                metadata={
                    "doc_id": "DOC-1",
                    "title": "Test document",
                    "revision": "A",
                    "datum": "21.10.2026",
                    "vertraulichkeit": "intern",
                    "is_current": True,
                },
            )
        ]


class EmptyVectorStore:
    """A store that finds nothing, for the 'no hits' case."""

    def query(self, *, embedding: list[float], k: int, where: dict) -> list[Hit]:
        return []


class ScriptedLLM:
    """Streams one fixed answer and records whether it was called at all."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.received: list = []

    async def chat(self, messages):
        return self.answer

    async def chat_stream(self, messages):
        self.received = messages
        yield StreamDelta(text=self.answer)


def install_fake_rag(app, store=None):
    if store is None:
        store = FakeVectorStore()
    app.dependency_overrides[get_embedding_client] = FakeEmbeddings
    app.dependency_overrides[get_vector_store_factory] = lambda: lambda: store
    return store


class FakeToolModel(FakeMessagesListChatModel):
    """Plays back scripted replies. bind_tools is a no-op: the script decides."""

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def post_agent(model, *, role: str | None = None):
    app = create_app()
    app.dependency_overrides[get_chat_model] = lambda: model
    store = install_fake_rag(app)
    headers = {"X-Demo-Role": role} if role else {}
    response = TestClient(app).post(
        "/agent/stream", json={"message": "Hallo"}, headers=headers
    )
    return response, store


def test_health_returns_ok():
    app = create_app()
    test_settings = Settings(
        app_name="Test Project Assistant",
        llm_base_url="http://testserver:8000",
        llm_model="test-model",
        embedding_model="test-embedding-model",
        reasoning_level="test-reasoning-level",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "Test Project Assistant",
        "llm_base_url": "http://testserver:8000",
        "llm_model": "test-model",
        "embedding_model": "test-embedding-model",
        "reasoning_level": "test-reasoning-level",
    }


def test_health_llm_returns_model_ids_without_server():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url == "http://llm.test/v1/models"
        return httpx.Response(
            200,
            json={"data": [{"id": "test-model-1"}, {"id": "test-model-2"}]},
        )

    async def override_http_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            yield client

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_base_url="http://llm.test/v1"
    )
    app.dependency_overrides[get_http_client] = override_http_client
    client = TestClient(app)

    response = client.get("/health/llm")

    assert response.status_code == 200
    assert response.json() == ["test-model-1", "test-model-2"]


def test_chat_is_disabled_by_default_in_demo_and_entra_modes(fake_llm):
    for settings in (
        Settings(_env_file=None, auth_mode="demo"),
        make_entra_settings(),
    ):
        app = create_app()
        app.dependency_overrides[get_settings] = lambda s=settings: s
        app.dependency_overrides[get_llm_client] = lambda: fake_llm
        client = TestClient(app)

        response = client.post("/chat", json={"message": "Hallo"})
        assert response.status_code == 404
        assert fake_llm.received == []


def test_chat_returns_answer_from_llm_when_enabled(fake_llm):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, enable_raw_chat=True
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    client = TestClient(app)

    response = client.post("/chat", json={"message": "Hallo, wie geht es dir?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Dies ist eine simulierte Antwort."}
    assert fake_llm.received[0].role == "system"
    assert fake_llm.received[-1].role == "user"


def test_chat_with_empty_message_returns_422_when_enabled(fake_llm):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, enable_raw_chat=True
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    client = TestClient(app)

    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_stream_returns_sse_events(fake_llm):
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    store = install_fake_rag(app)
    client = TestClient(app)

    response = client.post("/chat/stream", json={"message": "Hallo"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: sources" in response.text
    assert '"doc_id": "DOC-1"' in response.text
    assert 'data: {"token": "Dies"}' in response.text
    assert "event: done\ndata: {}\n\n" in response.text
    assert store.query_args == {
        "embedding": [0.1, 0.2],
        "k": 4,
        "where": {
            "$and": [
                {"vertraulichkeit": {"$in": ["intern"]}},
                {"is_current": True},
            ]
        },
    }
    assert fake_llm.received[0].role == "system"
    assert "Test context." in fake_llm.received[-1].content
    assert fake_llm.received[-1].role == "user"


def test_chat_stream_uses_demo_role_header(fake_llm):
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    store = install_fake_rag(app)
    client = TestClient(app)

    response = client.post(
        "/chat/stream",
        json={"message": "Hallo"},
        headers={"X-Demo-Role": "projektleitung"},
    )

    assert response.status_code == 200
    assert store.query_args is not None
    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern", "vertraulich"]}},
            {"is_current": True},
        ]
    }


def test_chat_stream_rejects_unknown_demo_role(fake_llm):
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    store = install_fake_rag(app)
    client = TestClient(app)

    response = client.post(
        "/chat/stream",
        json={"message": "Hallo"},
        headers={"X-Demo-Role": "admin"},
    )

    assert response.status_code == 422
    assert store.query_args is None
    assert fake_llm.received == []


def test_chat_stream_emits_generic_error_event_when_retrieval_fails(
    fake_llm, monkeypatch
):
    async def failing_retrieve(*args, **kwargs):
        raise RuntimeError("private vector-store details")

    monkeypatch.setattr(main_module, "retrieve", failing_retrieve)
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    install_fake_rag(app)
    client = TestClient(app)

    response = client.post("/chat/stream", json={"message": "Hallo"})

    assert response.status_code == 200
    assert (
        'event: error\ndata: {"error": "Document retrieval failed. Please try again."}'
        in response.text
    )
    assert "private vector-store details" not in response.text
    assert "event: sources" not in response.text
    assert "event: done" not in response.text
    assert fake_llm.received == []


def test_chat_stream_maps_store_creation_failure_to_generic_error_event(fake_llm):
    def failing_store_factory():
        raise RuntimeError("private collection configuration")

    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_embedding_client] = FakeEmbeddings
    app.dependency_overrides[get_vector_store_factory] = lambda: failing_store_factory
    client = TestClient(app)

    response = client.post("/chat/stream", json={"message": "Hallo"})

    assert response.status_code == 200
    assert "Document retrieval failed. Please try again." in response.text
    assert "private collection configuration" not in response.text
    assert "event: sources" not in response.text
    assert "event: done" not in response.text
    assert fake_llm.received == []


def test_root_returns_html(fake_llm):
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_chat_stream_returns_reasoning_events():
    class ReasoningLLM:
        async def chat(self, messages):
            return ""

        async def chat_stream(self, messages):
            yield StreamDelta(event="reasoning", text="Ich prüfe")
            yield StreamDelta(event="message", text="Die Antwort")

    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: ReasoningLLM()
    install_fake_rag(app)
    client = TestClient(app)

    response = client.post("/chat/stream", json={"message": "Hallo"})

    assert response.status_code == 200
    assert 'event: reasoning\ndata: {"reasoning": "Ich prüfe"}' in response.text
    assert 'data: {"token": "Die Antwort"}' in response.text


def test_chat_stream_emits_error_event_when_llm_fails():
    class FailingStreamLLM:
        async def chat(self, messages):
            return ""

        async def chat_stream(self, messages):
            raise openai.APIConnectionError(
                request=httpx.Request("POST", "http://llm.test/v1/chat/completions")
            )
            yield StreamDelta(text="")

    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: FailingStreamLLM()
    install_fake_rag(app)
    client = TestClient(app)

    response = client.post("/chat/stream", json={"message": "Hallo"})

    assert response.status_code == 200
    assert "event: error" in response.text
    assert (
        'data: {"error": "The language model could not generate a response."}'
        in response.text
    )
    assert "Connection error." not in response.text
    assert "event: done" not in response.text


def post_question(llm, store=None):
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: llm
    install_fake_rag(app, store)
    return TestClient(app).post("/chat/stream", json={"message": "Hallo"})


def test_chat_stream_emits_citations_for_documents_the_answer_cites():
    response = post_question(ScriptedLLM("Das steht in [DOC-1]."))

    assert (
        'event: citations\ndata: {"cited": ["DOC-1"], "abstained": false}'
        in response.text
    )
    assert response.text.index("event: citations") < response.text.index("event: done")


def test_chat_stream_marks_abstain_answer_without_citations():
    response = post_question(ScriptedLLM(ABSTAIN_ANSWER))

    assert 'event: citations\ndata: {"cited": [], "abstained": true}' in response.text


def test_chat_stream_answer_without_citation_is_not_an_abstain():
    response = post_question(ScriptedLLM("Irgendeine Antwort."))

    assert 'event: citations\ndata: {"cited": [], "abstained": false}' in response.text


def test_chat_stream_ignores_cited_ids_that_were_never_retrieved():
    response = post_question(ScriptedLLM("Laut [XX-9] ist das so."))

    assert 'event: citations\ndata: {"cited": [], "abstained": false}' in response.text


def test_chat_stream_without_hits_abstains_and_never_calls_the_llm():
    llm = ScriptedLLM("Darf nie aufgerufen werden.")

    response = post_question(llm, store=EmptyVectorStore())

    assert llm.received == []
    assert 'event: sources\ndata: {"sources": []}' in response.text
    assert f'data: {{"token": "{ABSTAIN_ANSWER}"}}' in response.text
    assert 'event: citations\ndata: {"cited": [], "abstained": true}' in response.text
    assert "event: done\ndata: {}\n\n" in response.text


def test_chat_stream_hides_unexpected_llm_errors_from_the_client():
    class BrokenLLM:
        async def chat(self, messages):
            return ""

        async def chat_stream(self, messages):
            raise RuntimeError("secret internals")
            yield StreamDelta(text="")

    response = post_question(BrokenLLM())

    assert (
        'data: {"error": "The language model could not generate a response."}'
        in response.text
    )
    assert "secret internals" not in response.text
    assert "event: citations" not in response.text
    assert "event: done" not in response.text


def test_agent_stream_emits_steps_sources_answer_and_citations_in_order():
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "Prüfdruck"}),
            AIMessage("Der Prüfdruck war 24 bar [DOC-1]."),
        ]
    )

    response, _ = post_agent(model)
    text = response.text

    assert response.status_code == 200
    assert 'event: tool\ndata: {"name": "search_documents", "status": "start"}' in text
    assert 'event: tool\ndata: {"name": "search_documents", "status": "done"}' in text
    answer = 'data: {"token": "Der Prüfdruck war 24 bar [DOC-1]."}'
    assert (
        text.index("event: sources")
        < text.index(answer)
        < text.index("event: citations")
        < text.index("event: done")
    )
    assert 'event: citations\ndata: {"cited": ["DOC-1"], "abstained": false}' in text


def test_agent_stream_searches_as_mitarbeiter_by_default():
    model = FakeToolModel(
        responses=[tool_call("search_documents", {"query": "x"}), AIMessage("ok")]
    )

    _, store = post_agent(model)

    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern"]}},
            {"is_current": True},
        ]
    }


def test_agent_stream_passes_the_demo_role_to_the_search():
    model = FakeToolModel(
        responses=[tool_call("search_documents", {"query": "x"}), AIMessage("ok")]
    )

    _, store = post_agent(model, role="projektleitung")

    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern", "vertraulich"]}},
            {"is_current": True},
        ]
    }


def test_agent_stream_rejects_unknown_demo_role():
    model = FakeToolModel(responses=[AIMessage("darf nicht laufen")])

    response, store = post_agent(model, role="admin")

    assert response.status_code == 422
    assert store.query_args is None


def test_agent_stream_abstain_answer_has_no_sources_or_citations():
    model = FakeToolModel(responses=[AIMessage(ABSTAIN_ANSWER)])

    response, _ = post_agent(model)
    text = response.text

    assert "event: tool" not in text
    assert 'event: sources\ndata: {"sources": []}' in text
    assert f'data: {{"token": "{ABSTAIN_ANSWER}"}}' in text
    assert 'event: citations\ndata: {"cited": [], "abstained": true}' in text


def test_agent_stream_sql_only_question_has_no_sources(tmp_path, monkeypatch):
    db = tmp_path / "project.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE projekte (id TEXT); INSERT INTO projekte VALUES ('P-1');"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(agent_module, "DB_PATH", db)
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT count(*) FROM projekte"}),
            AIMessage("Es gibt 1 Projekt."),
        ]
    )

    response, _ = post_agent(model)
    text = response.text

    assert 'event: tool\ndata: {"name": "query_database", "status": "done"}' in text
    assert 'event: sources\ndata: {"sources": []}' in text
    assert 'event: citations\ndata: {"cited": [], "abstained": false}' in text


def test_agent_stream_hides_failures_from_the_client(monkeypatch):
    def broken_build_agent(*args, **kwargs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(main_module, "build_agent", broken_build_agent)

    response, _ = post_agent(FakeToolModel(responses=[AIMessage("x")]))
    text = response.text

    assert (
        'data: {"error": "The language model could not generate a response."}' in text
    )
    assert "secret internals" not in text
    assert "event: done" not in text


def test_agent_stream_reports_the_step_limit(monkeypatch):
    monkeypatch.setattr(main_module, "AGENT_RECURSION_LIMIT", 4)
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "x"}, call_id=f"c{i}")
            for i in range(30)
        ]
    )

    response, _ = post_agent(model)
    text = response.text

    assert "The assistant needed too many steps to answer this question." in text
    assert "event: done" not in text


class FakeTokenVerifier:
    """Test double for TokenVerifier: returns a fixed user or raises an auth error."""

    def __init__(
        self,
        *,
        user: UserContext | None = None,
        error: Exception | None = None,
    ) -> None:
        self._user = user
        self._error = error
        self.received_tokens: list[str] = []

    async def verify(self, token: str) -> UserContext:
        self.received_tokens.append(token)
        if self._error is not None:
            raise self._error
        assert self._user is not None
        return self._user


def make_entra_settings(**overrides) -> Settings:
    defaults = {
        "auth_mode": "entra",
        "entra_tenant_id": "tenant-123",
        "entra_client_id": "client-456",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_auth_config_in_demo_mode():
    app = create_app()
    response = TestClient(app).get("/auth/config")

    assert response.status_code == 200
    assert response.json() == {
        "auth_mode": "demo",
        "tenant_id": None,
        "client_id": None,
        "api_scope": None,
        "dev_token_url": None,
    }


def test_auth_config_in_entra_mode():
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings(
        entra_dev_token_url="http://127.0.0.1:8001/token"
    )
    response = TestClient(app).get("/auth/config")

    assert response.status_code == 200
    assert response.json() == {
        "auth_mode": "entra",
        "tenant_id": "tenant-123",
        "client_id": "client-456",
        "api_scope": "api://client-456/access_as_user",
        "dev_token_url": "http://127.0.0.1:8001/token",
    }


def test_me_in_demo_mode_uses_demo_role_header():
    app = create_app()
    response = TestClient(app).get("/me", headers={"X-Demo-Role": "projektleitung"})

    assert response.status_code == 200
    assert response.json()["role"] == "projektleitung"
    assert response.json()["auth_mode"] == "demo"


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/me", None),
        ("POST", "/chat", {"message": "Hallo"}),
        ("POST", "/chat/stream", {"message": "Hallo"}),
        ("POST", "/agent/stream", {"message": "Hallo"}),
    ],
)
def test_entra_mode_requires_bearer_token_on_all_protected_endpoints(
    fake_llm, method, path, body
):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings(
        enable_raw_chat=True
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_chat_model] = lambda: FakeToolModel(
        responses=[AIMessage("darf nicht laufen")]
    )
    store = install_fake_rag(app)

    response = TestClient(app).request(method, path, json=body)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert store.query_args is None
    assert fake_llm.received == []


def test_entra_mode_returns_401_with_www_authenticate_when_token_invalid():
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings()
    app.dependency_overrides[get_token_verifier] = lambda: FakeTokenVerifier(
        error=AuthenticationError("Token has expired.")
    )

    response = TestClient(app).get(
        "/me", headers={"Authorization": "Bearer expired-token"}
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Token has expired."}


def test_entra_mode_returns_403_when_user_has_no_app_role(fake_llm):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings()
    app.dependency_overrides[get_token_verifier] = lambda: FakeTokenVerifier(
        error=AuthorizationError("User does not have an assigned application role.")
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    store = install_fake_rag(app)

    response = TestClient(app).post(
        "/chat/stream",
        json={"message": "Hallo"},
        headers={"Authorization": "Bearer valid-but-unassigned"},
    )

    assert response.status_code == 403
    assert store.query_args is None
    assert fake_llm.received == []


def test_entra_mode_ignores_spoofed_demo_role_header_on_chat_stream(fake_llm):
    verifier = FakeTokenVerifier(
        user=UserContext(
            subject="oid-1",
            name="Max Mitarbeiter",
            role="mitarbeiter",
            roles=["mitarbeiter"],
            auth_mode="entra",
        )
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings()
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    store = install_fake_rag(app)

    response = TestClient(app).post(
        "/chat/stream",
        json={"message": "Hallo"},
        headers={
            "Authorization": "Bearer valid-mitarbeiter-token",
            "X-Demo-Role": "projektleitung",  # spoofing attempt!
        },
    )

    assert response.status_code == 200
    assert verifier.received_tokens == ["valid-mitarbeiter-token"]
    assert store.query_args is not None
    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern"]}},
            {"is_current": True},
        ]
    }


def test_entra_mode_ignores_spoofed_demo_role_header_on_agent_stream():
    verifier = FakeTokenVerifier(
        user=UserContext(
            subject="oid-1",
            name="Max Mitarbeiter",
            role="mitarbeiter",
            roles=["mitarbeiter"],
            auth_mode="entra",
        )
    )
    model = FakeToolModel(
        responses=[tool_call("search_documents", {"query": "x"}), AIMessage("ok")]
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings()
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_chat_model] = lambda: model
    store = install_fake_rag(app)

    response = TestClient(app).post(
        "/agent/stream",
        json={"message": "Hallo"},
        headers={
            "Authorization": "Bearer valid-mitarbeiter-token",
            "X-Demo-Role": "projektleitung",  # spoofing attempt!
        },
    )

    assert response.status_code == 200
    assert store.query_args is not None
    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern"]}},
            {"is_current": True},
        ]
    }


def test_entra_mode_allows_projektleitung_on_chat_and_agent(fake_llm):
    verifier = FakeTokenVerifier(
        user=UserContext(
            subject="oid-2",
            name="Sabine Leitung",
            role="projektleitung",
            roles=["projektleitung"],
            auth_mode="entra",
        )
    )
    model = FakeToolModel(
        responses=[tool_call("search_documents", {"query": "x"}), AIMessage("ok")]
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings(
        enable_raw_chat=True
    )
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_chat_model] = lambda: model
    store = install_fake_rag(app)
    client = TestClient(app)
    headers = {"Authorization": "Bearer valid-pl-token"}

    chat_res = client.post("/chat", json={"message": "Hallo"}, headers=headers)
    assert chat_res.status_code == 200

    agent_res = client.post("/agent/stream", json={"message": "Hallo"}, headers=headers)
    assert agent_res.status_code == 200
    assert store.query_args is not None
    assert store.query_args["where"] == {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern", "vertraulich"]}},
            {"is_current": True},
        ]
    }


def test_entra_mode_enforces_sql_column_rbac_and_ignores_spoofed_demo_role(
    tmp_path, monkeypatch
):
    db = tmp_path / "project.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE projekte (id TEXT PRIMARY KEY, budget_eur REAL);"
        "INSERT INTO projekte VALUES ('P-2041', 1850000.0);"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(agent_module, "DB_PATH", db)

    seen_tool_outputs: list[str] = []

    class CapturingToolModel(FakeToolModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            for msg in messages:
                if getattr(msg, "type", None) == "tool":
                    seen_tool_outputs.append(str(msg.content))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    verifier = FakeTokenVerifier(
        user=UserContext(
            subject="oid-1",
            name="Peter Gruber",
            role="mitarbeiter",
            roles=["mitarbeiter"],
            auth_mode="entra",
        )
    )
    model = CapturingToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT budget_eur FROM projekte"}),
            AIMessage(ABSTAIN_ANSWER),
        ]
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_entra_settings()
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_chat_model] = lambda: model
    install_fake_rag(app)

    response = TestClient(app).post(
        "/agent/stream",
        json={"message": "Wie hoch ist das Budget?"},
        headers={
            "Authorization": "Bearer valid-mitarbeiter-token",
            "X-Demo-Role": "projektleitung",  # spoofing attempt!
        },
    )

    assert response.status_code == 200
    assert seen_tool_outputs
    assert seen_tool_outputs[0].startswith("ERROR: Access denied:")
    assert "1850000" not in seen_tool_outputs[0]


class FakeAuditLogger:
    def __init__(self) -> None:
        self.records: list[AuditRecord] = []

    def record(self, event: AuditRecord) -> None:
        self.records.append(event)


def test_agent_stream_emits_db_evidence_and_audit_record(tmp_path, monkeypatch):
    db = tmp_path / "project.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE projekte (id TEXT PRIMARY KEY, name TEXT, budget_eur REAL);"
        "INSERT INTO projekte VALUES ('P-2041', 'Halle 3', 1850000.0);"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(agent_module, "DB_PATH", db)

    audit = FakeAuditLogger()
    model = FakeToolModel(
        responses=[
            tool_call(
                "query_database",
                {"sql": "SELECT id, name FROM projekte"},
                call_id="c1",
            ),
            tool_call(
                "query_database",
                {"sql": "SELECT budget_eur FROM projekte"},
                call_id="c2",
            ),
            AIMessage("Projekt P-2041 heißt Halle 3."),
        ]
    )
    app = create_app()
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_audit_logger] = lambda: audit
    install_fake_rag(app)

    response = TestClient(app).post(
        "/agent/stream",
        json={"message": "Projektinfo"},
        headers={"X-Demo-Role": "mitarbeiter"},
    )
    text = response.text

    assert response.status_code == 200
    assert "event: db_evidence" in text
    assert text.index("event: citations") < text.index("event: db_evidence") < text.index("event: done")
    assert '"P-2041"' in text
    assert '"denied": true' in text
    assert "1850000" not in text

    assert len(audit.records) == 1
    rec = audit.records[0]
    assert rec.mode == "agent"
    assert rec.role == "mitarbeiter"
    assert rec.subject == "demo:mitarbeiter"
    assert rec.status == "ok"
    assert len(rec.sql_queries) == 2
    assert rec.sql_queries[0].row_count == 1
    assert rec.sql_queries[0].denied is False
    assert rec.sql_queries[1].denied is True


def test_chat_stream_emits_audit_record_for_ok_abstain_and_error(fake_llm):
    audit = FakeAuditLogger()
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: ScriptedLLM(
        "Das steht in [DOC-1] und [FAKE-9]."
    )
    app.dependency_overrides[get_audit_logger] = lambda: audit
    install_fake_rag(app)
    client = TestClient(app)

    res_ok = client.post(
        "/chat/stream",
        json={"message": "Hallo"},
        headers={"X-Demo-Role": "projektleitung"},
    )
    assert res_ok.status_code == 200
    assert len(audit.records) == 1
    rec = audit.records[0]
    assert rec.mode == "rag"
    assert rec.role == "projektleitung"
    assert rec.retrieved_doc_ids == ["DOC-1"]
    assert rec.cited_doc_ids == ["DOC-1"]
    assert rec.unknown_doc_ids == ["FAKE-9"]
    assert rec.abstained is False
    assert rec.status == "ok"

    # Abstain on empty retrieval
    install_fake_rag(app, store=EmptyVectorStore())
    client.post("/chat/stream", json={"message": "Unbekannt"})
    assert len(audit.records) == 2
    assert audit.records[1].abstained is True
    assert audit.records[1].status == "ok"


def test_agent_stream_emits_audit_record_on_recursion_limit(monkeypatch):
    monkeypatch.setattr(main_module, "AGENT_RECURSION_LIMIT", 4)
    audit = FakeAuditLogger()
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "x"}, call_id=f"c{i}")
            for i in range(30)
        ]
    )
    app = create_app()
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_audit_logger] = lambda: audit
    install_fake_rag(app)

    TestClient(app).post("/agent/stream", json={"message": "Loop"})

    assert len(audit.records) == 1
    assert audit.records[0].status == "recursion_limit"


def test_chat_stream_and_agent_stream_record_token_usage_in_audit():
    class MeteredLLM:
        async def chat(self, messages):
            return ""

        async def chat_stream(self, messages):
            yield StreamDelta(event="message", text="Antwort [DOC-1].")
            yield StreamDelta(event="usage", input_tokens=110, output_tokens=22)

    audit = FakeAuditLogger()
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: MeteredLLM()
    app.dependency_overrides[get_audit_logger] = lambda: audit
    install_fake_rag(app)
    client = TestClient(app)

    res_rag = client.post("/chat/stream", json={"message": "Frage"})
    assert res_rag.status_code == 200
    assert audit.records[-1].input_tokens == 110
    assert audit.records[-1].output_tokens == 22

    model = FakeToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_documents", "args": {"query": "x"}, "id": "c1"}
                ],
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 15,
                    "total_tokens": 115,
                },
            ),
            AIMessage(
                content="Ergebnis [DOC-1].",
                usage_metadata={
                    "input_tokens": 250,
                    "output_tokens": 35,
                    "total_tokens": 285,
                },
            ),
        ]
    )
    app.dependency_overrides[get_chat_model] = lambda: model

    res_agent = client.post("/agent/stream", json={"message": "Frage"})
    assert res_agent.status_code == 200
    assert audit.records[-1].mode == "agent"
    assert audit.records[-1].input_tokens == 350
    assert audit.records[-1].output_tokens == 50
