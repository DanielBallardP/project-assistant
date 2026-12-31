import pytest

from project_assistant.config import Settings
from project_assistant.rag.models import Chunk
from project_assistant.rag.reranker import NoOpReranker, Reranker
from project_assistant.rag.retrieval import retrieve
from project_assistant.rag.store import (
    ChromaVectorStore,
    Hit,
    QdrantVectorStore,
    VectorStoreProtocol,
    build_vector_store,
)


def _chunk(
    chunk_id: str,
    doc_id: str,
    title: str,
    text: str,
    *,
    vertraulichkeit: str = "intern",
    is_current: bool = True,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        heading=title,
        text=text,
        metadata={
            "doc_id": doc_id,
            "title": title,
            "vertraulichkeit": vertraulichkeit,
            "is_current": is_current,
        },
    )


class _FakeEmbeddings:
    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    async def embed_query(self, _text: str) -> list[float]:
        return self._vector


def test_protocol_conformance(tmp_path) -> None:
    chroma = ChromaVectorStore(
        path=str(tmp_path / "chroma"),
        collection="docs",
        embedding_model="test-model",
    )
    qdrant = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    assert isinstance(chroma, VectorStoreProtocol)
    assert isinstance(qdrant, VectorStoreProtocol)


def test_build_vector_store_selects_backend(tmp_path) -> None:
    chroma_settings = Settings(
        vector_store="chroma",
        chroma_path=str(tmp_path / "chroma"),
        collection_name="docs",
        embedding_model="test-model",
    )
    qdrant_settings = Settings(
        vector_store="qdrant",
        qdrant_path=":memory:",
        collection_name="docs",
        embedding_model="test-model",
    )
    assert isinstance(build_vector_store(chroma_settings), ChromaVectorStore)
    assert isinstance(build_vector_store(qdrant_settings), QdrantVectorStore)


def test_qdrant_upsert_count_reset() -> None:
    store = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    assert store.count() == 0

    chunks = [
        _chunk("c1", "PP-2041-A", "Prüfprotokoll A", "Flanschverbindung F-12 geprüft."),
        _chunk("c2", "WPS-021", "WPS-021", "Schweißzusatz G3Si1 für P235GH."),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    store.upsert(chunks, embeddings)
    assert store.count() == 2

    store.reset()
    assert store.count() == 0


def test_qdrant_hybrid_rrf_finds_exact_identifier() -> None:
    store = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    # Give every chunk the same dense vector so only sparse BM25 can disambiguate.
    chunks = [
        _chunk("c1", "DOC-1", "Doc 1", "Allgemeiner Hinweis zur Rohrleitung."),
        _chunk(
            "c2", "PP-2041-A", "Prüfprotokoll A", "Flanschverbindung F-12 nachgezogen."
        ),
        _chunk("c3", "WPS-021", "WPS-021", "Schweißzusatz G3Si1 für P235GH."),
    ]
    same_vec = [0.5, 0.5, 0.5]
    store.upsert(chunks, [same_vec, same_vec, same_vec])

    hits = store.query(
        embedding=same_vec,
        k=1,
        where=None,
        query_text="F-12",
        search_mode="hybrid",
    )
    assert len(hits) == 1
    assert hits[0].doc_id == "PP-2041-A"

    hits_g3 = store.query(
        embedding=same_vec,
        k=1,
        where=None,
        query_text="G3Si1",
        search_mode="hybrid",
    )
    assert len(hits_g3) == 1
    assert hits_g3[0].doc_id == "WPS-021"


def test_qdrant_dense_vs_hybrid_search_mode() -> None:
    store = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    chunks = [
        _chunk("c1", "DOC-DENSE", "Dense Match", "Allgemeiner Text ohne Code."),
        _chunk("c2", "WPS-014-B", "WPS-014", "Edelstahl 1.4571 WIG-Schweißen."),
    ]
    store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0]])

    dense_hits = store.query(
        embedding=[1.0, 0.0],
        k=1,
        where=None,
        query_text="1.4571",
        search_mode="dense",
    )
    assert len(dense_hits) == 1
    assert dense_hits[0].doc_id == "DOC-DENSE"

    hybrid_hits = store.query(
        embedding=[0.5, 0.5],
        k=1,
        where=None,
        query_text="1.4571",
        search_mode="hybrid",
    )
    assert len(hybrid_hits) == 1
    assert hybrid_hits[0].doc_id == "WPS-014-B"


@pytest.mark.parametrize("search_mode", ["dense", "hybrid"])
def test_qdrant_rbac_and_is_current_filters(search_mode: str) -> None:
    store = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    chunks = [
        _chunk(
            "c1",
            "PUB-CUR",
            "Public Current",
            "Werkstoff 1.4571 aktuell intern.",
            vertraulichkeit="intern",
            is_current=True,
        ),
        _chunk(
            "c2",
            "CONF-CUR",
            "Confidential Current",
            "Werkstoff 1.4571 vertraulich.",
            vertraulichkeit="vertraulich",
            is_current=True,
        ),
        _chunk(
            "c3",
            "PUB-OLD",
            "Public Superseded",
            "Werkstoff 1.4571 veraltet.",
            vertraulichkeit="intern",
            is_current=False,
        ),
    ]
    vec = [1.0, 0.0]
    store.upsert(chunks, [vec, vec, vec])

    where = {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern"]}},
            {"is_current": True},
        ]
    }
    hits = store.query(
        embedding=vec,
        k=10,
        where=where,
        query_text="1.4571",
        search_mode=search_mode,  # type: ignore[arg-type]
    )
    assert [h.doc_id for h in hits] == ["PUB-CUR"]


def test_qdrant_embedding_model_mismatch_guard(tmp_path) -> None:
    qdrant_path = str(tmp_path / "qdrant")
    store_a = QdrantVectorStore(
        collection="docs",
        embedding_model="model-a",
        path=qdrant_path,
    )
    store_a.upsert(
        [_chunk("c1", "D1", "Title", "Text")],
        [[1.0, 0.0]],
    )
    # Close client before reopening same local path
    store_a._client.close()

    with pytest.raises(ValueError, match="--reset"):
        QdrantVectorStore(
            collection="docs",
            embedding_model="model-b",
            path=qdrant_path,
        )


@pytest.mark.anyio
async def test_retrieve_with_qdrant_and_custom_reranker() -> None:
    store = QdrantVectorStore(
        collection="docs",
        embedding_model="test-model",
        path=":memory:",
    )
    store.upsert(
        [
            _chunk("c1", "D1", "First", "Allgemein"),
            _chunk("c2", "D2", "Second", "Spezifisch F-12"),
        ],
        [[1.0, 0.0], [0.9, 0.1]],
    )

    class _ReverseReranker:
        def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
            del query
            return list(reversed(hits))[:k]

    assert isinstance(NoOpReranker(), Reranker)
    assert isinstance(_ReverseReranker(), Reranker)

    default_hits = await retrieve(
        "F-12",
        embeddings=_FakeEmbeddings([1.0, 0.0]),  # type: ignore[arg-type]
        store=store,
        role="projektleitung",
        k=2,
        search_mode="hybrid",
    )
    reranked_hits = await retrieve(
        "F-12",
        embeddings=_FakeEmbeddings([1.0, 0.0]),  # type: ignore[arg-type]
        store=store,
        role="projektleitung",
        k=2,
        search_mode="hybrid",
        reranker=_ReverseReranker(),
    )
    assert [h.doc_id for h in reranked_hits] == list(
        reversed([h.doc_id for h in default_hits])
    )
