import pytest

from project_assistant.rag.models import Chunk
from project_assistant.rag.store import QdrantVectorStore


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    *,
    vertraulichkeit: str = "intern",
    is_current: bool = True,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        heading="Test",
        text=text,
        metadata={
            "doc_id": doc_id,
            "title": f"Doc {doc_id}",
            "vertraulichkeit": vertraulichkeit,
            "is_current": is_current,
        },
    )


def test_qdrant_upsert_count_and_reset() -> None:
    store = QdrantVectorStore(":memory:", collection="test_docs", embedding_model="m1")
    assert store.count() == 0

    chunks = [
        _make_chunk("c1", "PP-2041-A", "Flanschverbindung F-12 wurde nachgezogen."),
        _make_chunk("c2", "WPS-021", "Schweißzusatz G3Si1 für Stahl P235GH."),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    store.upsert(chunks, embeddings)
    assert store.count() == 2

    store.reset()
    assert store.count() == 0


def test_qdrant_hybrid_rrf_ranks_exact_identifier_first() -> None:
    store = QdrantVectorStore(
        ":memory:", collection="test_hybrid", embedding_model="m1"
    )
    chunks = [
        _make_chunk("c1", "OTHER", "Allgemeine Hinweise zur Prüfung von Leitungen."),
        _make_chunk("c2", "PP-2041-A", "Die Flanschverbindung F-12 wurde nachgezogen."),
        _make_chunk("c3", "WPS-021", "Schweißzusatz G3Si1 für Werkstoff P235GH."),
    ]
    # Intentionally make dense vectors point identically so lexical/sparse RRF breaks the tie.
    embeddings = [[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.1, 0.1, 0.9]]
    store.upsert(chunks, embeddings)

    dense_hits = store.query(
        embedding=[1.0, 0.0, 0.0],
        k=3,
        where=None,
        query_text="F-12",
        search_mode="dense",
    )
    assert dense_hits[0].doc_id == "OTHER"

    hybrid_hits = store.query(
        embedding=[1.0, 0.0, 0.0],
        k=3,
        where=None,
        query_text="F-12",
        search_mode="hybrid",
    )
    assert hybrid_hits[0].doc_id == "PP-2041-A"


def test_qdrant_rbac_and_is_current_filters() -> None:
    store = QdrantVectorStore(
        ":memory:", collection="test_filter", embedding_model="m1"
    )
    chunks = [
        _make_chunk(
            "c1",
            "LB-2026",
            "Vertrauliche Lieferantenbewertung Rohrwerk Steyrtal GmbH 3,2.",
            vertraulichkeit="vertraulich",
            is_current=True,
        ),
        _make_chunk(
            "c2",
            "WPS-014-A",
            "Alte Revision Edelstahl 1.4571 Zwischenlagentemperatur 200 °C.",
            vertraulichkeit="intern",
            is_current=False,
        ),
        _make_chunk(
            "c3",
            "WPS-014-B",
            "Aktuelle Revision Edelstahl 1.4571 Zwischenlagentemperatur 150 °C.",
            vertraulichkeit="intern",
            is_current=True,
        ),
    ]
    embeddings = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    store.upsert(chunks, embeddings)

    where = {
        "$and": [
            {"vertraulichkeit": {"$in": ["intern"]}},
            {"is_current": True},
        ]
    }
    hits = store.query(
        embedding=[1.0, 0.0],
        k=5,
        where=where,
        query_text="1.4571",
        search_mode="hybrid",
    )
    assert [h.doc_id for h in hits] == ["WPS-014-B"]


def test_qdrant_embedding_model_mismatch_raises(tmp_path) -> None:
    path = str(tmp_path / "qdrant")
    store = QdrantVectorStore(
        path=path, collection="mismatch", embedding_model="model-a"
    )
    del store

    with pytest.raises(ValueError, match="embedding model"):
        QdrantVectorStore(path=path, collection="mismatch", embedding_model="model-b")
