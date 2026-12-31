import re
import uuid
import zlib
from collections import Counter
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import chromadb
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from project_assistant.rag.models import Chunk

if TYPE_CHECKING:
    from project_assistant.config import Settings

SearchMode = Literal["dense", "hybrid"]

_TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+(?:[.\-][a-zA-ZäöüÄÖÜß0-9]+)*")
_META_POINT_ID = str(
    uuid.uuid5(uuid.NAMESPACE_DNS, "project-assistant.collection-meta")
)


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    metadata: dict


@runtime_checkable
class VectorStoreProtocol(Protocol):
    def reset(self) -> None: ...

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    def query(
        self,
        embedding: list[float],
        k: int,
        where: dict | None,
        *,
        query_text: str | None = None,
        search_mode: SearchMode = "hybrid",
    ) -> list[Hit]: ...

    def count(self) -> int: ...


def _tokenize(text: str) -> list[str]:
    """Deterministic tokenizer that preserves industrial identifiers (e.g. F-12, 1.4571)."""
    return _TOKEN_RE.findall(text.lower())


def _sparse_vector(text: str, k1: float = 1.2) -> models.SparseVector:
    """Compute a lightweight deterministic BM25-like sparse vector from text."""
    tokens = _tokenize(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    weights: dict[int, float] = {}
    for token, tf in counts.items():
        idx = zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF
        # BM25 term-frequency saturation (b=0 since we don't store global avgdl)
        weight = (tf * (k1 + 1.0)) / (tf + k1)
        weights[idx] = weights.get(idx, 0.0) + weight

    sorted_items = sorted(weights.items())
    return models.SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[val for _, val in sorted_items],
    )


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"project-assistant:{chunk_id}"))


def _translate_where_to_qdrant(where: dict | None) -> models.Filter | None:
    """Translate Chroma-style where filter dict into a Qdrant Filter."""
    if not where:
        return None

    must: list[models.Condition] = []
    if "$and" in where:
        for sub in where["$and"]:
            sub_filter = _translate_where_to_qdrant(sub)
            if sub_filter and sub_filter.must:
                must.extend(sub_filter.must)
        return models.Filter(must=must) if must else None

    for key, value in where.items():
        if isinstance(value, dict) and "$in" in value:
            must.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchAny(any=list(value["$in"])),
                )
            )
        else:
            must.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchValue(value=value),
                )
            )
    return models.Filter(must=must) if must else None


class ChromaVectorStore:
    def __init__(self, path: str, collection: str, embedding_model: str) -> None:
        self._client = chromadb.PersistentClient(path=path)
        self._collection_metadata = {
            "hnsw:space": "cosine",
            "embedding_model": embedding_model,
        }
        self._col = self._client.get_or_create_collection(
            collection,
            metadata=self._collection_metadata.copy(),
        )
        stored_model = (self._col.metadata or {}).get("embedding_model")
        if stored_model != embedding_model:
            raise ValueError(
                f"Collection {collection!r} uses embedding model "
                f"{stored_model!r}, but {embedding_model!r} is configured. "
                "Rebuild the collection with --reset."
            )

    def reset(self) -> None:
        collection_name = self._col.name
        self._client.delete_collection(collection_name)
        self._col = self._client.create_collection(
            collection_name,
            metadata=self._collection_metadata.copy(),
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("The number of chunks must match the number of embeddings")
        if not chunks:
            return

        self._col.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def query(
        self,
        embedding: list[float],
        k: int,
        where: dict | None,
        *,
        query_text: str | None = None,
        search_mode: SearchMode = "hybrid",
    ) -> list[Hit]:
        del query_text, search_mode  # Chroma uses dense search only
        if k < 1:
            raise ValueError("k must be greater than zero")

        results = self._col.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        if not results["ids"]:
            raise RuntimeError("Chroma query returned no result groups")

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        hits: list[Hit] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            if text is None or metadata is None:
                raise RuntimeError(
                    f"Chroma query omitted document content for chunk {chunk_id!r}"
                )

            doc_id = metadata.get("doc_id")
            title = metadata.get("title")
            if not isinstance(doc_id, str) or not isinstance(title, str):
                raise TypeError(
                    f"Chroma metadata is missing doc_id or title for chunk {chunk_id!r}"
                )

            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    score=1 - distance,
                    metadata=metadata,
                )
            )
        return hits

    def count(self) -> int:
        return self._col.count()


# Backward-compatible alias
VectorStore = ChromaVectorStore


class QdrantVectorStore:
    def __init__(
        self,
        collection: str,
        embedding_model: str,
        *,
        path: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._collection = collection
        self._meta_collection = f"{collection}__meta"
        self._embedding_model = embedding_model

        if url:
            self._client = QdrantClient(url=url, api_key=api_key or None)
        elif path == ":memory:" or path is None:
            self._client = QdrantClient(location=":memory:")
        else:
            self._client = QdrantClient(path=path)

        stored_model = self._get_stored_embedding_model()
        if stored_model is not None and stored_model != embedding_model:
            raise ValueError(
                f"Collection {collection!r} uses embedding model "
                f"{stored_model!r}, but {embedding_model!r} is configured. "
                "Rebuild the collection with --reset."
            )

    def _collection_exists(self, name: str) -> bool:
        return self._client.collection_exists(name)

    def _get_stored_embedding_model(self) -> str | None:
        if not self._collection_exists(self._meta_collection):
            return None
        points = self._client.retrieve(
            collection_name=self._meta_collection,
            ids=[_META_POINT_ID],
            with_payload=True,
        )
        if not points or not points[0].payload:
            return None
        model = points[0].payload.get("embedding_model")
        return model if isinstance(model, str) else None

    def _ensure_collections(self, vector_size: int) -> None:
        if not self._collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(),
                },
            )
        if not self._collection_exists(self._meta_collection):
            self._client.create_collection(
                collection_name=self._meta_collection,
                vectors_config=models.VectorParams(
                    size=1,
                    distance=models.Distance.COSINE,
                ),
            )
            self._client.upsert(
                collection_name=self._meta_collection,
                points=[
                    models.PointStruct(
                        id=_META_POINT_ID,
                        vector=[0.0],
                        payload={"embedding_model": self._embedding_model},
                    )
                ],
            )

    def reset(self) -> None:
        if self._collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        if self._collection_exists(self._meta_collection):
            self._client.delete_collection(self._meta_collection)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("The number of chunks must match the number of embeddings")
        if not chunks:
            return

        self._ensure_collections(vector_size=len(embeddings[0]))

        points = [
            models.PointStruct(
                id=_chunk_point_id(chunk.chunk_id),
                vector={
                    "dense": embedding,
                    "sparse": _sparse_vector(chunk.text),
                },
                payload={
                    **chunk.metadata,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                },
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def query(
        self,
        embedding: list[float],
        k: int,
        where: dict | None,
        *,
        query_text: str | None = None,
        search_mode: SearchMode = "hybrid",
    ) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be greater than zero")
        if not self._collection_exists(self._collection):
            return []

        qfilter = _translate_where_to_qdrant(where)
        if search_mode == "hybrid" and query_text:
            prefetch_limit = max(k * 2, 10)
            response = self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    models.Prefetch(
                        query=embedding,
                        using="dense",
                        filter=qfilter,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=_sparse_vector(query_text),
                        using="sparse",
                        filter=qfilter,
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        else:
            response = self._client.query_points(
                collection_name=self._collection,
                query=embedding,
                using="dense",
                query_filter=qfilter,
                limit=k,
                with_payload=True,
            )

        hits: list[Hit] = []
        for point in response.points:
            payload = dict(point.payload or {})
            chunk_id = payload.pop("chunk_id", str(point.id))
            text = payload.pop("text", "")
            doc_id = payload.get("doc_id")
            title = payload.get("title")
            if not isinstance(doc_id, str) or not isinstance(title, str):
                raise TypeError(
                    f"Qdrant payload is missing doc_id or title for chunk {chunk_id!r}"
                )
            hits.append(
                Hit(
                    chunk_id=str(chunk_id),
                    doc_id=doc_id,
                    title=title,
                    text=str(text),
                    score=float(point.score),
                    metadata=payload,
                )
            )
        return hits

    def count(self) -> int:
        if not self._collection_exists(self._collection):
            return 0
        return self._client.count(collection_name=self._collection, exact=True).count


def build_vector_store(settings: "Settings") -> VectorStoreProtocol:
    """Instantiate the configured vector store backend."""
    if settings.vector_store == "qdrant":
        return QdrantVectorStore(
            collection=settings.collection_name,
            embedding_model=settings.embedding_model,
            path=settings.qdrant_path,
            url=settings.qdrant_url or None,
            api_key=settings.qdrant_api_key or None,
        )
    return ChromaVectorStore(
        path=settings.chroma_path,
        collection=settings.collection_name,
        embedding_model=settings.embedding_model,
    )
