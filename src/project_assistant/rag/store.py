import hashlib
import re
import uuid
from collections import Counter
from typing import Literal, Protocol

import chromadb
from pydantic import BaseModel

from project_assistant.config import Settings
from project_assistant.rag.models import Chunk

SearchMode = Literal["dense", "hybrid"]

_TOKEN_RE = re.compile(r"[a-zA-Z0-9äöüÄÖÜß]+(?:[._-][a-zA-Z0-9äöüÄÖÜß]+)*")
_SPLIT_RE = re.compile(r"[._-]+")
_BM25_K1 = 1.5
_META_POINT_ID = 0


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    metadata: dict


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
    """Deterministic offline tokenizer preserving exact industrial identifiers."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        tokens.append(match)
        if any(sep in match for sep in (".", "-", "_")):
            for part in _SPLIT_RE.split(match):
                if part:
                    tokens.append(part)
    return tokens


def _compute_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Compute a deterministic BM25-style sparse vector (indices, values)."""
    counts = Counter(_tokenize(text))
    if not counts:
        return [], []

    index_weights: dict[int, float] = {}
    for token, tf in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "big") & 0x7FFFFFFF
        weight = (tf * (_BM25_K1 + 1.0)) / (tf + _BM25_K1)
        index_weights[idx] = index_weights.get(idx, 0.0) + weight

    sorted_items = sorted(index_weights.items())
    return [i for i, _ in sorted_items], [w for _, w in sorted_items]


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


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


VectorStore = ChromaVectorStore


def _to_qdrant_filter(where: dict | None):
    if not where:
        return None
    from qdrant_client import models

    must: list[models.FieldCondition] = []

    def _collect(cond: dict) -> None:
        if "$and" in cond:
            for sub in cond["$and"]:
                _collect(sub)
            return
        for key, value in cond.items():
            if isinstance(value, dict) and "$in" in value:
                must.append(
                    models.FieldCondition(
                        key=key, match=models.MatchAny(any=value["$in"])
                    )
                )
            else:
                must.append(
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                )

    _collect(where)
    return models.Filter(must=must) if must else None


class QdrantVectorStore:
    def __init__(
        self,
        path: str | None = None,
        collection: str = "docs",
        embedding_model: str = "",
        *,
        url: str | None = None,
        api_key: str | None = None,
        reset_on_init: bool = False,
    ) -> None:
        from qdrant_client import QdrantClient

        if url:
            self._client = QdrantClient(url=url, api_key=api_key or None)
        elif not path or path == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            self._client = QdrantClient(path=path)

        self._collection = collection
        self._meta_collection = f"{collection}__meta"
        self._embedding_model = embedding_model
        try:
            if reset_on_init:
                self.reset()
            else:
                self._ensure_meta()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close the underlying Qdrant client and release any local file locks."""
        self._client.close()

    def _ensure_meta(self) -> None:
        from qdrant_client import models

        if self._client.collection_exists(self._meta_collection):
            points = self._client.retrieve(
                collection_name=self._meta_collection,
                ids=[_META_POINT_ID],
                with_payload=True,
            )
            if points:
                stored_model = (points[0].payload or {}).get("embedding_model")
                if stored_model != self._embedding_model:
                    raise ValueError(
                        f"Collection {self._collection!r} uses embedding model "
                        f"{stored_model!r}, but {self._embedding_model!r} is configured. "
                        "Rebuild the collection with --reset."
                    )
                return
        else:
            self._client.create_collection(
                collection_name=self._meta_collection,
                vectors_config=models.VectorParams(
                    size=1, distance=models.Distance.COSINE
                ),
            )

        self._client.upsert(
            collection_name=self._meta_collection,
            points=[
                models.PointStruct(
                    id=_META_POINT_ID,
                    vector=[1.0],
                    payload={"embedding_model": self._embedding_model},
                )
            ],
        )

    def _ensure_collection(self, dim: int) -> None:
        from qdrant_client import models

        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={"sparse": models.SparseVectorParams()},
            )

    def reset(self) -> None:
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        if self._client.collection_exists(self._meta_collection):
            self._client.delete_collection(self._meta_collection)
        self._ensure_meta()

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        from qdrant_client import models

        if len(chunks) != len(embeddings):
            raise ValueError("The number of chunks must match the number of embeddings")
        if not chunks:
            return

        self._ensure_collection(len(embeddings[0]))
        points: list[models.PointStruct] = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            indices, values = _compute_sparse_vector(chunk.text)
            payload = {
                **chunk.metadata,
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
            }
            points.append(
                models.PointStruct(
                    id=_point_id(chunk.chunk_id),
                    vector={
                        "dense": embedding,
                        "sparse": models.SparseVector(indices=indices, values=values),
                    },
                    payload=payload,
                )
            )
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
        from qdrant_client import models

        if k < 1:
            raise ValueError("k must be greater than zero")
        if not self._client.collection_exists(self._collection):
            return []

        query_filter = _to_qdrant_filter(where)
        if search_mode == "hybrid" and query_text:
            indices, values = _compute_sparse_vector(query_text)
            prefetch_limit = max(k * 4, 20)
            response = self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    models.Prefetch(
                        query=embedding,
                        using="dense",
                        filter=query_filter,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(indices=indices, values=values),
                        using="sparse",
                        filter=query_filter,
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
                query_filter=query_filter,
                limit=k,
                with_payload=True,
            )

        hits: list[Hit] = []
        for point in response.points:
            payload = dict(point.payload or {})
            chunk_id = str(payload.pop("chunk_id", point.id))
            text = payload.pop("text", "")
            doc_id = payload.get("doc_id")
            title = payload.get("title")
            if not isinstance(doc_id, str) or not isinstance(title, str):
                raise TypeError(
                    f"Qdrant payload is missing doc_id or title for chunk {chunk_id!r}"
                )
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    title=title,
                    text=str(text),
                    score=float(point.score),
                    metadata=payload,
                )
            )
        return hits

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return self._client.count(collection_name=self._collection, exact=True).count


def build_vector_store(
    settings: Settings,
    *,
    reset: bool = False,
) -> VectorStoreProtocol:
    if settings.vector_store == "qdrant":
        return QdrantVectorStore(
            path=settings.qdrant_path if not settings.qdrant_url else None,
            url=settings.qdrant_url or None,
            api_key=settings.qdrant_api_key or None,
            collection=settings.collection_name,
            embedding_model=settings.embedding_model,
            reset_on_init=reset,
        )
    store = ChromaVectorStore(
        settings.chroma_path,
        settings.collection_name,
        settings.embedding_model,
    )
    if reset:
        store.reset()
    return store
