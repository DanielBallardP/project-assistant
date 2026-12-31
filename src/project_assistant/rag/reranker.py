from typing import Protocol

from project_assistant.rag.store import Hit


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]: ...


class NoOpReranker:
    """Default reranker that preserves the original retrieval order."""

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        return hits[:top_k]
