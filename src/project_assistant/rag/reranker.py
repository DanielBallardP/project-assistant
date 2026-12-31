from typing import Protocol, runtime_checkable

from project_assistant.rag.store import Hit


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...


class NoOpReranker:
    """Default reranker that preserves the original hit ordering."""

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        del query
        return hits[:k]
