import inspect

from project_assistant.llm import EmbeddingClient
from project_assistant.rag.reranker import NoOpReranker, Reranker
from project_assistant.rag.store import Hit, SearchMode, VectorStoreProtocol

ROLE_CLEARANCE = {
    "mitarbeiter": ["intern"],
    "projektleitung": ["intern", "vertraulich"],
}


async def retrieve(
    query: str,
    *,
    embeddings: EmbeddingClient,
    store: VectorStoreProtocol,
    role: str,
    k: int = 4,
    include_superseded: bool = False,
    search_mode: SearchMode = "hybrid",
    reranker: Reranker | None = None,
) -> list[Hit]:
    if role not in ROLE_CLEARANCE:
        raise ValueError(f"Unknown role: {role}")

    conditions = [{"vertraulichkeit": {"$in": ROLE_CLEARANCE[role]}}]
    if not include_superseded:
        conditions.append({"is_current": True})

    where_filter = {"$and": conditions} if len(conditions) > 1 else conditions[0]
    query_vector = await embeddings.embed_query(query)
    params = inspect.signature(store.query).parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    query_kwargs: dict[str, object] = {}
    if accepts_var_kw or "query_text" in params:
        query_kwargs["query_text"] = query
    if accepts_var_kw or "search_mode" in params:
        query_kwargs["search_mode"] = search_mode
    hits = store.query(
        embedding=query_vector,
        k=k,
        where=where_filter,
        **query_kwargs,
    )
    active_reranker = reranker if reranker is not None else NoOpReranker()
    return active_reranker.rerank(query, hits, top_k=k)
