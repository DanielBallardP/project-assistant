"""Container / server entrypoint: bootstrap SQLite & ChromaDB if needed, then start FastApi.

Usage:
    uv run python scripts/start.py
"""

import os
import subprocess
import sys
from pathlib import Path

import uvicorn

from project_assistant.config import get_settings
from project_assistant.rag.store import build_vector_store

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "project.db"


def _needs_ingest() -> bool:
    settings = get_settings()
    if settings.vector_store == "chroma" and not Path(settings.chroma_path).exists():
        return True
    if (
        settings.vector_store == "qdrant"
        and not settings.qdrant_url
        and not Path(settings.qdrant_path).exists()
    ):
        return True
    try:
        store = build_vector_store(settings)
    except ValueError:
        # Configured embedding model changed since the index was built.
        return True
    try:
        return store.count() == 0
    finally:
        close_fn = getattr(store, "close", None)
        if callable(close_fn):
            close_fn()


def bootstrap() -> None:
    if not DB_PATH.exists():
        print("Bootstrapping SQLite database (data/project.db) ...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_db.py")],
            check=True,
        )

    if _needs_ingest():
        settings = get_settings()
        print(
            f"Bootstrapping {settings.vector_store} index from data/docs ...",
            flush=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "ingest.py"), "--reset"],
            check=True,
        )


def main() -> None:
    bootstrap()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    print(f"Starting Project Assistant on {host}:{port}", flush=True)
    uvicorn.run("project_assistant.main:app", host=host, port=port)


if __name__ == "__main__":
    main()
