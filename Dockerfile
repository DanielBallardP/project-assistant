FROM python:3.13-slim

# Install uv from the official Astral image for fast, locked builds.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    PA_REFERENCE_DATE=2026-11-20 \
    HOST=0.0.0.0 \
    PORT=7860

# Hugging Face Spaces runs containers as non-root UID 1000.
RUN useradd -m -u 1000 user

WORKDIR /app

# 1. Install third-party dependencies first for optimal Docker layer caching.
COPY --chown=user:user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Copy application code, synthetic data, and bootstrap scripts, then install package.
COPY --chown=user:user src/ ./src/
COPY --chown=user:user data/ ./data/
COPY --chown=user:user scripts/build_db.py scripts/ingest.py scripts/start.py ./scripts/
RUN uv sync --frozen --no-dev && chown -R user:user /app

USER user
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 7860

CMD ["python", "scripts/start.py"]