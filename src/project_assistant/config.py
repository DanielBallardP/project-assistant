from datetime import date
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="PA_",
        extra="ignore",
    )

    app_name: str = "Project Assistant"

    # LLM settings
    llm_provider: Literal["openai_compatible", "gemini"] = "openai_compatible"
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "google/gemma-4-12b-qat"
    reasoning_level: str = "high"

    # Embedding settings
    embedding_base_url: str = ""  # defaults to llm_base_url
    embedding_api_key: str = ""  # defaults to llm_api_key
    embedding_model: str = "text-embedding-bge-m3"
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""

    # RAG settings
    vector_store: Literal["chroma", "qdrant"] = "chroma"
    chroma_path: str = "data/chroma"
    qdrant_path: str = "data/qdrant"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    search_mode: Literal["dense", "hybrid"] = "hybrid"
    collection_name: str = "docs"

    # Chunking strategy settings
    chunk_min_chars: int = 250
    chunk_max_chars: int = 900

    # Auth settings
    auth_mode: Literal["demo", "entra"] = "demo"
    enable_mock_oidc: bool = (
        False  # mounts /mock-oidc inside FastAPI (single-port demo only)
    )
    entra_tenant_id: str = ""
    entra_client_id: str = ""
    entra_audience: str = ""  # defaults to entra_client_id (v2.0 token aud)
    entra_api_scope: str = ""  # defaults to api://<entra_client_id>/access_as_user
    entra_issuer: str = ""  # optional override (e.g. for scripts/mock_oidc.py)
    entra_jwks_uri: str = ""  # optional override (e.g. for scripts/mock_oidc.py)
    entra_dev_token_url: str = (
        ""  # optional local mock_oidc.py token endpoint for UI switcher
    )
    rate_limit_per_minute: int = Field(default=0, ge=0)
    enable_raw_chat: bool = False  # /chat bypasses RAG/RBAC; disabled unless explicitly enabled
    audit_log_path: str = ""  # optional JSONL audit log file (structured logger always active)
    reference_date: date | None = None  # defaults to date.today() when unset
    domain_context_path: str = ""  # optional override for data/domain_context.yaml

    @model_validator(mode="after")
    def validate_auth_settings(self) -> "Settings":
        if self.enable_mock_oidc and self.auth_mode != "entra":
            raise ValueError("PA_ENABLE_MOCK_OIDC=true requires PA_AUTH_MODE=entra")
        if self.auth_mode == "entra" and not self.enable_mock_oidc:
            if not self.entra_client_id:
                raise ValueError(
                    "PA_ENTRA_CLIENT_ID is required when PA_AUTH_MODE=entra"
                )
            has_overrides = bool(self.entra_issuer and self.entra_jwks_uri)
            if not self.entra_tenant_id and not has_overrides:
                raise ValueError(
                    "Set PA_ENTRA_TENANT_ID (or both PA_ENTRA_ISSUER and "
                    "PA_ENTRA_JWKS_URI) when PA_AUTH_MODE=entra"
                )
        return self

    @property
    def effective_entra_issuer(self) -> str:
        if self.entra_issuer:
            return self.entra_issuer
        if self.enable_mock_oidc:
            return "https://project-assistant.mock-oidc.local"
        return f"https://login.microsoftonline.com/{self.entra_tenant_id}/v2.0"

    @property
    def effective_entra_jwks_uri(self) -> str:
        if self.entra_jwks_uri:
            return self.entra_jwks_uri
        return (
            f"https://login.microsoftonline.com/"
            f"{self.entra_tenant_id}/discovery/v2.0/keys"
        )

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def effective_entra_audience(self) -> str:
        if self.entra_audience:
            return self.entra_audience
        if self.entra_client_id:
            return self.entra_client_id
        return "project-assistant-dev" if self.enable_mock_oidc else ""

    @property
    def effective_reference_date(self) -> date:
        return self.reference_date or date.today()

    @property
    def effective_entra_api_scope(self) -> str:
        if self.entra_api_scope:
            return self.entra_api_scope
        client_id = self.entra_client_id or (
            "project-assistant-dev" if self.enable_mock_oidc else ""
        )
        return f"api://{client_id}/access_as_user" if client_id else ""


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached settings.

    FastAPI calls this dependency function for every request, so caching avoids
    re-reading .env and re-validating the settings on each call.
    Dependency overrides are keyed by this function object, allowing tests to
    replace get_settings with a custom Settings instance.
    """
    return Settings()
