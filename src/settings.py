"""Application settings loaded from environment variables.

All configuration flows through this module so that:
- Defaults live in one place
- The 12-factor principle is preserved
- Tests can override values explicitly
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---------------------------------------------------------
    app_env: Literal["local", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: SecretStr = SecretStr("change-me-local-dev-key")

    # --- Postgres ------------------------------------------------------------
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "rag"
    postgres_user: str = "rag"
    postgres_password: SecretStr = SecretStr("rag-local-password")
    database_url: str | None = None

    # --- Redis ---------------------------------------------------------------
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    redis_url: str | None = None

    # --- LLM / embeddings / rerank ------------------------------------------
    anthropic_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    generation_model: str = "anthropic/claude-sonnet-4-5"
    generation_fallback_model: str = "openai/gpt-5"

    voyage_api_key: SecretStr = SecretStr("")
    embedding_model: str = "voyage-3"
    embedding_dimensions: int = 1024
    embedding_fallback_model: str = "openai/text-embedding-3-large"

    cohere_api_key: SecretStr = SecretStr("")
    rerank_model: str = "rerank-v3.5"
    rerank_top_n: int = 10
    use_fake_reranker: bool = False
    use_fake_rewriter: bool = False
    use_fake_synthesizer: bool = False
    synthesis_max_tokens: int = 1024
    synthesis_temperature: float = Field(0.2, ge=0.0, le=2.0)

    # --- Retrieval -----------------------------------------------------------
    retrieval_top_k: int = 40
    rrf_k: int = 60
    hybrid_top_k: int = 20
    retrieval_bm25_top_k: int = 40
    retrieval_vector_top_k: int = 40

    # --- Cache ---------------------------------------------------------------
    answer_cache_enabled: bool = True
    answer_cache_similarity_threshold: float = Field(0.95, ge=0.0, le=1.0)
    answer_cache_ttl_seconds: int = 86_400

    # --- Rate limiting -------------------------------------------------------
    rate_limit_per_minute: int = 60

    # --- Observability -------------------------------------------------------
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "http://langfuse:3000"
    observability_enabled: bool = True
    use_fake_ragas: bool = False
    ragas_scorer_limit: int = 25
    ragas_scorer_lookback_minutes: int = 60

    # --- Ingestion -----------------------------------------------------------
    corpus_name: str = "arxiv-cs.CL"
    corpus_max_docs: int = 500
    corpus_download_dir: str = "/data/corpus"
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    contextual_chunk_enabled: bool = True
    ingestion_concurrency: int = 8
    embedding_batch_size: int = 64
    llm_summary_model: str = "anthropic/claude-haiku-4-5"
    use_fake_embeddings: bool = False
    use_fake_summarizer: bool = False

    # --- Eval ----------------------------------------------------------------
    eval_regression_threshold: float = Field(0.05, ge=0.0, le=1.0)

    # --- Derived -------------------------------------------------------------
    @computed_field  # type: ignore[prop-decorator]
    @property
    def effective_database_url(self) -> str:
        """Use explicit DATABASE_URL when provided, else assemble from parts."""
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+asyncpg://{self.postgres_user}:"
            f"{self.postgres_password.get_secret_value()}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def effective_redis_url(self) -> str:
        if self.redis_url:
            return self.redis_url
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance. Tests should call cache_clear()."""
    return Settings()
