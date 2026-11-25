"""Application settings and model profiles."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

OutputMode = Literal["tool", "native", "prompted"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
WandbMode = Literal["online", "offline", "disabled"]
SearchMode = Literal["bm25", "bm25_pl", "dense", "hybrid", "hybrid_pl"]
AssistantMode = Literal["e1", "e2", "e3"]
RerankMode = Literal["none", "llm"]


class ModelProfile(BaseModel):
    """A named LLM served by an OpenAI-compatible endpoint."""

    model_config = ConfigDict(frozen=True)

    model: str
    context_window: int = 16384
    output_mode: OutputMode = "prompted"
    reasoning_effort: ReasoningEffort | None = None
    base_url: str | None = None
    vision: bool = False


MODEL_PROFILES: dict[str, ModelProfile] = {
    "bielik-q4": ModelProfile(model="SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M"),
    "bielik-q8": ModelProfile(model="SpeakLeash/bielik-11b-v3.0-instruct:Q8_0"),
    "qwen-9b-q8": ModelProfile(model="qwen3.5:9b-q8_0", reasoning_effort="none", vision=True),
    "qwen-9b-q4": ModelProfile(model="qwen3.5:9b-q4_K_M", reasoning_effort="none", vision=True),
}


class _EnvSettings(BaseSettings):
    """Base class reading values from the environment and an optional `.env` file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class LLMSettings(_EnvSettings):
    """Inference endpoint and generation parameters."""

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    profile: str = "bielik-q4"
    base_url: str = "http://localhost:11434/v1"
    api_key: SecretStr = SecretStr("ollama")
    temperature: float = 0.0
    seed: int = 42
    timeout_s: float = 300.0
    output_retries: int = 2


class QdrantSettings(_EnvSettings):
    """Vector store connection."""

    model_config = SettingsConfigDict(env_prefix="QDRANT_", env_file=".env", extra="ignore")

    url: str = "http://localhost:6333"
    collection: str = "chunks_recursive"
    top_k: int = 5
    search: SearchMode = "bm25"
    embed_model: str = "bge-m3"
    sign_filter: bool = False


class WandbSettings(_EnvSettings):
    """Experiment tracking destination."""

    model_config = SettingsConfigDict(env_prefix="WANDB_", env_file=".env", extra="ignore")

    entity: str = "IDM-26Z"
    project: str = "traffic-law-assistant"
    mode: WandbMode = "online"
    trace_url: str = "https://trace.wandb.ai/otel/v1/traces"


class BenchmarkSettings(_EnvSettings):
    """Benchmark inputs and outputs."""

    model_config = SettingsConfigDict(env_prefix="BENCHMARK_", env_file=".env", extra="ignore")

    golden_path: Path = Path("benchmark/golden_v1.jsonl")
    results_dir: Path = Path("benchmark/results")


class PromptSettings(_EnvSettings):
    """Prompt selection; an empty version means the latest registered one."""

    model_config = SettingsConfigDict(env_prefix="PROMPT_", env_file=".env", extra="ignore")

    version: str | None = None


class AssistantSettings(_EnvSettings):
    """Which assistant answers: e1 the model alone, e2 with retrieval, e3 with retrieval and tariff tools."""

    model_config = SettingsConfigDict(env_prefix="ASSISTANT_", env_file=".env", extra="ignore")

    mode: AssistantMode = "e3"
    sign_tool: bool = False
    guards: bool = False


class RagSettings(_EnvSettings):
    """Optional retrieval steps that ask the LLM: rewriting the question into legal language and reranking."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    query_rewrite: bool = False
    rerank: RerankMode = "none"
    rerank_candidates: int = 30


class Settings(BaseModel):
    """All application settings."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    wandb: WandbSettings = Field(default_factory=WandbSettings)
    benchmark: BenchmarkSettings = Field(default_factory=BenchmarkSettings)
    prompt: PromptSettings = Field(default_factory=PromptSettings)
    assistant: AssistantSettings = Field(default_factory=AssistantSettings)
    rag: RagSettings = Field(default_factory=RagSettings)

    def profile(self, name: str | None = None) -> ModelProfile:
        """Return a model profile, defaulting to `LLM_PROFILE`."""
        key = name or self.llm.profile
        if key not in MODEL_PROFILES:
            raise ValueError(f"Unknown model profile {key!r}. Available: {', '.join(MODEL_PROFILES)}")
        return MODEL_PROFILES[key]

    def base_url(self, profile: ModelProfile) -> str:
        """Return the endpoint serving a profile."""
        return profile.base_url or self.llm.base_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide settings."""
    return Settings()
