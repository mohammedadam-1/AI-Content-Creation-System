"""Configuration for the LiteLLM + Tavily topic search agent."""

from __future__ import annotations

import os
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_GROQ_MODEL = "groq/llama-3.3-70b-versatile"

RECOMMENDED_GROQ_MODELS: tuple[str, ...] = (
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",

)


class AgentConfig(BaseModel):
    """Runtime configuration for :class:`~search_agent.agent.TopicSearchAgent`."""

    model: str = Field(
        default=DEFAULT_GROQ_MODEL,
        description=(
            "LiteLLM model identifier. Defaults to Groq Cloud "
            "(groq/llama-3.3-70b-versatile), and supports any LiteLLM provider "
            "prefix such as openai/, anthropic/, gemini/, or ollama/."
        ),
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature passed to LiteLLM.",
    )
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum tool-calling iterations before forcing final synthesis.",
    )
    max_research_restarts: int = Field(default=2, ge=1, le=10)
    max_validation_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Number of retries if structured JSON validation fails.",
    )
    search_depth: Literal["basic", "advanced"] = Field(
        default="basic",
        description="Default Tavily search depth when not overridden by the model.",
    )
    search_topic: Literal["general", "news", "finance"] = Field(
        default="general",
        description="Default Tavily search category when not overridden by the model.",
    )
    max_search_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Default maximum number of Tavily results per query.",
    )
    max_snippet_chars: int = Field(
        default=600,
        ge=100,
        description="Maximum characters kept per Tavily search result snippet.",
    )
    max_rate_limit_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Number of automatic retries when an LLM provider raises a rate-limit error.",
    )
    rate_limit_max_wait_seconds: float = Field(
        default=65.0,
        ge=1.0,
        description="Maximum seconds to wait on a single rate-limit retry.",
    )
    strict_structured_output: bool = Field(
        default=True,
        description=(
            "Attempt strict JSON schema mode first when supported by the provider, "
            "falling back automatically to json_object/prompted JSON if unsupported."
        ),
    )
    api_base: str | None = Field(
        default=None,
        description="Optional custom base URL forwarded to LiteLLM (e.g. Ollama or proxy).",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional explicit LLM API key; otherwise LiteLLM reads env vars.",
    )
    tavily_api_key: str | None = Field(
        default=None,
        description="Optional explicit Tavily API key; otherwise reads TAVILY_API_KEY.",
    )
    litellm_extra_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments forwarded directly to litellm.completion().",
    )

    @classmethod
    def from_env(cls, **overrides: Any) -> "AgentConfig":
        """Load configuration from `.env` / environment variables with optional overrides."""
        load_dotenv()
        env_values: dict[str, Any] = {}

        if model := os.getenv("LLM_MODEL"):
            env_values["model"] = model
        if api_base := os.getenv("LLM_API_BASE"):
            env_values["api_base"] = api_base
        if api_key := os.getenv("LLM_API_KEY"):
            env_values["api_key"] = api_key
        if tavily_key := os.getenv("TAVILY_API_KEY"):
            env_values["tavily_api_key"] = tavily_key
        if max_snippet_chars := os.getenv("MAX_SNIPPET_CHARS"):
            env_values["max_snippet_chars"] = int(max_snippet_chars)

        env_values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**env_values)
