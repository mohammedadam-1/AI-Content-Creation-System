"""Tavily web search tool wrapper and LiteLLM tool schema."""

from __future__ import annotations

import json
import os
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError
from tavily import TavilyClient


class TavilySearchClientProtocol(Protocol):
    """Minimal protocol matching `tavily.TavilyClient.search` for easy testing/mocking."""

    def search(self, **kwargs: Any) -> dict[str, Any]:
        ...


class TavilySearchInput(BaseModel):
    """Validated input arguments for the `tavily_search` tool."""

    query: str = Field(..., min_length=1, description="Focused web search query.")
    search_depth: Literal["basic", "advanced"] | None = Field(
        default=None,
        description="Use 'advanced' for deeper multi-snippet research or 'basic' for speed.",
    )
    topic: Literal["general", "news", "finance"] | None = Field(
        default=None,
        description="Search vertical: 'general', 'news', or 'finance'.",
    )
    max_results: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum number of search results to return (1-20).",
    )
    time_range: Literal["day", "week", "month", "year"] | None = Field(
        default=None,
        description="Optional recency filter ('day', 'week', 'month', 'year').",
    )
    include_domains: list[str] | None = Field(
        default=None,
        description="Optional list of domains to restrict or prioritize.",
    )
    exclude_domains: list[str] | None = Field(
        default=None,
        description="Optional list of domains to exclude from results.",
    )


class TavilySearchTool:
    """Wraps `TavilyClient` as a LiteLLM-compatible function tool."""

    name: str = "tavily_search"

    def __init__(
        self,
        api_key: str | None = None,
        client: TavilySearchClientProtocol | None = None,
        default_search_depth: Literal["basic", "advanced"] = "basic",
        default_topic: Literal["general", "news", "finance"] = "general",
        default_max_results: int = 5,
        max_snippet_chars: int | None = 600,
    ) -> None:
        self._api_key = api_key
        self._client = client
        self.default_search_depth = default_search_depth
        self.default_topic = default_topic
        self.default_max_results = default_max_results
        self.max_snippet_chars = max_snippet_chars

    @property
    def client(self) -> TavilySearchClientProtocol:
        """Lazily create the TavilyClient when first needed."""
        if self._client is None:
            resolved_key = self._api_key or os.getenv("TAVILY_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "TAVILY_API_KEY is not set. Set TAVILY_API_KEY in your environment "
                    "or pass tavily_api_key to AgentConfig."
                )
            self._client = TavilyClient(api_key=resolved_key)
        return self._client

    def to_litellm_tool_schema(self) -> dict[str, Any]:
        """Return an OpenAI/LiteLLM-compatible tool definition for Tavily search."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Search the live web using Tavily for up-to-date information, "
                    "facts, articles, documentation, and news on any topic."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise, specific web search query.",
                        },
                        "search_depth": {
                            "type": "string",
                            "enum": ["basic", "advanced"],
                            "description": (
                                "Search depth: 'basic' for fast lookups, "
                                "'advanced' for deeper, more detailed snippets."
                            ),
                        },
                        "topic": {
                            "type": "string",
                            "enum": ["general", "news", "finance"],
                            "description": "Search vertical: 'general', 'news', or 'finance'.",
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Maximum number of results to return (1-20).",
                        },
                        "time_range": {
                            "type": "string",
                            "enum": ["day", "week", "month", "year"],
                            "description": "Optional recency filter.",
                        },
                        "include_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional domains to restrict search results to.",
                        },
                        "exclude_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional domains to omit from search results.",
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def execute(self, raw_arguments: str | dict[str, Any]) -> dict[str, Any]:
        """Validate tool call arguments, invoke Tavily, and normalize the payload."""
        try:
            if isinstance(raw_arguments, str):
                parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
            else:
                parsed = raw_arguments
            args = TavilySearchInput.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            return {
                "ok": False,
                "error": f"Invalid arguments for tavily_search: {exc}",
            }

        search_kwargs: dict[str, Any] = {
            "query": args.query,
            "search_depth": args.search_depth or self.default_search_depth,
            "topic": args.topic or self.default_topic,
            "max_results": args.max_results or self.default_max_results,
            "include_answer": False,
        }
        if args.time_range is not None:
            search_kwargs["time_range"] = args.time_range
        if args.include_domains:
            search_kwargs["include_domains"] = args.include_domains
        if args.exclude_domains:
            search_kwargs["exclude_domains"] = args.exclude_domains

        try:
            raw_response = self.client.search(**search_kwargs)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return {
                "ok": False,
                "query": args.query,
                "error": f"Tavily search failed: {exc}",
            }

        normalized_results = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": self._truncate_snippet(item.get("content", "")),
                "published_date": item.get("published_date"),
                "relevance_score": item.get("score"),
            }
            for item in raw_response.get("results", [])
        ]

        return {
            "ok": True,
            "query": raw_response.get("query", args.query),
            "results": normalized_results,
        }

    def _truncate_snippet(self, text: str) -> str:
        """Bound individual Tavily result snippets to keep LLM input compact."""
        if self.max_snippet_chars is None or len(text) <= self.max_snippet_chars:
            return text
        if self.max_snippet_chars <= 3:
            return text[: self.max_snippet_chars]
        return text[: self.max_snippet_chars - 3].rstrip() + "..."
