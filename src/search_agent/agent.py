"""Core AI agent orchestrating LiteLLM (Groq default) and Tavily search with Pydantic outputs."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from search_agent.config import AgentConfig
from search_agent.schemas import SourceReference, TopicSearchReport
from search_agent.tools import TavilySearchTool

T = TypeVar("T", bound=BaseModel)

CompletionFn = Callable[..., Any]

_RESEARCH_SYSTEM_PROMPT = """You are an expert AI research agent with access to the `tavily_search` web search tool.
Your job is to research any topic accurately and thoroughly using live web searches.

Guidelines:
- Always call `tavily_search` before answering so your claims are grounded in retrieved sources.
- Break broad or multi-part topics into focused search queries; run follow-up searches if initial results are incomplete or conflicting.
- For time-sensitive topics or recent events, prefer `topic="news"` or a `time_range` filter.
- Never fabricate URLs, statistics, dates, or citations. Only cite facts and URLs observed in tool outputs.
- Once you have sufficient evidence to answer the topic comprehensively, stop calling tools and summarize your findings."""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class AgentRunResult(Generic[T]):
    """Detailed output containing the validated Pydantic model and execution metadata."""

    output: T
    model: str
    queries_executed: list[str] = field(default_factory=list)
    sources: list[SourceReference] = field(default_factory=list)
    iterations: int = 0


def _make_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON schema compatible with strict schema decoding."""
    strict_schema = copy.deepcopy(schema)

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
            for value in node.values():
                _visit(value)
        elif isinstance(node, list):
            for item in node:
                _visit(item)

    _visit(strict_schema)
    return strict_schema


def _extract_json_text(raw_text: str) -> str:
    """Extract JSON payload from plain text or markdown code fences."""
    stripped = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(stripped)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    """Normalize a LiteLLM response message into an OpenAI-compatible dict."""
    if isinstance(message, dict):
        content = message.get("content") or ""
        raw_tool_calls = message.get("tool_calls") or []
    else:
        content = getattr(message, "content", None) or ""
        raw_tool_calls = getattr(message, "tool_calls", None) or []

    payload: dict[str, Any] = {"role": "assistant", "content": content}
    if raw_tool_calls:
        serialized_calls: list[dict[str, Any]] = []
        for tc in raw_tool_calls:
            if isinstance(tc, dict):
                tc_id = tc.get("id")
                tc_type = tc.get("type", "function")
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", "{}")
            else:
                tc_id = getattr(tc, "id", None)
                tc_type = getattr(tc, "type", "function")
                fn = getattr(tc, "function", None)
                fn_name = getattr(fn, "name", "")
                fn_args = getattr(fn, "arguments", "{}")

            if not isinstance(fn_args, str):
                fn_args = json.dumps(fn_args)

            serialized_calls.append(
                {
                    "id": tc_id,
                    "type": tc_type,
                    "function": {"name": fn_name, "arguments": fn_args},
                }
            )
        payload["tool_calls"] = serialized_calls
    return payload


def _is_response_format_unsupported(exc: Exception) -> bool:
    """Detect provider rejections specific to response_format / json_schema."""
    text = str(exc).lower()
    keywords = (
        "response_format",
        "json_schema",
        "structured output",
        "strict",
        "unsupported",
        "not support",
    )
    return any(keyword in text for keyword in keywords)


class TopicSearchAgent:
    """AI agent that searches any topic via Tavily, routes LLMs via LiteLLM, and returns Pydantic models."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        tavily_tool: TavilySearchTool | None = None,
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.config = config or AgentConfig.from_env()
        self.tavily_tool = tavily_tool or TavilySearchTool(
            api_key=self.config.tavily_api_key,
            default_search_depth=self.config.search_depth,
            default_topic=self.config.search_topic,
            default_max_results=self.config.max_search_results,
        )
        self._completion_fn: CompletionFn | None = completion_fn

    def run(
        self,
        topic: str,
        response_model: type[T] = TopicSearchReport,  # type: ignore[assignment]
        instructions: str | None = None,
    ) -> T:
        """Research `topic` and return a validated instance of `response_model`."""
        return self.run_with_trace(
            topic=topic,
            response_model=response_model,
            instructions=instructions,
        ).output

    def run_with_trace(
        self,
        topic: str,
        response_model: type[T] = TopicSearchReport,  # type: ignore[assignment]
        instructions: str | None = None,
    ) -> AgentRunResult[T]:
        """Research `topic` and return both the structured output and execution trace."""
        if not topic or not topic.strip():
            raise ValueError("Topic must be a non-empty string.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _RESEARCH_SYSTEM_PROMPT},
            {"role": "user", "content": self._build_user_prompt(topic, instructions)},
        ]

        queries_executed: list[str] = []
        sources_by_url: dict[str, SourceReference] = {}
        tools = [self.tavily_tool.to_litellm_tool_schema()]
        iterations = 0

        for step in range(1, self.config.max_iterations + 1):
            iterations = step
            response = self._call_llm(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            assistant_msg = _serialize_assistant_message(response.choices[0].message)
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls")
            if not tool_calls:
                break

            for tool_call in tool_calls:
                tool_output = self._execute_tool_call(
                    tool_call=tool_call,
                    queries_executed=queries_executed,
                    sources_by_url=sources_by_url,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": tool_call["function"]["name"],
                        "content": json.dumps(tool_output),
                    }
                )

        structured_output = self._synthesize_structured_output(
            messages=messages,
            response_model=response_model,
            queries_executed=queries_executed,
            sources=list(sources_by_url.values()),
        )

        return AgentRunResult(
            output=structured_output,
            model=self.config.model,
            queries_executed=queries_executed,
            sources=list(sources_by_url.values()),
            iterations=iterations,
        )

    def _build_user_prompt(self, topic: str, instructions: str | None) -> str:
        prompt = f"Research the following topic thoroughly using web search:\n\n{topic.strip()}"
        if instructions and instructions.strip():
            prompt += f"\n\nAdditional instructions:\n{instructions.strip()}"
        return prompt

    def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
        queries_executed: list[str],
        sources_by_url: dict[str, SourceReference],
    ) -> dict[str, Any]:
        fn_name = tool_call["function"]["name"]
        raw_args = tool_call["function"]["arguments"]

        if fn_name != self.tavily_tool.name:
            return {"ok": False, "error": f"Unknown tool '{fn_name}'."}

        result = self.tavily_tool.execute(raw_args)
        if result.get("ok"):
            query = result.get("query")
            if query and query not in queries_executed:
                queries_executed.append(query)

            for item in result.get("results", []):
                url = item.get("url")
                if url and url not in sources_by_url:
                    sources_by_url[url] = SourceReference(
                        title=item.get("title", ""),
                        url=url,
                        snippet=item.get("snippet", ""),
                        published_date=item.get("published_date"),
                        relevance_score=item.get("relevance_score"),
                    )
        return result

    def _synthesize_structured_output(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        queries_executed: list[str],
        sources: list[SourceReference],
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        synthesis_messages = list(messages) + [
            {
                "role": "user",
                "content": (
                    "Now synthesize everything you found into a single valid JSON object "
                    f"matching the `{response_model.__name__}` schema below. "
                    "Return JSON only—no markdown commentary outside the JSON.\n\n"
                    f"JSON Schema:\n{schema_json}"
                ),
            }
        ]

        strategies = self._build_response_format_strategies(response_model)
        last_error: Exception | None = None

        for response_format in strategies:
            attempt_messages = list(synthesis_messages)
            try:
                for _ in range(self.config.max_validation_retries + 1):
                    response = self._call_llm(
                        messages=attempt_messages,
                        response_format=response_format,
                    )
                    raw_content = response.choices[0].message.content or ""
                    json_text = _extract_json_text(raw_content)

                    try:
                        parsed = response_model.model_validate_json(json_text)
                        return self._enrich_report_metadata(
                            parsed=parsed,
                            queries_executed=queries_executed,
                            sources=sources,
                        )
                    except (ValidationError, ValueError) as exc:
                        last_error = exc
                        attempt_messages.append({"role": "assistant", "content": raw_content})
                        attempt_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Your JSON failed schema validation with the following error:\n"
                                    f"{exc}\n\n"
                                    "Return a corrected JSON object strictly conforming to the schema."
                                ),
                            }
                        )
                break
            except Exception as exc:
                if response_format is not None and _is_response_format_unsupported(exc):
                    last_error = exc
                    continue
                raise

        raise ValueError(
            f"Failed to produce valid {response_model.__name__} output from model "
            f"'{self.config.model}': {last_error}"
        ) from last_error

    def _build_response_format_strategies(
        self, response_model: type[BaseModel]
    ) -> list[dict[str, Any] | None]:
        """Build ordered response_format fallbacks compatible across LiteLLM providers."""
        strategies: list[dict[str, Any] | None] = []
        if self.config.strict_structured_output:
            strategies.append(
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": _make_strict_json_schema(response_model.model_json_schema()),
                    },
                }
            )
        strategies.append({"type": "json_object"})
        strategies.append(None)
        return strategies

    def _enrich_report_metadata(
        self,
        parsed: T,
        queries_executed: list[str],
        sources: list[SourceReference],
    ) -> T:
        """Backfill verified search trace metadata on TopicSearchReport if omitted."""
        if isinstance(parsed, TopicSearchReport):
            updates: dict[str, Any] = {}
            if not parsed.search_queries_executed and queries_executed:
                updates["search_queries_executed"] = queries_executed
            if not parsed.sources and sources:
                updates["sources"] = sources
            if updates:
                return parsed.model_copy(update=updates)  # type: ignore[return-value]
        return parsed

    def _get_completion_fn(self) -> CompletionFn:
        if self._completion_fn is None:
            import litellm

            self._completion_fn = litellm.completion
        return self._completion_fn

    def _call_llm(self, **kwargs: Any) -> Any:
        call_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            **self.config.litellm_extra_kwargs,
            **kwargs,
        }
        if self.config.api_base:
            call_kwargs["api_base"] = self.config.api_base
        if self.config.api_key:
            call_kwargs["api_key"] = self.config.api_key
        return self._get_completion_fn()(**call_kwargs)
