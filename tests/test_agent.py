"""Unit and workflow tests for TopicSearchAgent, TavilySearchTool, config, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from search_agent.agent import TopicSearchAgent
from search_agent.cli import main as cli_main
from search_agent.config import DEFAULT_GROQ_MODEL, AgentConfig
from search_agent.schemas import TopicSearchReport
from search_agent.tools import TavilySearchTool


class FakeTavilyClient:
    """In-memory mock for tavily.TavilyClient."""

    def __init__(self, responses: dict[str, dict[str, Any]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.responses = responses or {}

    def search(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        query = kwargs["query"]
        if query in self.responses:
            return self.responses[query]
        return {
            "query": query,
            "results": [
                {
                    "title": f"Overview of {query}",
                    "url": "https://example.com/overview",
                    "content": f"Detailed verified facts about {query}.",
                    "published_date": "2026-12-01",
                    "score": 0.95,
                }
            ],
        }


def _make_llm_response(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> Any:
    """Construct a minimal object matching litellm.completion()'s response shape."""
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_default_config_uses_groq_cloud_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    config = AgentConfig.from_env()
    assert config.model == DEFAULT_GROQ_MODEL
    assert config.model.startswith("groq/")


def test_config_from_env_allows_provider_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o-mini")
    config = AgentConfig.from_env()
    assert config.model == "openai/gpt-4o-mini"

    overridden = AgentConfig.from_env(model="anthropic/claude-3-5-sonnet-latest")
    assert overridden.model == "anthropic/claude-3-5-sonnet-latest"


def test_tavily_tool_validates_and_normalizes_results() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client, default_search_depth="advanced", default_max_results=3)

    result = tool.execute(
        json.dumps(
            {
                "query": "solid state batteries",
                "topic": "news",
                "time_range": "month",
                "exclude_domains": ["reddit.com"],
            }
        )
    )

    assert result["ok"] is True
    assert result["query"] == "solid state batteries"
    assert len(result["results"]) == 1
    assert result["results"][0]["url"] == "https://example.com/overview"

    recorded = fake_client.calls[0]
    assert recorded["search_depth"] == "advanced"
    assert recorded["topic"] == "news"
    assert recorded["max_results"] == 3
    assert recorded["time_range"] == "month"
    assert recorded["exclude_domains"] == ["reddit.com"]


def test_tavily_tool_returns_validation_error_gracefully() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)

    bad_result = tool.execute('{"query": ""}')
    assert bad_result["ok"] is False
    assert "Invalid arguments" in bad_result["error"]
    assert fake_client.calls == []


def test_agent_executes_tavily_tool_loop_and_returns_pydantic_report() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)
    llm_calls: list[dict[str, Any]] = []

    valid_report_json = json.dumps(
        {
            "topic": "Quantum error correction",
            "executive_summary": "Recent milestones improved logical qubit lifetimes.",
            "key_findings": [
                {
                    "claim": "Surface codes reduced logical error rates below threshold.",
                    "supporting_evidence": "Experimental runs showed exponential error suppression.",
                    "source_urls": ["https://example.com/overview"],
                }
            ],
            "perspectives_or_nuances": ["Hardware scaling remains an engineering challenge."],
            "knowledge_gaps": [],
            "search_queries_executed": [],
            "sources": [],
            "confidence": "high",
        }
    )

    responses = [
        _make_llm_response(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "tavily_search",
                        "arguments": json.dumps({"query": "quantum error correction breakthroughs"}),
                    },
                }
            ],
        ),
        _make_llm_response(content="I have gathered enough information on quantum error correction."),
        _make_llm_response(content=valid_report_json),
    ]

    def fake_completion(**kwargs: Any) -> Any:
        llm_calls.append(kwargs)
        return responses.pop(0)

    config = AgentConfig(model="groq/llama-3.3-70b-versatile", max_iterations=4)
    agent = TopicSearchAgent(config=config, tavily_tool=tool, completion_fn=fake_completion)

    trace = agent.run_with_trace("Quantum error correction")

    assert isinstance(trace.output, TopicSearchReport)
    assert trace.model == "groq/llama-3.3-70b-versatile"
    assert trace.iterations == 2
    assert trace.queries_executed == ["quantum error correction breakthroughs"]
    # Metadata is backfilled from verified tool trace if omitted by model
    assert trace.output.search_queries_executed == ["quantum error correction breakthroughs"]
    assert len(trace.output.sources) == 1
    assert trace.output.sources[0].url == "https://example.com/overview"
    assert trace.output.confidence == "high"

    # First two calls had tools; final synthesis call used response_format without tools
    assert "tools" in llm_calls[0]
    assert "tools" not in llm_calls[-1]
    assert llm_calls[-1]["response_format"]["type"] == "json_schema"


def test_agent_supports_custom_pydantic_model_and_fallback_when_json_schema_unsupported() -> None:
    class QuickSummary(BaseModel):
        headline: str = Field(...)
        bullet_points: list[str]

    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)
    seen_response_formats: list[Any] = []

    call_index = 0

    def fake_completion(**kwargs: Any) -> Any:
        nonlocal call_index
        call_index += 1
        if "tools" in kwargs:
            if call_index == 1:
                return _make_llm_response(
                    tool_calls=[
                        {
                            "id": "tc_1",
                            "type": "function",
                            "function": {
                                "name": "tavily_search",
                                "arguments": '{"query": "litellm groq"}',
                            },
                        }
                    ]
                )
            return _make_llm_response(content="Research complete.")

        rf = kwargs.get("response_format")
        seen_response_formats.append(rf)
        if rf and rf.get("type") == "json_schema":
            raise RuntimeError("BadRequestError: response_format json_schema is unsupported for this model")

        return _make_llm_response(
            content='```json\n{"headline": "LiteLLM + Groq", "bullet_points": ["Fast inference"]}\n```'
        )

    agent = TopicSearchAgent(
        config=AgentConfig(model="groq/llama-3.1-8b-instant"),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )

    result = agent.run("LiteLLM with Groq", response_model=QuickSummary)
    assert isinstance(result, QuickSummary)
    assert result.headline == "LiteLLM + Groq"
    assert result.bullet_points == ["Fast inference"]
    assert seen_response_formats[0]["type"] == "json_schema"
    assert seen_response_formats[1] == {"type": "json_object"}


def test_agent_retries_on_pydantic_validation_error() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)

    class StrictModel(BaseModel):
        topic: str
        count: int

    synthesis_attempts = 0

    def fake_completion(**kwargs: Any) -> Any:
        nonlocal synthesis_attempts
        if "tools" in kwargs:
            return _make_llm_response(content="No more searches needed.")

        synthesis_attempts += 1
        if synthesis_attempts == 1:
            return _make_llm_response(content='{"topic": "Test", "count": "not-an-int"}')
        return _make_llm_response(content='{"topic": "Test", "count": 3}')

    agent = TopicSearchAgent(
        config=AgentConfig(max_validation_retries=1),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )
    out = agent.run("Test topic", response_model=StrictModel)
    assert out.topic == "Test"
    assert out.count == 3
    assert synthesis_attempts == 2


def test_cli_json_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sample_report = TopicSearchReport(
        topic="Python 3.14",
        executive_summary="Python 3.14 introduces new performance improvements.",
        confidence="high",
    )

    monkeypatch.setattr(TopicSearchAgent, "run", lambda self, topic, instructions=None: sample_report)

    exit_code = cli_main(["Python 3.14", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["topic"] == "Python 3.14"
    assert parsed["confidence"] == "high"


def test_agent_rejects_empty_topic() -> None:
    agent = TopicSearchAgent(
        config=AgentConfig(),
        tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
        completion_fn=lambda **_: _make_llm_response(),
    )
    with pytest.raises(ValueError, match="non-empty"):
        agent.run("   ")


def test_agent_stops_at_max_iterations_and_synthesizes() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)

    def fake_completion(**kwargs: Any) -> Any:
        if "tools" in kwargs:
            return _make_llm_response(
                tool_calls=[
                    {
                        "id": "call_loop",
                        "type": "function",
                        "function": {
                            "name": "tavily_search",
                            "arguments": '{"query": "iterated query"}',
                        },
                    }
                ]
            )
        return _make_llm_response(
            content=json.dumps(
                {
                    "topic": "Loop test",
                    "executive_summary": "Synthesized after hitting max iterations.",
                    "confidence": "medium",
                }
            )
        )

    agent = TopicSearchAgent(
        config=AgentConfig(max_iterations=2),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )
    trace = agent.run_with_trace("Loop test")
    assert trace.iterations == 2
    assert len(fake_client.calls) == 2
    assert trace.output.executive_summary == "Synthesized after hitting max iterations."


def test_agent_handles_unknown_tool_gracefully() -> None:
    fake_client = FakeTavilyClient()
    tool = TavilySearchTool(client=fake_client)
    seen_tool_messages: list[str] = []

    step = 0

    def fake_completion(**kwargs: Any) -> Any:
        nonlocal step
        step += 1
        if step == 1:
            return _make_llm_response(
                tool_calls=[
                    {
                        "id": "bad_call",
                        "type": "function",
                        "function": {"name": "nonexistent_tool", "arguments": "{}"},
                    }
                ]
            )
        if step == 2:
            for msg in kwargs["messages"]:
                if msg.get("role") == "tool":
                    seen_tool_messages.append(msg["content"])
            return _make_llm_response(content="Recovered.")
        return _make_llm_response(
            content=json.dumps(
                {
                    "topic": "Recovery",
                    "executive_summary": "Recovered from unknown tool.",
                    "confidence": "low",
                }
            )
        )

    agent = TopicSearchAgent(
        config=AgentConfig(),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )
    report = agent.run("Recovery")
    assert report.executive_summary == "Recovered from unknown tool."
    assert len(seen_tool_messages) == 1
    assert "Unknown tool" in seen_tool_messages[0]

