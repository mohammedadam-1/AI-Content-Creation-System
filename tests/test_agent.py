"""Unit and workflow tests for TopicSearchAgent, TavilySearchTool, config, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from search_agent.agent import TopicSearchAgent, _ResearchAgent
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


@pytest.fixture(autouse=True)
def _isolate_from_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure unit tests do not read developer .env files."""
    monkeypatch.setattr("search_agent.config.load_dotenv", lambda *args, **kwargs: False)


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
            "key_findings": [
                {
                    "claim": "Surface codes reduced logical error rates below threshold.",
                    "supporting_evidence": "Experimental runs showed exponential error suppression.",
                }
            ],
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
    agent = _ResearchAgent(config=config, tavily_tool=tool, completion_fn=fake_completion)

    trace = agent.run_with_trace("Quantum error correction")

    assert isinstance(trace.output, TopicSearchReport)
    assert trace.model == "groq/llama-3.3-70b-versatile"
    assert trace.iterations == 2
    assert trace.queries_executed == ["quantum error correction breakthroughs"]
    # Metadata is backfilled from verified tool trace if omitted by model
    assert trace.output.search_queries_executed == ["quantum error correction breakthroughs"]
    assert len(trace.output.sources) == 1
    assert trace.output.sources[0].url == "https://example.com/overview"
    assert trace.output.key_findings[0].claim.startswith("Surface codes")

    # First two calls had tools; final synthesis call used response_format without tools
    assert "tools" in llm_calls[0]
    assert "tools" not in llm_calls[-1]
    assert llm_calls[-1]["response_format"]["type"] == "json_schema"
    schema = llm_calls[-1]["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"topic", "key_findings"}
    assert set(schema["$defs"]["KeyFinding"]["properties"]) == {"claim", "supporting_evidence"}
    for obj in [schema, *schema["$defs"].values()]:
        assert set(obj["required"]) == set(obj["properties"])
        assert obj["additionalProperties"] is False
        assert all("default" not in prop for prop in obj["properties"].values())


@pytest.mark.parametrize("reject_json_object", [False, True])
def test_agent_supports_custom_pydantic_model_and_format_fallbacks(reject_json_object: bool) -> None:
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
        if reject_json_object and rf == {"type": "json_object"}:
            raise RuntimeError("litellm.BadRequestError: GroqException - Failed to validate JSON.")

        return _make_llm_response(
            content='```json\n{"headline": "LiteLLM + Groq", "bullet_points": ["Fast inference"]}\n```'
        )

    agent = _ResearchAgent(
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
    assert seen_response_formats[2:] == ([None] if reject_json_object else [])


@pytest.mark.parametrize("recover", [True, False])
def test_gpt_oss_empty_synthesis(recover: bool) -> None:
    calls = []

    def completion(**kwargs: Any) -> Any:
        if "tools" in kwargs:
            return _make_llm_response(content="Done.")
        calls.append(kwargs)
        assert kwargs["reasoning_effort"] == "low"
        if recover and len(calls) == 3:
            return _make_llm_response(
                content='{"topic":"Test","key_findings":[]}'
            )
        response = _make_llm_response(content="   ")
        response.choices[0].finish_reason = "length"
        return response

    agent = _ResearchAgent(
        config=AgentConfig(model="groq/openai/gpt-oss-120b", max_validation_retries=1),
        tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
        completion_fn=completion,
    )
    if recover:
        assert agent.run("Test").topic == "Test"
        assert calls[2]["response_format"] == {"type": "json_object"}
    else:
        with pytest.raises(ValueError, match="Empty response.*finish_reason=length"):
            agent.run("Test")
        assert len(calls) == 6
    assert "Keep values brief" in calls[1]["messages"][-1]["content"]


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

    agent = _ResearchAgent(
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
        key_findings=[],
    )

    monkeypatch.setattr(TopicSearchAgent, "run", lambda self, topic, instructions=None: sample_report)

    exit_code = cli_main(["Python 3.14", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["topic"] == "Python 3.14"
    assert set(parsed) == {"topic", "key_findings", "sources", "search_queries_executed"}


def test_agent_rejects_empty_topic() -> None:
    agent = _ResearchAgent(
        config=AgentConfig(),
        tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
        completion_fn=lambda **_: _make_llm_response(),
    )
    with pytest.raises(ValueError, match="non-empty"):
        agent.run("   ")


@pytest.mark.parametrize("limit", [1, 2, 20])
def test_agent_stops_at_max_iterations_and_synthesizes(limit: int) -> None:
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
                    "key_findings": [{"claim": "Synthesized after hitting max iterations.", "supporting_evidence": "Test evidence"}],
                }
            )
        )

    agent = _ResearchAgent(
        config=AgentConfig(max_iterations=limit),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )
    trace = agent.run_with_trace("Loop test")
    assert trace.iterations == limit
    assert len(fake_client.calls) == limit
    assert trace.output.key_findings[0].claim == "Synthesized after hitting max iterations."


@pytest.mark.parametrize("outcome", ["recovered", "exhausted", "unrelated"])
def test_groq_missing_query_recovery(outcome: str) -> None:
    client = FakeTavilyClient()
    attempts = []
    error = (
        "litellm.BadRequestError: GroqException - Tool call validation failed: "
        "tool call validation failed: parameters for tool tavily_search did not match schema: "
        "errors: [missing properties: 'query']"
    )

    def completion(**kwargs: Any) -> Any:
        if "tools" not in kwargs:
            return _make_llm_response(content='{"topic":"Test","key_findings":[]}')
        attempts.append(kwargs)
        if outcome == "unrelated":
            raise RuntimeError("Invalid API key")
        if len(attempts) == 1 or outcome == "exhausted":
            raise RuntimeError(error)
        return _make_llm_response(tool_calls=[{
            "id": "retry", "type": "function",
            "function": {"name": "tavily_search", "arguments": '{"query":"test evidence"}'},
        }])

    agent = _ResearchAgent(
        config=AgentConfig(max_iterations=1, max_validation_retries=1),
        completion_fn=completion,
        tavily_tool=TavilySearchTool(client=client),
    )
    if outcome == "recovered":
        trace = agent.run_with_trace("Test")
        assert trace.iterations == 1
        assert trace.queries_executed == ["test evidence"]
        assert len(client.calls) == 1
        params = attempts[1]["tools"][0]["function"]["parameters"]
        assert list(params["properties"]) == params["required"] == ["query"]
        assert "query" in attempts[1]["messages"][-1]["content"]
    else:
        expected = "Invalid API key" if outcome == "unrelated" else "missing properties"
        with pytest.raises(RuntimeError, match=expected):
            agent.run("Test")
        assert not client.calls
    assert len(attempts) == (1 if outcome == "unrelated" else 2)


def test_graph_starts_with_fresh_state_on_reuse() -> None:
    responses = iter([
        _make_llm_response(tool_calls=[
            {"id": query, "type": "function", "function": {
                "name": "tavily_search", "arguments": json.dumps({"query": query})
            }}
            for query in ("first", "second")
        ]),
        _make_llm_response(content='{"topic":"One","key_findings":[]}'),
        _make_llm_response(content="Done"),
        _make_llm_response(content='{"topic":"Two","key_findings":[]}'),
    ])
    agent = _ResearchAgent(
        config=AgentConfig(max_iterations=1),
        tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
        completion_fn=lambda **kwargs: next(responses),
    )
    first = agent.run_with_trace("One")
    second = agent.run_with_trace("Two")
    assert first.queries_executed == ["first", "second"]
    assert first.sources
    assert second.queries_executed == []
    assert second.sources == []
    assert second.iterations == 1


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
                    "key_findings": [{"claim": "Recovered from unknown tool.", "supporting_evidence": "Test evidence"}],
                }
            )
        )

    agent = _ResearchAgent(
        config=AgentConfig(),
        tavily_tool=tool,
        completion_fn=fake_completion,
    )
    report = agent.run("Recovery")
    assert report.key_findings[0].claim == "Recovered from unknown tool."
    assert len(seen_tool_messages) == 1
    assert "Unknown tool" in seen_tool_messages[0]


def test_default_snippet_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_SNIPPET_CHARS", raising=False)

    config = AgentConfig.from_env()
    assert config.max_snippet_chars == 600

    monkeypatch.setenv("MAX_INPUT_TOKENS", "3000")
    monkeypatch.setenv("MAX_OUTPUT_TOKENS", "800")
    monkeypatch.setenv("MAX_SNIPPET_CHARS", "400")
    overridden = AgentConfig.from_env()
    assert overridden.max_snippet_chars == 400


def test_tavily_tool_truncates_long_snippets() -> None:
    long_content = "A" * 1500
    fake_client = FakeTavilyClient(
        responses={
            "long topic": {
                "query": "long topic",
                "results": [
                    {
                        "title": "Long Article",
                        "url": "https://example.com/long",
                        "content": long_content,
                    }
                ],
            }
        }
    )
    tool = TavilySearchTool(client=fake_client, max_snippet_chars=600)
    result = tool.execute({"query": "long topic"})
    snippet = result["results"][0]["snippet"]
    assert len(snippet) == 600
    assert snippet.endswith("...")


def test_agent_preserves_full_history_without_token_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_INPUT_TOKENS", "4500")
    monkeypatch.setenv("MAX_OUTPUT_TOKENS", "1000")
    huge_results = [
        {
            "title": f"Result {idx}",
            "url": f"https://example.com/{idx}",
            "content": f"Detailed evidence item {idx} " + ("word " * 400),
            "published_date": "2026-12-01",
            "score": 0.9,
        }
        for idx in range(10)
    ]
    fake_client = FakeTavilyClient(
        responses={
            "query 1": {"query": "query 1", "results": huge_results},
            "query 2": {"query": "query 2", "results": huge_results},
            "query 3": {"query": "query 3", "results": huge_results},
        }
    )
    tool = TavilySearchTool(client=fake_client, max_snippet_chars=2000)

    recorded_calls: list[dict[str, Any]] = []
    step = 0

    def fake_completion(**kwargs: Any) -> Any:
        nonlocal step
        step += 1
        recorded_calls.append(kwargs)
        if step <= 3:
            return _make_llm_response(
                tool_calls=[
                    {
                        "id": f"call_{step}",
                        "type": "function",
                        "function": {
                            "name": "tavily_search",
                            "arguments": json.dumps({"query": f"query {step}"}),
                        },
                    }
                ]
            )
        if step == 4:
            return _make_llm_response(content="Research complete.")
        return _make_llm_response(
            content=json.dumps(
                {
                    "topic": "Token cap test",
                    "key_findings": [{"claim": "All searches completed.", "supporting_evidence": "Test evidence"}],
                }
            )
        )

    config = AgentConfig.from_env(max_iterations=5)
    agent = _ResearchAgent(config=config, tavily_tool=tool, completion_fn=fake_completion)

    trace = agent.run_with_trace("Token cap test")
    assert trace.output.key_findings[0].claim == "All searches completed."
    assert trace.queries_executed == ["query 1", "query 2", "query 3"]
    assert len(trace.output.sources) == 10

    for call in recorded_calls:
        assert "max_tokens" not in call
        assert "max_completion_tokens" not in call

    for call in recorded_calls[-2:]:
        results = [json.loads(m["content"]) for m in call["messages"] if m["role"] == "tool"]
        assert [r["query"] for r in results] == trace.queries_executed
        assert all(len(r["results"]) == 10 for r in results)
        assert all(len(item["snippet"]) > 1900 for r in results for item in r["results"])

    # Synthesis prompt under json_schema mode should not duplicate the schema text
    synthesis_call = recorded_calls[-1]
    assert synthesis_call["response_format"]["type"] == "json_schema"
    assert "JSON Schema:" not in synthesis_call["messages"][-1]["content"]


def test_agent_retries_on_groq_rate_limit_and_parses_wait_time() -> None:
    class FakeRateLimitError(Exception):
        pass

    tool = TavilySearchTool(client=FakeTavilyClient())
    sleep_durations: list[float] = []
    attempts = 0

    def fake_completion(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FakeRateLimitError(
                "Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
                "Limit 8000, Used 5149, Requested 3435. Please try again in 4.38s."
            )
        if "tools" in kwargs:
            return _make_llm_response(content="Done.")
        return _make_llm_response(
            content=json.dumps(
                {
                    "topic": "Rate limit test",
                    "key_findings": [{"claim": "Succeeded after backoff.", "supporting_evidence": "Test evidence"}],
                }
            )
        )

    agent = _ResearchAgent(
        config=AgentConfig(max_rate_limit_retries=2),
        tavily_tool=tool,
        completion_fn=fake_completion,
        sleep_fn=sleep_durations.append,
    )
    report = agent.run("Rate limit test")
    assert report.key_findings[0].claim == "Succeeded after backoff."
    assert sleep_durations == [pytest.approx(4.88)]


def test_agent_raises_after_exhausting_rate_limit_retries() -> None:
    class FakeRateLimitError(Exception):
        pass

    sleep_durations: list[float] = []

    def always_limited(**kwargs: Any) -> Any:
        raise FakeRateLimitError("Rate limit reached. Please try again in 2.0s.")

    agent = _ResearchAgent(
        config=AgentConfig(max_rate_limit_retries=2),
        tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
        completion_fn=always_limited,
        sleep_fn=sleep_durations.append,
    )
    with pytest.raises(FakeRateLimitError):
        agent.run("Always limited")
    assert len(sleep_durations) == 2


@pytest.mark.parametrize("verdict", ['{"verified":false}', '{"verified":"true"}', 'invalid'])
def test_mandatory_verification_restarts_from_original_input(verdict: str) -> None:
    client = FakeTavilyClient()
    starts = []
    checks = []

    def completion(**kwargs: Any) -> Any:
        if "tools" in kwargs:
            starts.append(kwargs["messages"])
            return _make_llm_response(content="Done")
        if kwargs["response_format"]["type"] == "json_object":
            checks.append(kwargs)
            return _make_llm_response(content=verdict if len(checks) == 2 else '{"verified":true}')
        return _make_llm_response(content=json.dumps({
            "topic": "Example", "key_findings": [
                {"claim": claim, "supporting_evidence": "Evidence"} for claim in ["one", "two"]
            ],
        }))

    agent = TopicSearchAgent(config=AgentConfig(), tavily_tool=TavilySearchTool(client=client),
                            completion_fn=completion)
    result = agent.run_with_trace("Example", instructions="Keep it short")
    assert result.attempts == 2
    assert len(starts) == 2 and starts[0] == starts[1]
    assert "Keep it short" in starts[1][1]["content"]
    assert len(client.calls) == len(checks) == 4
    assert all(call["topic"] == "general" for call in client.calls)
    assert len(result.verification_queries) == 2
    assert all("fresh_sources" in call["messages"][1]["content"] for call in checks)


@pytest.mark.parametrize("empty", [True, False])
def test_never_returns_unverified_report(empty: bool) -> None:
    client = FakeTavilyClient()
    starts = []

    def completion(**kwargs: Any) -> Any:
        if "tools" in kwargs:
            starts.append(True)
            return _make_llm_response(content="Done")
        if kwargs["response_format"]["type"] == "json_object":
            return _make_llm_response(content='{"verified":false}')
        return _make_llm_response(content=json.dumps({
            "topic": "Example", "key_findings": [] if empty else [
                {"claim": "Unsupported", "supporting_evidence": "Wrong"}
            ],
        }))

    agent = TopicSearchAgent(config=AgentConfig(max_research_restarts=1),
                            tavily_tool=TavilySearchTool(client=client), completion_fn=completion)
    with pytest.raises(ValueError, match="verification failed after 2"):
        agent.run("Example")
    assert len(starts) == 2
    assert len(client.calls) == (0 if empty else 2)


@pytest.mark.parametrize("failure", [None, "blank", "no_evidence", "negative"])
def test_fact_checker_subgraph_routes_findings(failure: str | None) -> None:
    from search_agent.agent import AgentRunResult, FactCheckerAgent

    claims = [f"claim {i}" for i in range(12)]
    if failure == "blank":
        claims[1] = " "
    client = FakeTavilyClient()
    if failure == "no_evidence":
        client.responses["Evidence for and against claim 1"] = {"results": []}
    checked = []

    def completion(**kwargs: Any) -> Any:
        payload = json.loads(kwargs["messages"][1]["content"])
        claim = payload["finding"]["claim"]
        assert claim in payload["fresh_sources"][0]["snippet"]
        checked.append(claim)
        return _make_llm_response(content=json.dumps({
            "verified": not (failure == "negative" and claim == "claim 1")
        }))

    checker = FactCheckerAgent(TavilySearchTool(client=client), completion)
    trace = AgentRunResult(
        model="test",
        output=TopicSearchReport(
            topic="Test",
            key_findings=[{"claim": c, "supporting_evidence": "Evidence"} for c in claims],
        ),
    )
    assert checker.verify("Test", trace) is (failure is None)
    expected = {None: 12, "blank": 1, "no_evidence": 1, "negative": 2}[failure]
    assert checked == claims[:expected]
    assert trace.verification_queries == [call["query"] for call in client.calls]
    assert len(client.calls) == expected + int(failure == "no_evidence")


@pytest.mark.parametrize("passed", [True, False])
def test_strategy_after_verification_only(passed: bool) -> None:
    from search_agent import ContentStrategistAgent
    from search_agent.cli import format_strategies

    stages = []

    def complete(**kwargs: Any) -> Any:
        if "tools" in kwargs:
            return _make_llm_response(content="Done")
        rf = kwargs["response_format"]
        if rf["type"] == "json_object":
            return _make_llm_response(content=json.dumps({"verified": passed}))
        name = rf["json_schema"]["name"]
        if name == "ResearchSynthesis":
            return _make_llm_response(content=json.dumps({
                "topic": "Space", "key_findings": [{"claim": "Mars is red", "supporting_evidence": "Iron oxide"}]
            }))
        stages.append(name)
        brief = json.loads(kwargs["messages"][1]["content"])
        assert brief["platform"] == "YouTube" and brief["audience"] == "Students"
        assert set(brief["findings"]) == {"F1"}
        assert kwargs["temperature"] == 0.7
        if name == "StoryAngles":
            data = {"angles": ["Color", "Chemistry", "Observation"]}
        elif name == "StoryHooks":
            assert brief["angles"][0] == "Color"
            data = {"hooks": ["Why red?", "What is rust?", "What do you see?"]}
        else:
            assert brief["hooks"][0] == "Why red?"
            ref = "F9" if stages.count(name) == 1 else "F1"
            data = {"narratives": [{"narrative_structure": [
                {"stage": stage, "description": "Describe Mars", "finding_ids": [ref]}
                for stage in ["Setup", "Reveal"]
            ]}] * 3}
        return _make_llm_response(content=json.dumps(data))

    researcher = TopicSearchAgent(config=AgentConfig(), tavily_tool=TavilySearchTool(client=FakeTavilyClient()),
                                  completion_fn=complete)
    strategist = ContentStrategistAgent(researcher)
    if not passed:
        with pytest.raises(ValueError, match="verification failed"):
            strategist.run("Space")
        assert not stages
        return
    report = strategist.run("Space", audience="Students", platform="YouTube")
    assert stages == ["StoryAngles", "StoryHooks", "StoryNarratives", "StoryNarratives"]
    assert len(report.strategies) == 3
    assert report.strategies[1].hook == "What is rust?"
    assert "Why red?" in format_strategies(report)
    assert "F1" in format_strategies(report)


@pytest.mark.parametrize("angles", [["A", "B"], ["A", "B", " a "], ["A", "B", "C", "D"]])
def test_strategy_rejects_wrong_count_or_duplicate_angles(angles: list[str]) -> None:
    from search_agent.strategist import StoryAngles
    with pytest.raises(ValueError):
        StoryAngles(angles=angles)


@pytest.mark.parametrize("persistent", [True, False])
def test_unavailable_tool_rejected_before_search(persistent: bool) -> None:
    client = FakeTavilyClient()
    calls = []

    def complete(**kwargs: Any) -> Any:
        if "tools" not in kwargs:
            return _make_llm_response(content='{"topic":"Test","key_findings":[]}')
        calls.append(kwargs)
        if persistent or len(calls) == 1:
            raise RuntimeError("GroqException - Tool call validation failed: attempted to call tool "
                               "'tavily_open' which was not in request.tools")
        return _make_llm_response(content="Done")

    agent = _ResearchAgent(config=AgentConfig(max_validation_retries=1),
                           tavily_tool=TavilySearchTool(client=client), completion_fn=complete)
    if persistent:
        with pytest.raises(RuntimeError, match="tavily_open"):
            agent.run("Test")
    else:
        assert agent.run_with_trace("Test").iterations == 1
    assert len(calls) == 2
    assert "only tavily_search" in calls[1]["messages"][-1]["content"]
    assert not client.calls


def test_hooks_cannot_copy_angles() -> None:
    from search_agent.strategist import StoryHooks
    with pytest.raises(ValueError, match="Rewrite the hooks"):
        StoryHooks.model_validate(
            {"hooks": ["RED  DUST", "How many colors?", "Zoom in!"]},
            context={"angles": ["Red dust", "Color", "Perspective"]},
        )


def test_fact_checker_deduplicates_pages_and_reuses_queries_per_attempt() -> None:
    from search_agent.agent import AgentRunResult, FactCheckerAgent

    first = "Evidence for and against first"
    second = "Evidence for and against second"
    client = FakeTavilyClient({
        first: {"results": [
            {"url": "https://EXAMPLE.com/post/?utm_source=test#intro", "content": "One"},
            {"url": "https://example.com/post", "content": "One"},
            {"url": "https://example.com/post?item=2", "content": "Another page"},
        ]},
        second: {"results": [
            {"url": "https://example.com/post#details", "content": "Two"},
        ]},
    })
    seen = []

    def verify(**kwargs: Any) -> Any:
        seen.append(json.loads(kwargs["messages"][1]["content"])["fresh_sources"])
        return _make_llm_response(content='{"verified":true}')

    checker = FactCheckerAgent(TavilySearchTool(client=client), verify)
    report = TopicSearchReport(topic="Test", key_findings=[
        {"claim": claim, "supporting_evidence": "Details"} for claim in ("first", "second", "second")
    ])
    for _ in range(2):
        trace = AgentRunResult(output=report, model="test")
        assert checker.verify("Test", trace)
        assert trace.verification_queries == [first, second]
        assert [r["snippet"] for r in seen[-3]] == ["One", "Another page"]
        assert [r["snippet"] for r in seen[-2]] == ["One\nTwo"]
        assert seen[-1] == seen[-2]
    assert len(client.calls) == 4
    assert len(seen) == 6
