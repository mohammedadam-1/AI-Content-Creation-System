import io
import json
from types import SimpleNamespace

import pytest

from search_agent import ContentStrategistAgent, ContentStrategyReport, ScriptWriterAgent, TopicSearchAgent
from search_agent.cli import main
from search_agent.writer import StrategyRanking


@pytest.fixture
def steps(monkeypatch):
    calls = []

    def plan(self, topic, *args, **kwargs):
        calls.append("plan")
        return ContentStrategyReport.model_validate({
            "research": {"topic": topic, "key_findings": [{"claim": "A", "supporting_evidence": "B"}]},
            "strategies": [{
                "storytelling_angle": f"Angle {i}", "hook": f"Hook {i}",
                "narrative_structure": [
                    {"stage": stage, "description": "Example", "finding_ids": ["F1"]}
                    for stage in ("setup", "payoff")
                ],
            } for i in range(1, 4)],
        })

    def generate(self, messages, response_model, **kwargs):
        data = json.loads(messages[1]["content"])
        assert data["findings"]["F1"]["claim"] == "A"
        if response_model is StrategyRanking:
            calls.append("rank")
            return response_model(order=[2, 3, 1])
        calls.append(data["strategy"]["hook"])
        if "direction" in data:
            return response_model(hook="Updated opening", body=data["direction"])
        if "previous_script" in data:
            assert data["previous_script"].startswith(data["strategy"]["hook"])
            return response_model(body="Fresh body")
        return response_model(body="Script body")

    monkeypatch.setattr(ContentStrategistAgent, "run", plan)
    monkeypatch.setattr(TopicSearchAgent, "_synthesize_structured_output", generate)
    return calls


@pytest.mark.parametrize("answers,expected", [
    (["approve"], [2]), (["reject", "approve"], [2, 3]),
    (["reject", "reject", "cancel"], [2, 3, 1]), (["cancel"], [2]),
])
def test_review(steps, answers, expected):
    seen = []

    def review(draft):
        seen.append(draft.strategy_id)
        assert draft.script == f"Hook {draft.strategy_id}\n\nScript body"
        return answers[len(seen)-1]

    result = ScriptWriterAgent().run("Topic", review=review)
    assert seen == expected
    assert steps == ["plan", "rank", *(f"Hook {i}" for i in expected)]
    if answers[-1] == "approve":
        assert result.strategy_id == expected[-1]
    else:
        assert result is None


def test_cli_review(steps, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("invalid\nn\ny\n"))
    assert main(["Topic", "--script", "--json"]) == 0
    captured = capsys.readouterr()
    assert "Hook 2" in captured.err and "Hook 2" not in captured.out
    assert json.loads(captured.out)["strategy_id"] == 3


def test_no_automatic_approval(steps, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert main(["Topic", "--script"]) == 2
    assert capsys.readouterr().out == ""


def test_duplicate_rank_rejected():
    with pytest.raises(ValueError):
        StrategyRanking(order=[2, 2, 1])


def test_regeneration_keeps_strategy(steps):
    answers = iter(["regenerate", "approve"])
    result = ScriptWriterAgent().run("Topic", review=lambda draft: next(answers))
    assert result.script == "Hook 2\n\nFresh body"
    assert result.remaining_strategies == 2
    assert steps == ["plan", "rank", "Hook 2", "Hook 2"]


def test_cli_requires_nonblank_direction_after_limit(steps, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("r\nr\nr\n   \nShorten it\nd\nNew hook\ny\n"))
    assert main(["Topic", "--script", "--json"]) == 0
    captured = capsys.readouterr()
    assert "Please enter a direction" in captured.err
    result = json.loads(captured.out)
    assert result["attempt"] == 5
    assert result["script"] == "Updated opening\n\nNew hook"
    assert result["strategy_id"] == 2


def test_directed_switch_after_limit(steps, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("r\nr\nn\nMore humor\ny\n"))
    assert main(["Topic", "--script", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["strategy_id"] == 3
    assert result["script"].endswith("More humor")


def test_api_requires_direction(steps):
    with pytest.raises(ValueError, match="direction is required"):
        ScriptWriterAgent().run("Topic", review=lambda draft: "regenerate")
    assert steps.count("Hook 2") == 3


def test_revise_after_all_strategies(steps, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("n\nn\nd\nShorter\ny\n"))
    assert main(["Topic", "--script"]) == 0
    assert capsys.readouterr().out.strip() == "Updated opening\n\nShorter"


def test_writer_checkpoints_full_nested_workflow():
    from search_agent import AgentConfig, Revision, ScriptWriterAgent

    stages = []
    outputs = {
        "ResearchSynthesis": {"topic": "Space", "key_findings": [
            {"claim": "Mars is red", "supporting_evidence": "Iron oxide"}
        ]},
        "StoryAngles": {"angles": ["Color", "Chemistry", "Observation"]},
        "StoryHooks": {"hooks": ["Why red?", "What is rust?", "What do you see?"]},
        "StoryNarratives": {"narratives": [{"narrative_structure": [
            {"stage": stage, "description": "Describe Mars", "finding_ids": ["F1"]}
            for stage in ["Setup", "Reveal"]
        ]}] * 3},
        "StrategyRanking": {"order": [2, 1, 3]},
        "ScriptBody": {"body": "Iron oxide gives Mars its red color."},
        "RevisedScript": {"hook": "Why red?", "body": "Iron oxide."},
    }

    def complete(**kwargs):
        if "tools" in kwargs:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="Done", tool_calls=[]
            ))])
        rf = kwargs["response_format"]
        stage = rf.get("json_schema", {}).get("name", "verify")
        stages.append(stage)
        data = {"verified": True} if stage == "verify" else outputs[stage]
        if stage == "ScriptBody" and stages.count(stage) == 2:
            data = {"body": "Mars looks red because of iron oxide."}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))])

    client = SimpleNamespace(search=lambda **kw: {"results": [
        {"url": "https://example.org/mars", "content": "Iron oxide gives Mars its red color."}
    ]})
    from search_agent import TavilySearchTool
    agent = TopicSearchAgent(config=AgentConfig(), completion_fn=complete,
                             tavily_tool=TavilySearchTool(client=client))
    answers = iter(["regenerate", "reject", Revision(direction="Shorter"), "approve"])
    result = ScriptWriterAgent(ContentStrategistAgent(agent)).run("Space", review=lambda _: next(answers))
    assert result.attempt == 4 and result.strategy_id == 1
    assert stages == ["ResearchSynthesis", "verify", "StoryAngles", "StoryHooks", "StoryNarratives",
                      "StrategyRanking", "ScriptBody", "ScriptBody", "ScriptBody", "RevisedScript"]


@pytest.mark.parametrize("body", ["(Wait a beat…) The answer.", "… THE ANSWER!", "[Pause] The answer."])
def test_regeneration_requires_new_spoken_text(body):
    from search_agent.writer import ScriptBody
    with pytest.raises(ValueError):
        ScriptBody.model_validate({"body": body}, context={"previous_body": "The answer."})
