"""Command-line interface for running the LiteLLM + Tavily topic search agent."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from typing import Sequence

from search_agent.agent import TopicSearchAgent
from search_agent.writer import MAX_UNGUIDED_DRAFTS, Decision, Revision, ScriptDraft, ScriptWriterAgent
from search_agent.config import DEFAULT_GROQ_MODEL, AgentConfig
from search_agent.schemas import TopicSearchReport
from search_agent.strategist import ContentStrategistAgent, ContentStrategyReport


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="search-agent",
        description=(
            "Search and synthesize any topic using Tavily web search, "
            "LiteLLM (defaulting to Groq Cloud), and Pydantic structured output."
        ),
    )
    parser.add_argument("topic", help="Topic or research question to investigate.")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"LiteLLM model identifier (default: env LLM_MODEL or '{DEFAULT_GROQ_MODEL}'). "
            "Examples: groq/openai/gpt-oss-120b, openai/gpt-4o-mini, anthropic/claude-3-5-sonnet-latest"
        ),
    )
    parser.add_argument(
        "--depth",
        choices=["basic", "advanced"],
        default="basic",
        help="Default Tavily search depth (default: basic).",
    )
    parser.add_argument(
        "--search-topic",
        choices=["general", "news", "finance"],
        default="general",
        help="Tavily search vertical (default: general).",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Maximum Tavily results per query (default: 5).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum agent tool-calling iterations (default: 5).",
    )
    parser.add_argument(
        "--instructions",
        default=None,
        help="Optional extra instructions for focus, format, or constraints.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print the raw validated Pydantic JSON instead of human-readable markdown.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--script", action="store_true", help="Write and review a script interactively.")
    mode.add_argument("--strategy", action="store_true", help="Create three strategies after verification.")
    parser.add_argument("--audience", default="General audience", help="Audience for --strategy or --script.")
    parser.add_argument("--platform", default="Platform independent", help="Platform for --strategy or --script.")
    return parser


def format_report(report: TopicSearchReport) -> str:
    """Render a TopicSearchReport as clean readable text."""
    lines = [f"# {report.topic}"]

    if report.key_findings:
        lines.extend(["", "## Key Findings"])
        for idx, finding in enumerate(report.key_findings, start=1):
            lines.append(f"{idx}. **{finding.claim}**")
            lines.append(f"   {finding.supporting_evidence}")

    if report.sources:
        lines.extend(["", "## Sources"])
        for src in report.sources:
            date_suffix = f" ({src.published_date})" if src.published_date else ""
            lines.append(f"- [{src.title or src.url}]({src.url}){date_suffix}")

    if report.search_queries_executed:
        lines.extend(["", "## Search Queries Executed"])
        for query in report.search_queries_executed:
            lines.append(f"- `{query}`")

    return "\n".join(lines)


def format_strategies(report: ContentStrategyReport) -> str:
    lines = [f"# {report.research.topic}"]
    for i, strategy in enumerate(report.strategies, 1):
        lines.extend(["", f"## {i}. {strategy.storytelling_angle}", "", f"**Hook** {strategy.hook}", ""])
        for j, beat in enumerate(strategy.narrative_structure, 1):
            lines.append(f"{j}. **{beat.stage}** {beat.description} ({', '.join(beat.finding_ids)})")
    lines.extend(["", "## Verified findings"])
    for i, finding in enumerate(report.research.key_findings, 1):
        lines.append(f"- **F{i}** {finding.claim} {finding.supporting_evidence}")
    return "\n".join(lines)


def review_script(draft: ScriptDraft) -> Decision:
    strategy = draft.strategy
    lines = [f"Draft {draft.attempt} | Strategy {draft.strategy_id} - {strategy.storytelling_angle}"]
    lines.extend(f"{beat.stage} - {beat.description}" for beat in strategy.narrative_structure)
    lines.extend(["", draft.script])
    print("\n".join(lines), file=sys.stderr)
    required = draft.attempt >= MAX_UNGUIDED_DRAFTS
    options = ["approve [y]", "revise with directions [d]"]
    if not required:
        options.append("regenerate [r]")
    if draft.remaining_strategies:
        options.append("next strategy [n]")
    options.append("cancel [q]")
    if required:
        print("Directions are required for every further draft.", file=sys.stderr)
    while True:
        print("\n" + ", ".join(options) + "? ", end="", file=sys.stderr, flush=True)
        answer = sys.stdin.readline()
        choice = answer.strip().lower()
        if not answer or choice in ("q", "quit", "cancel"):
            return "cancel"
        if choice in ("y", "yes", "approve"):
            return "approve"
        switch = choice in ("n", "no", "reject", "next")
        if switch and not draft.remaining_strategies:
            print("No unused strategies remain. Revise this script or cancel.", file=sys.stderr)
            continue
        regenerate = choice in ("r", "regenerate")
        if not required and (switch or regenerate):
            return "reject" if switch else "regenerate"
        if not (switch or regenerate or choice in ("d", "revise")):
            continue
        while True:
            print("What should change? [q to cancel] ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "q":
                return "cancel"
            if line.strip():
                return Revision(direction=line, next_strategy=switch)
            print("Please enter a direction.", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = AgentConfig.from_env(
        model=args.model,
        search_depth=args.depth,
        search_topic=args.search_topic,
        max_search_results=args.max_results,
        max_iterations=args.max_iterations,
    )
    agent = TopicSearchAgent(config=config)

    try:
        if args.script:
            # Keep provider diagnostics and unapproved previews out of redirected output.
            with redirect_stdout(sys.stderr):
                report = ScriptWriterAgent(ContentStrategistAgent(agent)).run(
                    args.topic, instructions=args.instructions, audience=args.audience,
                    platform=args.platform, review=review_script,
                )
            if report is None:
                print("No script approved.", file=sys.stderr)
                return 2
        elif args.strategy:
            report = ContentStrategistAgent(agent).run(
                args.topic, args.instructions, audience=args.audience, platform=args.platform
            )
        else:
            report = agent.run(topic=args.topic, instructions=args.instructions)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        if isinstance(report, ScriptDraft):
            output = report.script
        elif isinstance(report, ContentStrategyReport):
            output = format_strategies(report)
        else:
            output = format_report(report)
        try:
            print(output)
        except UnicodeEncodeError:
            sys.stdout.buffer.write((output + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
