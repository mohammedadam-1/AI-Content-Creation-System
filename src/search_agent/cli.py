"""Command-line interface for running the LiteLLM + Tavily topic search agent."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from search_agent.agent import TopicSearchAgent
from search_agent.config import DEFAULT_GROQ_MODEL, AgentConfig
from search_agent.schemas import TopicSearchReport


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
    return parser


def format_report(report: TopicSearchReport) -> str:
    """Render a TopicSearchReport as clean readable text."""
    lines = [
        f"# {report.topic}",
        f"Confidence: {report.confidence}",
        "",
        "## Executive Summary",
        report.executive_summary,
    ]

    if report.key_findings:
        lines.extend(["", "## Key Findings"])
        for idx, finding in enumerate(report.key_findings, start=1):
            lines.append(f"{idx}. **{finding.claim}**")
            lines.append(f"   {finding.supporting_evidence}")
            if finding.source_urls:
                lines.append(f"   Sources: {', '.join(finding.source_urls)}")

    if report.perspectives_or_nuances:
        lines.extend(["", "## Perspectives & Nuances"])
        for item in report.perspectives_or_nuances:
            lines.append(f"- {item}")

    if report.knowledge_gaps:
        lines.extend(["", "## Knowledge Gaps"])
        for gap in report.knowledge_gaps:
            lines.append(f"- {gap}")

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
        report = agent.run(topic=args.topic, instructions=args.instructions)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
