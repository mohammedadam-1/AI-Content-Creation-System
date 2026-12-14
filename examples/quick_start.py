"""Quick-start examples for running the TopicSearchAgent."""

from __future__ import annotations

from pydantic import BaseModel, Field

from search_agent import AgentConfig, TopicSearchAgent


class ComparisonSummary(BaseModel):
    """Example custom Pydantic structured output."""

    topic: str
    summary: str
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


def run_default_groq_example() -> None:
    """Run with default Groq Cloud model (`groq/llama-3.3-70b-versatile`)."""
    agent = TopicSearchAgent()
    report = agent.run("Current state of open-weight reasoning models")
    print(report.model_dump_json(indent=2))


def run_custom_schema_example() -> None:
    """Run with a custom Pydantic output model and a different LiteLLM model."""
    config = AgentConfig.from_env(model="groq/openai/gpt-oss-120b")
    agent = TopicSearchAgent(config=config)
    result = agent.run(
        "Compare DuckDB and SQLite for local analytical workloads",
        response_model=ComparisonSummary,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    run_default_groq_example()
