# LangGraph + Tavily + LiteLLM Topic Search Agent

A flexible, production-ready AI research agent that searches any topic using **Tavily** as a web-search tool, routes LLM calls through **LiteLLM** (defaulting to **Groq Cloud** models), and returns validated **Pydantic** structured outputs.

## Workflow

LangGraph controls each research run. The compiled graph is reused, and each invocation starts with fresh in-memory state. No external state service is required.

```mermaid
flowchart LR
    Start --> research
    research -->|tool calls| search
    research -->|no calls| synthesize
    search -->|rounds remaining| research
    search -->|limit reached| synthesize
    synthesize --> End
```

Each research round counts one model decision. The search node executes all requested tools in order, including on the last round. Synthesis runs without tools and validates the report with Pydantic. Format fallbacks and rate-limit retries stay local to model calls so they do not repeat completed searches.


The default model output contains only `topic` and `key_findings` (each with `claim` and `supporting_evidence`). Python adds `sources` and `search_queries_executed` from the search trace to the final report. Custom response models define their own fields.

## Features

- **Any-topic web search via Tavily**: Supports `basic` and `advanced` search depths, `general` / `news` / `finance` verticals, recency filters (`day`, `week`, `month`, `year`), and domain allow/deny filters.
- **Provider-agnostic LLM routing via LiteLLM**: Defaults to `groq/llama-3.3-70b-versatile`, with one-line switching to other Groq models (`groq/openai/gpt-oss-120b`, `groq/llama-3.1-8b-instant`) or any LiteLLM provider (`openai/...`, `anthropic/...`, `gemini/...`, `ollama/...`).
- **Pydantic v2 structured outputs**: Returns a validated [`TopicSearchReport`](src/search_agent/schemas.py) by default, or any custom `pydantic.BaseModel` subclass you pass.
- **Resilient structured decoding**: Tries strict `json_schema` output first and automatically falls back to `json_object` / prompted JSON with schema-validation retries for providers or models that don't support strict schemas.
- **Token limits**: The agent sends the full conversation without a token budget and leaves completion length to the provider. Model context windows, output limits and rate limits still apply. Tavily snippets default to 600 characters per result.

## Setup

1. Create and activate a virtual environment, then install the package:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

2. Configure API keys by copying `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set at minimum:
   - `GROQ_API_KEY` (for default Groq Cloud models)
   - `TAVILY_API_KEY` (for Tavily web search)

## Usage

### Python API (Default Groq Cloud Model)

```python
from search_agent import TopicSearchAgent

agent = TopicSearchAgent()  # defaults to groq/llama-3.3-70b-versatile
report = agent.run("What are the latest breakthroughs in solid-state batteries?")

print(report.topic)
for finding in report.key_findings:
    print("-", finding.claim)
```

### Custom Pydantic Structured Output

```python
from pydantic import BaseModel, Field
from search_agent import AgentConfig, TopicSearchAgent


class CompanyBrief(BaseModel):
    company: str
    headquarters: str
    recent_news: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


config = AgentConfig.from_env(model="groq/openai/gpt-oss-120b")
agent = TopicSearchAgent(config=config)
brief = agent.run("Anthropic", response_model=CompanyBrief)
print(brief.model_dump_json(indent=2))
```

### Switching Model Providers (LiteLLM)

Change `LLM_MODEL` in `.env` or pass `model=` to `AgentConfig`:

- **Groq Cloud (default)**: `groq/llama-3.3-70b-versatile`, `groq/openai/gpt-oss-120b`, `groq/llama-3.1-8b-instant`
- **OpenAI**: `openai/gpt-4o-mini` (requires `OPENAI_API_KEY`)
- **Anthropic**: `anthropic/claude-3-5-sonnet-latest` (requires `ANTHROPIC_API_KEY`)
- **Google Gemini**: `gemini/gemini-2.5-flash` (requires `GEMINI_API_KEY`)
- **Local Ollama**: `ollama/llama3.2`

### CLI

```powershell
python -m search_agent "Impact of EU AI Act on open-weight models"
python -m search_agent "Nvidia earnings summary" --search-topic finance --depth advanced --json
python -m search_agent "AI coding agents" --model groq/openai/gpt-oss-120b
```

## Running Tests

```powershell
pytest
```
