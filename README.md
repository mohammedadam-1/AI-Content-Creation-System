# LangGraph + Tavily + LiteLLM Topic Search Agent

A flexible, production-ready AI research agent that searches any topic using **Tavily** as a web-search tool, routes LLM calls through **LiteLLM** (defaulting to **Groq Cloud** models), and returns validated **Pydantic** structured outputs.

## Script writer and human approval

```powershell
$env:PYTHONPATH="src"
py -m search_agent "Why does Mars look red?" --script --audience "Students" --platform "YouTube"
```

After research and verification, the strategist creates three options. The writer ranks each complete angle, hook and narrative together, then writes the strongest option first. Review the preview in the terminal. Enter `y` to approve, `r` to regenerate the current script without entering directions, `d` to describe changes, `n` to select the next unused strategy, or `q` to cancel. Directed revisions can change the hook as well as the body.

The initial draft counts as attempt one. Starting with draft four, each new draft requires fresh, nonblank directions, including when switching strategies. After all three strategies have been tried, you can still revise the current one. Approval and cancellation remain available at every review. Only approved output goes to stdout. Add `--json` to include the strategy, topic and script. Cancellation or closed input leaves stdout empty and returns exit code 2.

LangGraph pauses at the human review node using an in-memory checkpoint. Keep the process open while reviewing. Rejection reuses verified research and skips previously shown choices. No script is published. Check factual wording during review because verification covers the research findings before drafting.

## Content strategist

Use `--strategy` to generate three storytelling options after mandatory research and fact-checking.

```powershell
$env:PYTHONPATH="src"
py -m search_agent "Why does Mars look red?" --strategy --audience "Science students" --platform "YouTube"
```

Add `--json` for the verified research report and three strategies. Without audience or platform options the brief targets a general audience across platforms. Omit `--strategy` for research alone.

```python
from search_agent import ContentStrategistAgent

report = ContentStrategistAgent().run("Why does Mars look red?", audience="Science students")
for option in report.strategies:
    print(option.storytelling_angle, option.hook)
    for beat in option.narrative_structure:
        print(beat.stage, beat.description, beat.finding_ids)
```

The LangGraph subgraph generates angles, hooks, then ordered narratives in three model calls before retries. It has no search tools. Each beat references at least one verified finding. F1 identifies the first entry in `research.key_findings`, F2 the second, and so on. Validation checks reference IDs and rejects duplicate angle or hook text. Review the creative framing and evidence before choosing a strategy. No strategy is selected or published automatically.

## Workflow

LangGraph controls each research run. The compiled graph is reused, and each invocation starts with fresh in-memory state. No external state service is required.

```mermaid
flowchart LR
    Start --> research
    research -->|tool calls| search
    research -->|no calls| synthesize
    search -->|rounds remaining| research
    search -->|limit reached| synthesize
    synthesize --> prepare_query
    subgraph fact_check[Fact checker]
        prepare_query --> verification_search
        verification_search --> verify_finding
        verify_finding -->|supported and more findings| prepare_query
    end
    fact_check -->|all supported| End
    fact_check -->|failed and restarts remain| Reset[Clear research state]
    Reset --> research
    fact_check -->|limit reached| Error
```

Each research round counts one model decision. The search node executes all requested tools in order, including on the last round. Synthesis runs without tools and validates the report with Pydantic.

Both the CLI and Python API require fact checking. Each distinct verification query gets one Tavily search per research attempt. Every finding gets its own boolean verdict. The checker merges excerpts from duplicate URLs into one source per verdict, ignoring fragments, trailing slashes and common tracking parameters. A restart clears both caches. Custom response models are checked as one document. A fresh search may return the same sources. The checker stops at the first unsupported finding. Failed verification, invalid verdicts and empty finding lists restart research with the original topic and instructions. After two restarts by default (`AgentConfig.max_research_restarts`), the workflow raises an error without returning a report. API failures can also stop the run. Each attempt consumes additional API usage.

`run_with_trace()` includes the total attempt count in `attempts` and the successful attempt's verification searches in `verification_queries`. Research queries and sources remain separate from verification searches.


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
