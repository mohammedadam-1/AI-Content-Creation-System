"""Tavily + LiteLLM topic search agent with Pydantic structured output."""

from search_agent.agent import AgentRunResult, TopicSearchAgent
from search_agent.config import DEFAULT_GROQ_MODEL, RECOMMENDED_GROQ_MODELS, AgentConfig
from search_agent.schemas import KeyFinding, SourceReference, TopicSearchReport
from search_agent.tools import TavilySearchInput, TavilySearchTool

from search_agent.strategist import ContentStrategistAgent, ContentStrategyReport

from search_agent.writer import Revision, ScriptDraft, ScriptWriterAgent

__all__ = [
    "Revision",
    "ScriptDraft",
    "ScriptWriterAgent",
    "ContentStrategistAgent",
    "ContentStrategyReport",
    "AgentConfig",
    "AgentRunResult",
    "DEFAULT_GROQ_MODEL",
    "KeyFinding",
    "RECOMMENDED_GROQ_MODELS",
    "SourceReference",
    "TavilySearchInput",
    "TavilySearchTool",
    "TopicSearchAgent",
    "TopicSearchReport",
]
