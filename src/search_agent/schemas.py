"""Pydantic schemas for Tavily search results and structured agent outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """A single web source retrieved during topic research."""

    title: str = Field(..., description="Title of the web page or article.")
    url: str = Field(..., description="Canonical URL of the source.")
    snippet: str = Field(..., description="Relevant excerpt or summary from the source.")
    published_date: str | None = Field(
        default=None,
        description="Publication date if available (e.g. YYYY-MM-DD).",
    )
    relevance_score: float | None = Field(
        default=None,
        description="Search relevance score returned by Tavily, if present.",
    )


class KeyFinding(BaseModel):
    """A verified factual finding or insight supported by one or more sources."""

    claim: str = Field(..., description="Concise statement of the key finding.")
    supporting_evidence: str = Field(
        ...,
        description="Concrete evidence, numbers, or context from retrieved sources.",
    )
    source_urls: list[str] = Field(
        default_factory=list,
        description="URLs of the sources that support this finding.",
    )


class TopicSearchReport(BaseModel):
    """Default structured research report returned by the TopicSearchAgent."""

    topic: str = Field(..., description="The original topic or question researched.")
    executive_summary: str = Field(
        ...,
        description="Clear, well-structured synthesis answering the topic thoroughly.",
    )
    key_findings: list[KeyFinding] = Field(
        default_factory=list,
        description="Core findings backed by retrieved web sources.",
    )
    perspectives_or_nuances: list[str] = Field(
        default_factory=list,
        description="Important caveats, competing viewpoints, or nuances.",
    )
    knowledge_gaps: list[str] = Field(
        default_factory=list,
        description="Areas where available sources were incomplete, uncertain, or conflicting.",
    )
    search_queries_executed: list[str] = Field(
        default_factory=list,
        description="Web search queries executed during this research run.",
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Deduplicated list of sources consulted during research.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Overall confidence in the report based on source quality and consensus.",
    )
