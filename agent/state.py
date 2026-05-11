"""
agent/state.py
──────────────
All Pydantic v2 models used across the GraphRAG PoC.

These are the "guardrails" — every tool output and agent state
is validated against these schemas. LangGraph passes AgentState
between nodes; tools always return QueryResult.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Enums ────────────────────────────────────────────────────────────────────

class RouteDecision(str, Enum):
    """Which retrieval backend the router chose."""
    VECTOR = "vector"
    GRAPH  = "graph"


class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH     = "HIGH"
    MEDIUM   = "MEDIUM"
    LOW      = "LOW"


# ─── Tool Output Models ───────────────────────────────────────────────────────

class CertificationRisk(BaseModel):
    """A single certification identified as at-risk."""
    standard:       str       = Field(..., description="Certification name / standard code")
    authority:      str       = Field(..., description="Issuing regulatory body")
    risk_level:     RiskLevel = Field(..., description="CRITICAL / HIGH / MEDIUM / LOW")
    scope:          str       = Field(..., description="What this certification governs")


class QueryResult(BaseModel):
    """
    Structured output returned by BOTH the vector tool and the graph tool.
    Pydantic v2 ensures the LLM/retrieval output always matches this schema
    before it enters the LangGraph state — no hallucinated fields can leak through.
    """
    source:           Literal["vector", "graph"] = Field(
        ..., description="Which backend produced this result"
    )
    answer:           str = Field(
        ..., description="Human-readable final answer to the user's query"
    )
    confidence:       float = Field(
        ..., ge=0.0, le=1.0,
        description="Confidence score 0.0–1.0"
    )
    reasoning_path:   list[str] = Field(
        default_factory=list,
        description="Hop-by-hop traversal path, e.g. ['TF-2209', 'Wing Spar', ...]"
    )
    certifications_at_risk: list[CertificationRisk] = Field(
        default_factory=list,
        description="Structured list of certifications flagged as at-risk"
    )
    cypher_query:     str | None = Field(
        None,
        description="Cypher query executed (graph tool only)"
    )
    raw_chunks:       list[str] = Field(
        default_factory=list,
        description="Top-k retrieved text chunks (vector tool only)"
    )
    error:            str | None = Field(
        None,
        description="Error message if retrieval failed"
    )

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 4)

    @field_validator("reasoning_path")
    @classmethod
    def path_must_be_strings(cls, v: list) -> list[str]:
        return [str(item) for item in v]

    @model_validator(mode="after")
    def graph_must_have_cypher_or_error(self) -> "QueryResult":
        """Graph results should always include the Cypher that was run."""
        if self.source == "graph" and not self.cypher_query and not self.error:
            raise ValueError("Graph QueryResult must include cypher_query unless error is set")
        return self


# ─── LangGraph Agent State ────────────────────────────────────────────────────

class AgentState(BaseModel):
    """
    The state object passed between every node in the LangGraph state machine.
    LangGraph serialises/deserialises this at each edge — Pydantic v2 validates
    every transition, so no malformed state can propagate through the graph.
    """
    # Input
    query:           str = Field(..., description="The user's original question")

    # Router output
    route_decision:  RouteDecision | None = Field(
        None, description="Router's decision: 'vector' or 'graph'"
    )
    routing_reason:  str | None = Field(
        None, description="LLM's one-sentence rationale for the routing decision"
    )

    # Tool output
    tool_output:     QueryResult | None = Field(
        None, description="Validated result from the chosen retrieval tool"
    )

    # Final
    final_answer:    str | None = Field(
        None, description="Formatted answer ready to show the user"
    )
    error:           str | None = Field(
        None, description="Top-level error if the agent pipeline failed"
    )

    model_config = {"use_enum_values": True}


# ─── Router Decision Model (LLM structured output) ────────────────────────────

class RouterOutput(BaseModel):
    """
    Schema the router LLM call must return.
    Parsed directly from the LLM JSON response — Pydantic v2 rejects
    anything that doesn't match before it touches AgentState.
    """
    decision: RouteDecision = Field(
        ..., description="'graph' if multi-hop traversal needed, else 'vector'"
    )
    reason: str = Field(
        ..., max_length=300,
        description="One sentence: why this backend was chosen"
    )
    keywords_detected: list[str] = Field(
        default_factory=list,
        description="Trigger keywords found in the query that influenced the decision"
    )
