"""
agent/router.py
───────────────
ReAct routing node for the LangGraph agent.

Two-stage decision:
  Stage 1 — Fast keyword pre-filter (no LLM call needed)
             If strong graph-trigger keywords are detected → route to graph immediately.
  Stage 2 — LLM reasoning (only when keywords are ambiguous / absent)
             LLM receives the query + routing criteria and returns a RouterOutput JSON.

Both stages produce a validated RouterOutput (Pydantic v2).
The router never touches the retrieval backends — it only decides which one to use.
"""

from __future__ import annotations

import json
import os
import re

from openai import AzureOpenAI
from dotenv import load_dotenv

from agent.state import AgentState, RouteDecision, RouterOutput

load_dotenv()

LLM_DEPLOYMENT = os.getenv("AZUREOPENAI-MODEL", "gpt-4o")

_az_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
)


# ─── Keyword trigger lists ────────────────────────────────────────────────────
# GRAPH_TRIGGERS: queries that almost certainly need multi-hop traversal.
# If ANY of these appear → skip LLM call, route directly to graph.
GRAPH_TRIGGERS: list[str] = [
    # Relationship / impact tracing
    "at risk", "certifications at risk", "compliance at risk",
    "impact", "affected", "downstream", "upstream",
    "trace", "traceable", "traceability",
    "propagate", "propagation",
    "which assemblies", "which programs", "which aircraft",
    "path between", "depends on", "dependency",
    # Multi-hop language
    "transitively", "indirectly", "through",
    "all components", "all suppliers", "all certifications",
    # PLM-specific
    "bill of materials", "bom",
    "change order", "eco",
    "fatigue crack", "defect", "defective",
]

# VECTOR_TRIGGERS: queries that are clearly simple lookups / definitions.
# If ANY of these appear AND no graph trigger is present → skip LLM, route to vector.
VECTOR_TRIGGERS: list[str] = [
    "what is", "define", "describe", "explain",
    "who is", "when was", "where is",
    "specification", "material of", "weight of",
    "contact", "phone", "email",
    "supplier name", "supplier country",
]


# ─── Stage 1: keyword pre-filter ─────────────────────────────────────────────
def _keyword_route(query: str) -> RouterOutput | None:
    """
    Fast O(n) keyword scan. Returns a RouterOutput if confident,
    None if the query is ambiguous (falls through to LLM stage).
    """
    q_lower = query.lower()

    graph_hits = [kw for kw in GRAPH_TRIGGERS if kw in q_lower]
    vector_hits = [kw for kw in VECTOR_TRIGGERS if kw in q_lower]

    if graph_hits:
        return RouterOutput(
            decision=RouteDecision.GRAPH,
            reason=(
                f"Query contains relationship-traversal keywords: {graph_hits}. "
                "Multi-hop graph traversal required."
            ),
            keywords_detected=graph_hits,
        )

    if vector_hits and not graph_hits:
        return RouterOutput(
            decision=RouteDecision.VECTOR,
            reason=(
                f"Query contains simple lookup keywords: {vector_hits}. "
                "Semantic similarity search is sufficient."
            ),
            keywords_detected=vector_hits,
        )

    return None   # ambiguous — escalate to LLM


# ─── Stage 2: LLM reasoning ───────────────────────────────────────────────────
ROUTER_SYSTEM_PROMPT = """
You are a query router for an Aerospace PLM (Product Lifecycle Management) AI system.
You must decide whether a user query should be answered by:

  (A) GRAPH  — Neo4j graph database
      Use when: the query requires traversing relationships between entities
      (multi-hop reasoning), e.g. "which certifications are affected by this part?",
      "what assemblies use this component?", "trace the impact of this defect".

  (B) VECTOR — ChromaDB vector store
      Use when: the query is a simple factual lookup, definition, or semantic search
      that does NOT require joining multiple entities, e.g. "what material is TF-2209?",
      "describe the Wing Spar assembly", "who approved ECO-441?".

You must respond with ONLY a valid JSON object matching this exact schema:
{
  "decision": "graph" | "vector",
  "reason": "<one sentence explanation, max 200 chars>",
  "keywords_detected": ["<keyword1>", "<keyword2>"]
}

No preamble, no explanation, no markdown. Just the JSON object.
"""


def _llm_route(query: str) -> RouterOutput:
    """
    LLM-based routing. Called only when keyword pre-filter is inconclusive.
    Parses the LLM response into a validated RouterOutput (Pydantic v2).
    """
    response = _az_client.chat.completions.create(
        model=LLM_DEPLOYMENT,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user",   "content": f"Route this query: {query}"},
        ],
        temperature=0.0,
        max_tokens=150,
        response_format={"type": "json_object"},   # force JSON mode
    )

    raw = response.choices[0].message.content.strip()

    # Strip accidental fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
        return RouterOutput(**data)          # Pydantic v2 validates here
    except Exception as exc:
        # Fail-safe: if LLM output is malformed, default to graph
        # (better to over-use graph than miss a multi-hop query)
        return RouterOutput(
            decision=RouteDecision.GRAPH,
            reason=f"LLM router parse failed ({exc}); defaulting to graph for safety.",
            keywords_detected=[],
        )


# ─── Public router function ───────────────────────────────────────────────────
def route_query(query: str) -> RouterOutput:
    """
    Main entry point. Runs keyword pre-filter first;
    falls back to LLM reasoning only if needed.
    """
    result = _keyword_route(query)
    if result is not None:
        return result
    return _llm_route(query)


# ─── LangGraph node ───────────────────────────────────────────────────────────
def router_node(state: AgentState) -> AgentState:
    """
    LangGraph node. Receives AgentState, runs routing logic,
    returns updated AgentState with route_decision and routing_reason set.
    """
    router_output: RouterOutput = route_query(state.query)

    return AgentState(
        query=state.query,
        route_decision=RouteDecision(router_output.decision),
        routing_reason=router_output.reason,
        tool_output=None,
        final_answer=None,
        error=None,
    )
