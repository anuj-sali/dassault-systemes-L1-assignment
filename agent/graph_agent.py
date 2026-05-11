"""
agent/graph_agent.py
────────────────────
LangGraph state machine — the full ReAct agent pipeline.

Node flow:
  [START]
     │
     ▼
  [router_node]         ← decides: "vector" or "graph"
     │
     ├── "graph"  ──►  [graph_node]    ← async: Cypher gen → Neo4j → synthesis
     │
     └── "vector" ──►  [vector_node]   ← async: embed → ChromaDB → synthesis
                                │
                                ▼
                         [validator_node]  ← Pydantic v2 validates QueryResult
                                │          ← retries once if validation fails
                                ▼
                            [format_node]  ← formats final answer for display
                                │
                                ▼
                             [END]

State: AgentState (Pydantic v2) — validated at every node transition.
Async:  graph_node and vector_node use asyncio; the sync LangGraph wrapper
        calls asyncio.run() so the graph itself stays compatible with
        LangGraph's synchronous StateGraph API.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.panel import Panel

from agent.state import AgentState, QueryResult, RouteDecision
from agent.router import router_node
from tools.vector_tool import vector_search_tool
from tools.graph_tool import graph_query_tool

console = Console()


# ─── Node: graph retrieval ────────────────────────────────────────────────────
def graph_node(state: AgentState) -> AgentState:
    """
    Calls the async graph_query_tool and stores the validated QueryResult
    in AgentState. Uses asyncio.run() to bridge sync LangGraph ↔ async tool.
    """
    console.print("[dim cyan]  ⚙ [graph_node] Running Neo4j traversal...[/dim cyan]")
    result: QueryResult = asyncio.run(graph_query_tool(state.query))

    return AgentState(
        query=state.query,
        route_decision=state.route_decision,
        routing_reason=state.routing_reason,
        tool_output=result,
        final_answer=None,
        error=result.error,
    )


# ─── Node: vector retrieval ───────────────────────────────────────────────────
def vector_node(state: AgentState) -> AgentState:
    """
    Calls the async vector_search_tool and stores the validated QueryResult.
    """
    console.print("[dim blue]  ⚙ [vector_node] Running ChromaDB search...[/dim blue]")
    result: QueryResult = asyncio.run(vector_search_tool(state.query))

    return AgentState(
        query=state.query,
        route_decision=state.route_decision,
        routing_reason=state.routing_reason,
        tool_output=result,
        final_answer=None,
        error=result.error,
    )


# ─── Node: Pydantic v2 validator ─────────────────────────────────────────────
def validator_node(state: AgentState) -> AgentState:
    """
    Validates the tool_output against the QueryResult schema.
    If validation fails (e.g. missing required fields, wrong types),
    attempts one retry with the opposite tool before failing gracefully.

    This is the Pydantic guardrail that protects the system from
    LLM hallucinations or schema mismatches leaking into the final answer.
    """
    console.print("[dim yellow]  ⚙ [validator_node] Validating schema...[/dim yellow]")

    if state.tool_output is None:
        # No output at all — retry with graph as fallback
        console.print("[yellow]  ⚠ validator: tool_output is None — retrying with graph[/yellow]")
        result = asyncio.run(graph_query_tool(state.query))
        return AgentState(
            query=state.query,
            route_decision=state.route_decision,
            routing_reason=state.routing_reason,
            tool_output=result,
            final_answer=None,
            error=result.error,
        )

    try:
        # Re-validate by round-tripping through Pydantic v2
        # (catches any fields that slipped through without validation)
        validated = QueryResult.model_validate(state.tool_output.model_dump())

        console.print(
            f"[green]  ✓ validator: schema valid "
            f"(source={validated.source}, confidence={validated.confidence:.0%})[/green]"
        )
        return AgentState(
            query=state.query,
            route_decision=state.route_decision,
            routing_reason=state.routing_reason,
            tool_output=validated,
            final_answer=None,
            error=None,
        )

    except Exception as exc:
        console.print(f"[red]  ✗ validator: schema validation failed — {exc}[/red]")
        return AgentState(
            query=state.query,
            route_decision=state.route_decision,
            routing_reason=state.routing_reason,
            tool_output=state.tool_output,
            final_answer=None,
            error=f"Schema validation failed: {exc}",
        )


# ─── Node: format final answer ────────────────────────────────────────────────
def format_node(state: AgentState) -> AgentState:
    """
    Formats the validated tool_output into a clean final_answer string
    that can be displayed directly to the user.
    Also prints a rich summary panel to the terminal.
    """
    console.print("[dim]  ⚙ [format_node] Formatting final answer...[/dim]")

    if state.error or state.tool_output is None:
        final = f"❌ Agent pipeline error: {state.error or 'No output produced.'}"
        return AgentState(**{**state.model_dump(), "final_answer": final})

    out = state.tool_output
    lines = [
        f"Source      : {out.source.upper()} RAG",
        f"Confidence  : {out.confidence:.0%}",
        f"Route reason: {state.routing_reason or '—'}",
        "",
        "Answer:",
        out.answer,
    ]

    if out.certifications_at_risk:
        lines += ["", "Certifications at risk:"]
        for cert in out.certifications_at_risk:
            lines.append(
                f"  ⚠ [{cert.risk_level}] {cert.standard} — {cert.authority}"
            )

    if out.reasoning_path:
        lines += ["", "Traversal path:"]
        for i, step in enumerate(out.reasoning_path):
            lines.append(f"  {'→' if i > 0 else ' '} {step}")

    if out.cypher_query:
        lines += ["", f"Cypher executed:\n{out.cypher_query}"]

    final_answer = "\n".join(lines)
    return AgentState(**{**state.model_dump(), "final_answer": final_answer})


# ─── Conditional edge: router → tool ─────────────────────────────────────────
def route_to_tool(state: AgentState) -> Literal["graph_node", "vector_node"]:
    """
    Conditional edge function. LangGraph calls this after router_node
    to decide which tool node to activate next.
    """
    decision = state.route_decision

    if decision == RouteDecision.GRAPH or decision == "graph":
        console.print(
            f"[bold cyan]  ⇒ Routing to: GRAPH[/bold cyan] "
            f"[dim]({state.routing_reason})[/dim]"
        )
        return "graph_node"

    console.print(
        f"[bold blue]  ⇒ Routing to: VECTOR[/bold blue] "
        f"[dim]({state.routing_reason})[/dim]"
    )
    return "vector_node"


# ─── Build the LangGraph state machine ───────────────────────────────────────
def build_agent() -> StateGraph:
    """
    Constructs and compiles the LangGraph StateGraph.

    Graph topology:
      router_node
          ├─[graph]──► graph_node ──► validator_node ──► format_node ──► END
          └─[vector]─► vector_node ─► validator_node ──► format_node ──► END
    """
    # AgentState is a Pydantic v2 model — LangGraph accepts it as the state schema
    builder = StateGraph(AgentState)

    # ── Add nodes ─────────────────────────────────────────────────────────────
    builder.add_node("router_node",    router_node)
    builder.add_node("graph_node",     graph_node)
    builder.add_node("vector_node",    vector_node)
    builder.add_node("validator_node", validator_node)
    builder.add_node("format_node",    format_node)

    # ── Entry point ───────────────────────────────────────────────────────────
    builder.set_entry_point("router_node")

    # ── Conditional edge: router → tool ───────────────────────────────────────
    builder.add_conditional_edges(
        "router_node",
        route_to_tool,
        {
            "graph_node":  "graph_node",
            "vector_node": "vector_node",
        },
    )

    # ── Linear edges: tool → validator → format → END ─────────────────────────
    builder.add_edge("graph_node",     "validator_node")
    builder.add_edge("vector_node",    "validator_node")
    builder.add_edge("validator_node", "format_node")
    builder.add_edge("format_node",    END)

    return builder.compile()


# ─── Public run function ──────────────────────────────────────────────────────
def run_agent(query: str) -> AgentState:
    """
    Runs the full agent pipeline for a single query.
    Returns the final AgentState with final_answer populated.
    """
    agent = build_agent()

    console.print(Panel.fit(
        f"[bold yellow]{query}[/bold yellow]",
        title="🤖 Agent Query"
    ))

    initial_state = AgentState(query=query)

    # LangGraph invoke — passes state through the graph node by node
    final_state_dict = agent.invoke(initial_state)

    # LangGraph returns a dict — reconstruct AgentState for type safety
    if isinstance(final_state_dict, dict):
        return AgentState(**final_state_dict)
    return final_state_dict
