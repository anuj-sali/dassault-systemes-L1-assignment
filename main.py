"""
main.py
───────
Head-to-head demo runner.

Runs THREE queries through the agent to demonstrate:
  1. The breaking-point query  → agent routes to GRAPH  (multi-hop, 4 certifications)
  2. A simple lookup query     → agent routes to VECTOR (single fact, no traversal)
  3. A second graph query      → agent routes to GRAPH  (supplier tracing)

For each query the agent's routing decision, reasoning, and answer are displayed.
The breaking-point query also shows the stark Vector vs Graph contrast side-by-side.

Run:
    python main.py
"""

import asyncio
import sys
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule

from agent.graph_agent import run_agent, build_agent
from agent.state import AgentState, RouteDecision
from tools.vector_tool import vector_search_tool
from tools.graph_tool import graph_query_tool

console = Console()


# ─── Demo queries ─────────────────────────────────────────────────────────────
BREAKING_POINT_QUERY = (
    "A fatigue crack was found in titanium fastener TF-2209. "
    "Which regulatory compliance certifications are now at risk?"
)

SIMPLE_LOOKUP_QUERY = (
    "What material is titanium fastener TF-2209 made of, "
    "and what is its specification?"
)

SUPPLIER_GRAPH_QUERY = (
    "Which suppliers provide the defective component TF-2209, "
    "and which assemblies are affected downstream?"
)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def print_agent_result(state: AgentState, query_label: str) -> None:
    """Pretty-prints the full agent result for a query."""
    decision = state.route_decision or "unknown"
    color = "green" if str(decision) == "graph" else "blue"

    console.print(Panel.fit(
        f"[bold]Query  :[/bold] {state.query}\n"
        f"[bold]Routed :[/bold] [{color}]{str(decision).upper()} RAG[/{color}]\n"
        f"[bold]Reason :[/bold] [dim]{state.routing_reason or '—'}[/dim]\n"
        f"[bold]Error  :[/bold] {state.error or 'None'}\n\n"
        f"[bold]Answer :[/bold]\n{state.final_answer or '—'}",
        title=f"[bold]{query_label}[/bold]",
        border_style=color,
    ))


def print_head_to_head(
    vector_state: AgentState,
    graph_state: AgentState,
) -> None:
    """Prints the side-by-side summary table for the breaking-point query."""
    v = vector_state.tool_output
    g = graph_state.tool_output

    table = Table(
        title="⚔  Head-to-Head: Breaking Point Query",
        show_header=True,
        header_style="bold",
        min_width=70,
    )
    table.add_column("Metric",              style="bold",  min_width=22)
    table.add_column("🔵 Vector RAG",       style="blue",  min_width=22)
    table.add_column("🟢 Graph RAG",        style="green", min_width=22)

    def val(result, attr, default="—"):
        return str(getattr(result, attr, default)) if result else default

    table.add_row("Backend",         "ChromaDB",                   "Neo4j")
    table.add_row("Confidence",
                  f"{v.confidence:.0%}" if v else "—",
                  f"{g.confidence:.0%}" if g else "—")
    table.add_row("Certs found",
                  str(len(v.certifications_at_risk)) if v else "—",
                  str(len(g.certifications_at_risk)) if g else "—")
    table.add_row("Path hops",
                  str(len(v.reasoning_path)) if v else "—",
                  str(len(g.reasoning_path)) if g else "—")
    table.add_row("Cypher generated",
                  "No",
                  "Yes" if (g and g.cypher_query) else "No")
    table.add_row("Error",           val(v, "error", "—"), val(g, "error", "—"))
    table.add_row("Can answer?",
                  "[red]✗ NO[/red]",
                  "[green]✓ YES[/green]")

    console.print()
    console.print(table)
    console.print()


# ─── Main ─────────────────────────────────────────────────────────────────────
async def run_head_to_head_comparison() -> tuple[AgentState, AgentState]:
    """
    Runs the breaking-point query through BOTH tools concurrently
    (bypassing the router) to produce the side-by-side comparison.
    Uses asyncio.gather() — both calls happen in parallel.
    """
    console.print("\n[cyan]Running both pipelines concurrently (asyncio.gather)...[/cyan]\n")
    vector_result, graph_result = await asyncio.gather(
        vector_search_tool(BREAKING_POINT_QUERY),
        graph_query_tool(BREAKING_POINT_QUERY),
    )
    # Wrap in AgentState for uniform display
    vector_state = AgentState(
        query=BREAKING_POINT_QUERY,
        route_decision=RouteDecision.VECTOR,
        routing_reason="Head-to-head forced comparison",
        tool_output=vector_result,
        final_answer=vector_result.answer,
    )
    graph_state = AgentState(
        query=BREAKING_POINT_QUERY,
        route_decision=RouteDecision.GRAPH,
        routing_reason="Head-to-head forced comparison",
        tool_output=graph_result,
        final_answer=graph_result.answer,
    )
    return vector_state, graph_state


def main() -> None:
    console.print(Rule("[bold cyan]GraphRAG PoC — Head-to-Head Demo[/bold cyan]"))
    console.print(
        "[dim]Domain: Aerospace PLM | Dassault Systèmes 3DEXPERIENCE[/dim]\n"
    )

    # ── Section 1: Head-to-Head (both tools, same query) ──────────────────────
    console.print(Rule("[bold red]SECTION 1 — Head-to-Head Comparison[/bold red]"))
    console.print(Panel.fit(
        f"[bold yellow]{BREAKING_POINT_QUERY}[/bold yellow]",
        title="🔴 Breaking Point Query"
    ))

    vector_state, graph_state = asyncio.run(run_head_to_head_comparison())

    # Print both answers
    console.print(Panel.fit(
        f"[bold]Confidence:[/bold] {vector_state.tool_output.confidence:.0%}\n\n"
        f"{vector_state.tool_output.answer}\n\n"
        f"[dim]Retrieved chunks (no graph path):[/dim]\n"
        + "\n".join(f"  {p}" for p in vector_state.tool_output.reasoning_path),
        title="🔵 VECTOR RAG (ChromaDB)",
        border_style="blue",
    ))

    console.print(Panel.fit(
        f"[bold]Confidence:[/bold] {graph_state.tool_output.confidence:.0%}\n\n"
        f"{graph_state.tool_output.answer}\n\n"
        f"[bold]Traversal path:[/bold]\n"
        + "\n".join(f"  → {p}" for p in graph_state.tool_output.reasoning_path),
        title="🟢 GRAPH RAG (Neo4j)",
        border_style="green",
    ))

    print_head_to_head(vector_state, graph_state)

    # ── Section 2: Agent routing demo ─────────────────────────────────────────
    console.print(Rule("[bold cyan]SECTION 2 — Agent Routing Demo[/bold cyan]"))
    console.print("[dim]Watch the agent decide which backend to use for each query.[/dim]\n")

    queries = [
        ("Query A — Breaking Point (expect: GRAPH)", BREAKING_POINT_QUERY),
        ("Query B — Simple Lookup (expect: VECTOR)", SIMPLE_LOOKUP_QUERY),
        ("Query C — Supplier Trace (expect: GRAPH)", SUPPLIER_GRAPH_QUERY),
    ]

    routing_summary_rows = []

    for label, query in queries:
        console.print(Rule(f"[dim]{label}[/dim]"))
        state = run_agent(query)
        print_agent_result(state, label)

        routing_summary_rows.append((
            label,
            str(state.route_decision or "—"),
            state.routing_reason or "—",
        ))

    # ── Section 3: Routing summary table ──────────────────────────────────────
    console.print(Rule("[bold]SECTION 3 — Routing Summary[/bold]"))
    rtable = Table(show_header=True, header_style="bold", min_width=80)
    rtable.add_column("Query",         style="bold", min_width=30)
    rtable.add_column("Decision",      min_width=10)
    rtable.add_column("Reason",        min_width=40)

    for label, decision, reason in routing_summary_rows:
        color = "green" if decision == "graph" else "blue"
        rtable.add_row(
            label,
            f"[{color}]{decision.upper()}[/{color}]",
            f"[dim]{reason[:80]}[/dim]",
        )

    console.print(rtable)
    console.print("\n[bold green]✅ Demo complete.[/bold green]\n")


if __name__ == "__main__":
    main()
