"""
test_tools.py
─────────────
Quick integration test for Phase 2 tools.
Runs the breaking-point query through BOTH tools concurrently using asyncio.gather()
and prints a side-by-side comparison.

Run from the project root:
    python test_tools.py
"""

import asyncio
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tools.vector_tool import vector_search_tool
from tools.graph_tool import graph_query_tool
from agent.state import QueryResult

console = Console()

BREAKING_POINT_QUERY = (
    "A fatigue crack was found in titanium fastener TF-2209. "
    "Which regulatory compliance certifications are now at risk?"
)


def _print_result(result: QueryResult, title: str, color: str) -> None:
    console.print(Panel.fit(
        f"[bold]Source:[/bold] {result.source}\n"
        f"[bold]Confidence:[/bold] {result.confidence:.0%}\n"
        f"[bold]Error:[/bold] {result.error or 'None'}\n\n"
        f"[bold]Answer:[/bold]\n{result.answer}",
        title=f"[bold {color}]{title}[/bold {color}]",
    ))

    if result.reasoning_path:
        console.print(f"  [bold]Reasoning path:[/bold]")
        for step in result.reasoning_path:
            console.print(f"    → {step}")

    if result.certifications_at_risk:
        console.print(f"\n  [bold]Certifications at risk:[/bold]")
        for cert in result.certifications_at_risk:
            lvl_color = "red" if cert.risk_level == "CRITICAL" else "yellow"
            console.print(
                f"    [{lvl_color}]⚠[/{lvl_color}] {cert.standard} "
                f"({cert.authority}) — [{lvl_color}]{cert.risk_level}[/{lvl_color}]"
            )

    if result.cypher_query:
        console.print(f"\n  [bold]Cypher executed:[/bold]\n  [dim]{result.cypher_query}[/dim]")

    console.print()


async def main():
    console.print(Panel.fit(
        f"[bold yellow]{BREAKING_POINT_QUERY}[/bold yellow]",
        title="🔴 Breaking Point Query"
    ))
    console.print("\n[cyan]Running both tools concurrently via asyncio.gather()...[/cyan]\n")

    # Both tools run concurrently — this is the asyncio.gather() demo moment
    vector_result, graph_result = await asyncio.gather(
        vector_search_tool(BREAKING_POINT_QUERY),
        graph_query_tool(BREAKING_POINT_QUERY),
    )

    # ── Results ───────────────────────────────────────────────────────────────
    _print_result(vector_result, "🔵 VECTOR RAG (ChromaDB)", "blue")
    _print_result(graph_result,  "🟢 GRAPH RAG (Neo4j)",    "green")

    # ── Summary table ─────────────────────────────────────────────────────────
    table = Table(title="Head-to-Head Summary", show_header=True, header_style="bold")
    table.add_column("Metric",              style="bold")
    table.add_column("Vector RAG",          style="blue")
    table.add_column("Graph RAG",           style="green")

    table.add_row("Source",             vector_result.source,       graph_result.source)
    table.add_row("Confidence",         f"{vector_result.confidence:.0%}", f"{graph_result.confidence:.0%}")
    table.add_row("Certs found",        str(len(vector_result.certifications_at_risk)), str(len(graph_result.certifications_at_risk)))
    table.add_row("Path hops",          str(len(vector_result.reasoning_path)),         str(len(graph_result.reasoning_path)))
    table.add_row("Cypher generated",   "No",                        "Yes" if graph_result.cypher_query else "No")
    table.add_row("Error",              vector_result.error or "—",  graph_result.error or "—")

    console.print(table)


if __name__ == "__main__":
    asyncio.run(main())
