"""
tools/graph_tool.py
───────────────────
Async GraphRAG tool using Neo4j + Azure OpenAI (gpt-4o).

Flow:
  1. LLM generates a Cypher query from the user's natural language question
     (using the graph schema as context in the system prompt)
  2. Cypher is executed against local Neo4j
  3. LLM synthesises a structured answer from the raw graph records
  4. Returns a validated QueryResult with the full hop-by-hop reasoning path

This is the tool that WINS the breaking-point query.
"""

from __future__ import annotations

import asyncio
import json
import os
import re

from neo4j import AsyncGraphDatabase, AsyncDriver
from openai import AzureOpenAI
from dotenv import load_dotenv

from agent.state import CertificationRisk, QueryResult, RiskLevel

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
LLM_DEPLOYMENT = os.getenv("AZUREOPENAI-MODEL", "gpt-4o")

_az_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
)

# ─── Graph schema context (injected into the LLM system prompt) ───────────────
GRAPH_SCHEMA = """
You are an expert Neo4j Cypher query writer for an Aerospace PLM database.

NODE LABELS and KEY PROPERTIES:
  (:Component)       { id, name, material, type, status }
  (:SubAssembly)     { id, name, description, zone }
  (:Assembly)        { id, name, description, weight_kg }
  (:AircraftProgram) { id, name, manufacturer, status }
  (:Certification)   { id, standard, authority, scope, risk_level }
  (:Supplier)        { id, name, country, tier }
  (:ECO)             { id, title, date, reason, status, impact }
  (:Engineer)        { id, name, department, level }

RELATIONSHIPS:
  (:Component)-[:USED_IN]->(:SubAssembly)
  (:SubAssembly)-[:PART_OF]->(:Assembly)
  (:Assembly)-[:BELONGS_TO]->(:AircraftProgram)
  (:AircraftProgram)-[:MUST_COMPLY_WITH]->(:Certification)
  (:Component)-[:SUPPLIED_BY]->(:Supplier)
  (:Component)-[:MODIFIED_BY]->(:ECO)
  (:ECO)-[:APPROVED_BY]->(:Engineer)

CRITICAL LOOKUP RULES:
- Components are ALWAYS looked up by their `id` property, NOT by `name` or `material`.
  CORRECT:   MATCH (c:Component {id: 'TF-2209'})
  INCORRECT: MATCH (c:Component {name: 'TF-2209'})
  INCORRECT: MATCH (c:Component {name: 'TF-2209', material: 'titanium'})
- When a question mentions a part number like "TF-2209", "AL-5501", "HB-1101" — that IS the `id`.
- Never filter on `material` or `type` unless explicitly asked.
- Always use MATCH, not OPTIONAL MATCH, unless a relationship is truly optional.
- Always RETURN named aliases (e.g. cert.standard AS certification_at_risk).
- For multi-hop traversal queries, chain all relationships in a single MATCH clause.
- Return ONLY the raw Cypher query — no explanation, no markdown fences, no comments.
- For traversal queries, ALWAYS return the intermediate node names (component, sub_assembly, assembly, aircraft_program) as named columns — never return only the terminal node (cert). The full path columns are required.

EXAMPLE — "Which certifications are at risk if TF-2209 is defective?":
MATCH (c:Component {id: 'TF-2209'})
      -[:USED_IN]->(sa:SubAssembly)
      -[:PART_OF]->(a:Assembly)
      -[:BELONGS_TO]->(ap:AircraftProgram)
      -[:MUST_COMPLY_WITH]->(cert:Certification)
RETURN c.name          AS component,
       sa.name         AS sub_assembly,
       a.name          AS assembly,
       ap.name         AS aircraft_program,
       cert.standard   AS certification_at_risk,
       cert.authority  AS regulatory_body,
       cert.scope      AS scope,
       cert.risk_level AS risk_level
ORDER BY cert.risk_level
"""

# ─── Cypher generation ────────────────────────────────────────────────────────
def _generate_cypher(query: str) -> str:
    """Ask the LLM to write a Cypher query for the user's natural language question."""
    response = _az_client.chat.completions.create(
        model=LLM_DEPLOYMENT,
        messages=[
            {"role": "system", "content": GRAPH_SCHEMA},
            {"role": "user",   "content": f"Write a Cypher query to answer: {query}"},
        ],
        temperature=0.0,
        max_tokens=400,
    )
    cypher = response.choices[0].message.content.strip()

    # Strip any accidental markdown fences the LLM might add
    cypher = re.sub(r"^```(?:cypher)?\s*", "", cypher, flags=re.IGNORECASE)
    cypher = re.sub(r"\s*```$", "", cypher)
    return cypher.strip()


# ─── Answer synthesis ─────────────────────────────────────────────────────────
def _synthesise_answer(query: str, records: list[dict]) -> tuple[str, float]:
    """
    Given raw Neo4j records, ask the LLM to synthesise a structured,
    human-readable answer. Also returns a confidence score.
    """
    if not records:
        return "The graph query returned no results for this question.", 0.2

    records_json = json.dumps(records, indent=2, default=str)

    system = (
        "You are a PLM compliance analyst. "
        "You have been given the EXACT results of a Neo4j graph traversal. "
        "Your answer must be based SOLELY on these records — do NOT invent, infer, or add "
        "any assembly names, program names, or IDs that do not appear in the data below. "
        "If a field is missing from the records, omit it — do not guess. "
        "List every certification at risk with its standard name, regulatory body, and risk level. "
        "State the traversal path using ONLY the values present in the records."
    )
    user = (
        f"User question: {query}\n\n"
        f"Graph traversal records (ground truth — use only these values):\n{records_json}\n\n"
        "Summarise which certifications are at risk and why, citing only the data above."
    )

    response = _az_client.chat.completions.create(
        model=LLM_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.0,
        max_tokens=700,
    )
    answer = response.choices[0].message.content.strip()
    confidence = 0.97 if records else 0.2
    return answer, confidence


# ─── Record parsing ───────────────────────────────────────────────────────────
def _parse_certifications(records: list[dict]) -> list[CertificationRisk]:
    """Extract CertificationRisk objects from raw Neo4j records."""
    seen: set[str] = set()
    certs: list[CertificationRisk] = []

    risk_map = {
        "CRITICAL": RiskLevel.CRITICAL,
        "HIGH":     RiskLevel.HIGH,
        "MEDIUM":   RiskLevel.MEDIUM,
        "LOW":      RiskLevel.LOW,
    }

    for row in records:
        std = (
            row.get("certification_at_risk")
            or row.get("standard")
            or row.get("cert_standard")
        )
        if not std or std in seen:
            continue
        seen.add(std)
        certs.append(CertificationRisk(
            standard=std,
            authority=row.get("regulatory_body") or row.get("authority") or "Unknown",
            risk_level=risk_map.get(
                str(row.get("risk_level", "HIGH")).upper(), RiskLevel.HIGH
            ),
            scope=row.get("scope") or "Compliance certification for this aircraft program",
        ))
    return certs


def _build_reasoning_path(records: list[dict]) -> list[str]:
    """Extract the hop-by-hop traversal path from graph records."""
    if not records:
        return []

    path_cols = ["component", "sub_assembly", "assembly", "aircraft_program", "certification_at_risk"]
    first = records[0]
    if all(col in first for col in path_cols):
        seen: set[str] = set()
        path: list[str] = []
        for col in path_cols[:-1]:
            val = first[col]
            if val and val not in seen:
                seen.add(val)
                path.append(val)
        for row in records:
            cert = row.get("certification_at_risk")
            if cert and cert not in seen:
                seen.add(cert)
                path.append(f"→ {cert}")
        return path

    # Fallback: build a clean cert-focused path from whatever columns exist
    # This handles the case where the LLM omitted intermediate node columns
    seen: set[str] = set()
    path_vals: list[str] = []

    # Try common component/assembly column names first
    for col in ["component", "sub_assembly", "assembly", "aircraft_program"]:
        val = first.get(col)
        if val and val not in seen:
            seen.add(val)
            path_vals.append(val)

    # Then add unique cert standards as the terminal hops
    for row in records:
        cert = (
            row.get("certification_at_risk")
            or row.get("standard")
            or row.get("cert_standard")
        )
        if cert and cert not in seen:
            seen.add(cert)
            path_vals.append(f"→ {cert}")

    # If we still have nothing useful, show component → cert pairs
    if not path_vals:
        for row in records:
            for v in row.values():
                if isinstance(v, str) and v not in seen:
                    seen.add(v)
                    path_vals.append(v)

    return path_vals


# ─── Neo4j async execution ────────────────────────────────────────────────────
async def _run_cypher(driver: AsyncDriver, cypher: str) -> list[dict]:
    async with driver.session() as session:
        result = await session.run(cypher)
        return await result.data()


# ─── Public async tool ────────────────────────────────────────────────────────
async def graph_query_tool(query: str) -> QueryResult:
    """
    Async GraphRAG tool.
    1. LLM generates Cypher from the user query + schema
    2. Cypher runs on Neo4j
    3. LLM synthesises a human answer from graph records
    4. Returns a validated QueryResult with full traversal path
    """
    loop = asyncio.get_event_loop()
    driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        # Step 1 — Generate Cypher (IO-bound LLM call → thread)
        cypher = await loop.run_in_executor(None, _generate_cypher, query)

        # Step 2 — Execute Cypher on Neo4j (async native)
        records = await _run_cypher(driver, cypher)

        # Step 3 — Synthesise answer (IO-bound LLM call → thread)
        answer, confidence = await loop.run_in_executor(
            None, _synthesise_answer, query, records
        )

        # Step 4 — Parse structured output
        certifications = _parse_certifications(records)
        reasoning_path = _build_reasoning_path(records)

        return QueryResult(
            source="graph",
            answer=answer,
            confidence=confidence,
            reasoning_path=reasoning_path,
            certifications_at_risk=certifications,
            cypher_query=cypher,
            raw_chunks=[],
        )

    except Exception as exc:
        return QueryResult(
            source="graph",
            answer="Graph retrieval failed.",
            confidence=0.0,
            reasoning_path=[],
            certifications_at_risk=[],
            cypher_query=None,
            raw_chunks=[],
            error=str(exc),
        )
    finally:
        await driver.close()
