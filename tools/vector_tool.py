"""
tools/vector_tool.py
────────────────────
Async Vector RAG tool using ChromaDB + Azure OpenAI embeddings.

Returns a validated QueryResult. For the breaking-point query, this tool
will retrieve plausible-sounding chunks but CANNOT derive the 4-hop
relationship path — that is the intentional demonstration of failure.
"""

from __future__ import annotations

import asyncio
import os
from functools import lru_cache

import chromadb
from openai import AzureOpenAI
from dotenv import load_dotenv

from agent.state import CertificationRisk, QueryResult, RiskLevel

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
CHROMA_PATH       = "./chroma_db"
COLLECTION_NAME   = "plm_aerospace"
TOP_K             = 5

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-3-small")

_az_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
)

# ─── Lazy singletons (initialised once, reused across calls) ──────────────────
@lru_cache(maxsize=1)
def _get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


# ─── Embedding (sync, wrapped for async) ──────────────────────────────────────
def _embed(text: str) -> list[float]:
    response = _az_client.embeddings.create(
        input=[text],
        model=EMBEDDING_DEPLOYMENT,
    )
    return response.data[0].embedding


# ─── LLM synthesis (sync, wrapped for async) ──────────────────────────────────
def _synthesise_answer(query: str, chunks: list[str]) -> tuple[str, float]:
    """
    Ask the LLM to synthesise an answer from the retrieved chunks.
    Returns (answer_text, confidence).
    The LLM is deliberately limited to ONLY what the chunks say.
    """
    context = "\n\n---\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(chunks))

    system = (
        "You are a PLM (Product Lifecycle Management) analyst. "
        "Answer the user's question using ONLY the provided document chunks. "
        "If the chunks do not contain enough information to fully answer the question, "
        "say so explicitly — do NOT invent relationships or conclusions. "
        "Be concise and factual."
    )
    user = f"Question: {query}\n\nDocument Chunks:\n{context}"

    llm_deployment = os.getenv("AZUREOPENAI-MODEL", "gpt-4o")

    response = _az_client.chat.completions.create(
        model=llm_deployment,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.0,
        max_tokens=500,
    )
    answer = response.choices[0].message.content.strip()

    # Heuristic confidence: lower if the LLM hedges or admits it cannot fully answer.
    # Deliberately broad — Vector RAG should never look more confident than Graph RAG
    # on multi-hop relationship queries.
    hedge_words = [
        "cannot", "not enough", "do not have", "unclear", "insufficient", "unable",
        "does not explicitly", "does not contain", "not mentioned", "no information",
        "additional information", "would be required", "not specified", "not provided",
        "cannot determine", "cannot confirm", "not directly", "not available",
    ]
    confidence = 0.35 if any(w in answer.lower() for w in hedge_words) else 0.60

    return answer, confidence


# ─── Public async tool ────────────────────────────────────────────────────────
async def vector_search_tool(query: str) -> QueryResult:
    """
    Async vector search tool.
    Embeds the query, retrieves top-k chunks from ChromaDB,
    synthesises an answer via Azure OpenAI, returns a validated QueryResult.

    Runs CPU/IO-bound sync calls in a thread executor to stay non-blocking.
    """
    loop = asyncio.get_event_loop()

    try:
        # 1. Embed query (IO-bound → thread)
        query_embedding: list[float] = await loop.run_in_executor(
            None, _embed, query
        )

        # 2. Retrieve top-k from Chroma (CPU-bound → thread)
        collection = await loop.run_in_executor(None, _get_collection)

        def _query_chroma():
            return collection.query(
                query_embeddings=[query_embedding],
                n_results=TOP_K,
                include=["documents", "metadatas", "distances"],
            )

        results = await loop.run_in_executor(None, _query_chroma)

        chunks    = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # 3. Synthesise answer via LLM (IO-bound → thread)
        answer, confidence = await loop.run_in_executor(
            None, _synthesise_answer, query, chunks
        )

        # 4. Build reasoning path from retrieved metadata
        reasoning_path = [
            f"[{m.get('type', 'doc')}] {m.get('id', '?')} "
            f"(similarity={1 - d:.3f})"
            for m, d in zip(metadatas, distances)
        ]

        # 5. Extract any certifications mentioned in chunks (best-effort, not graph-derived)
        cert_keywords = {
            "AT-9100":  ("FAA Airworthiness Directive AT-9100", "FAA",   RiskLevel.CRITICAL),
            "AS9100":   ("AS9100 Rev D Quality Management",     "IAQG",  RiskLevel.HIGH),
            "EASA":     ("EASA CS-25 Airworthiness Standards",  "EASA",  RiskLevel.CRITICAL),
            "NADCAP":   ("NADCAP Special Process Accreditation","PRI",   RiskLevel.MEDIUM),
        }
        certs_found: list[CertificationRisk] = []
        all_text = " ".join(chunks)
        for kw, (std, auth, risk) in cert_keywords.items():
            if kw in all_text:
                certs_found.append(CertificationRisk(
                    standard=std,
                    authority=auth,
                    risk_level=risk,
                    scope="Mentioned in retrieved documents (relationship not verified)",
                ))

        return QueryResult(
            source="vector",
            answer=answer,
            confidence=confidence,
            reasoning_path=reasoning_path,
            certifications_at_risk=certs_found,
            cypher_query=None,
            raw_chunks=chunks,
        )

    except Exception as exc:
        return QueryResult(
            source="vector",
            answer="Vector retrieval failed.",
            confidence=0.0,
            reasoning_path=[],
            certifications_at_risk=[],
            cypher_query=None,
            raw_chunks=[],
            error=str(exc),
        )