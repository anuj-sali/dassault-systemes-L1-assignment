"""
seed_chroma.py
──────────────
Flattens the same PLM dataset into text chunks and loads them into ChromaDB.
Uses Azure OpenAI text-embedding-3-small for embeddings.

This is the "Vector RAG" side of the head-to-head comparison.
The flat text representation deliberately loses graph relationships,
which is exactly why it fails on the 4-hop breaking-point query.

Run:
    python data/seed_chroma.py
"""

import asyncio
import os
import chromadb
from openai import AzureOpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# ─── Azure OpenAI client ──────────────────────────────────────────────────────
az_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
)
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

# ─── ChromaDB client ─────────────────────────────────────────────────────────
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "plm_aerospace"


# ─── Flat text chunks (same underlying facts, no graph structure) ─────────────
# Notice: no single chunk contains the full 4-hop path.
# The certifications chunk mentions Boeing 787, but not TF-2209.
# The component chunk mentions TF-2209, but not certifications.
# This is the INTENTIONAL failure point of Vector RAG.

DOCUMENTS = [
    # ── Components ──────────────────────────────────────────────────────────
    {
        "id": "doc-comp-tf2209",
        "text": (
            "Titanium Fastener TF-2209 is a structural fastener made from Grade 5 Titanium "
            "(Ti-6Al-4V) conforming to specification NAS6204-6. It weighs 12.4 grams and is "
            "used in primary structural joints. As of the latest inspection, TF-2209 has been "
            "flagged with a fatigue crack and its status is DEFECTIVE. "
            "TF-2209 was subject to Engineering Change Order ECO-441 in April 2023, which "
            "upgraded the material from Grade 2 to Grade 5 Titanium to improve fatigue life. "
            "ECO-389 in November 2022 revised the installation torque to 45 Nm. "
            "ECO-512 in January 2024 added Alodine 1200S corrosion inhibitor coating."
        ),
        "metadata": {"type": "Component", "id": "TF-2209", "status": "DEFECTIVE"},
    },
    {
        "id": "doc-comp-tf2210",
        "text": (
            "Titanium Fastener TF-2210 is a structural fastener made from Grade 5 Titanium "
            "(Ti-6Al-4V) conforming to specification NAS6204-6. It weighs 12.4 grams. "
            "TF-2210 status is ACTIVE and has no known defects."
        ),
        "metadata": {"type": "Component", "id": "TF-2210", "status": "ACTIVE"},
    },
    {
        "id": "doc-comp-al5501",
        "text": (
            "Aluminum Skin Panel AL-5501 is a structural panel made from 7075-T6 Aluminum "
            "conforming to BMS-7-323. It weighs 840 grams and is used in wing spar skin panels. "
            "Supplied by Aluminco Aerospace (France, Tier 1)."
        ),
        "metadata": {"type": "Component", "id": "AL-5501"},
    },
    {
        "id": "doc-comp-hb1101",
        "text": (
            "High-Strength Bolt HB-1101 is made from Inconel 718 conforming to NAS1352. "
            "It weighs 18.2 grams and is used in fuselage frame joint bolts, 120 units per frame."
        ),
        "metadata": {"type": "Component", "id": "HB-1101"},
    },

    # ── Sub-assemblies ───────────────────────────────────────────────────────
    {
        "id": "doc-sa-wingspar01",
        "text": (
            "Wing Spar Sub-assembly (SA-WING-SPAR-01) is the primary load-bearing spar "
            "connecting the wing root to tip, located in the Wing Box zone. "
            "Drawing reference DWG-WS-2209-A. This sub-assembly contains titanium fasteners, "
            "aluminum skin panels, and carbon fibre ribs. It uses 48 units of NAS6204-6 "
            "titanium fasteners at the root-to-mid spar joints."
        ),
        "metadata": {"type": "SubAssembly", "id": "SA-WING-SPAR-01"},
    },
    {
        "id": "doc-sa-wingspar02",
        "text": (
            "Aft Wing Spar Sub-assembly (SA-WING-SPAR-02) provides torsional rigidity to "
            "the wing structure, located in the Wing Box zone. Drawing reference DWG-WS-2210-A. "
            "Uses 32 units of NAS6204-6 titanium fasteners at the mid-to-tip spar joints."
        ),
        "metadata": {"type": "SubAssembly", "id": "SA-WING-SPAR-02"},
    },
    {
        "id": "doc-sa-fuselageframe",
        "text": (
            "Forward Fuselage Frame (SA-FUSELAGE-FRAME-01) is the structural frame section "
            "for the nose fuselage in Fuselage Section 41. Drawing reference DWG-FF-1101-B. "
            "Uses 120 units of Inconel 718 bolts HB-1101 at frame joint positions."
        ),
        "metadata": {"type": "SubAssembly", "id": "SA-FUSELAGE-FRAME-01"},
    },

    # ── Assemblies ───────────────────────────────────────────────────────────
    {
        "id": "doc-asm-leftwing",
        "text": (
            "Left Wing Assembly (ASM-LEFT-WING) is the complete left wing structural assembly "
            "weighing 4200 kg. Drawing reference DWG-LW-787-003. It comprises the primary wing "
            "spar sub-assembly and aft spar sub-assembly as its major structural components."
        ),
        "metadata": {"type": "Assembly", "id": "ASM-LEFT-WING"},
    },
    {
        "id": "doc-asm-rightwing",
        "text": (
            "Right Wing Assembly (ASM-RIGHT-WING) is the complete right wing structural assembly "
            "weighing 4200 kg. Drawing reference DWG-RW-787-004. Mirror image of the left wing "
            "assembly in structural composition."
        ),
        "metadata": {"type": "Assembly", "id": "ASM-RIGHT-WING"},
    },
    {
        "id": "doc-asm-fuselage",
        "text": (
            "Main Fuselage Assembly (ASM-FUSELAGE) comprises the primary fuselage barrel "
            "sections joined together, weighing 18500 kg. Drawing reference DWG-FUS-787-001. "
            "Includes the forward fuselage frame as a structural sub-assembly."
        ),
        "metadata": {"type": "Assembly", "id": "ASM-FUSELAGE"},
    },

    # ── Aircraft Programs ────────────────────────────────────────────────────
    {
        "id": "doc-prog-b787",
        "text": (
            "Boeing 787 Dreamliner (PROG-B787) is a wide-body commercial jet manufactured by "
            "Boeing Commercial Airplanes. First flight was on December 15, 2009. Currently in "
            "production. The 787 program must comply with FAA Airworthiness Directive AT-9100, "
            "AS9100 Rev D Quality Management, EASA CS-25 Airworthiness Standards, and NADCAP "
            "Special Process Accreditation. These certifications are mandatory for airworthiness."
        ),
        "metadata": {"type": "AircraftProgram", "id": "PROG-B787"},
    },
    {
        "id": "doc-prog-a350",
        "text": (
            "Airbus A350 XWB (PROG-A350) is a wide-body commercial jet manufactured by Airbus. "
            "First flight was on June 14, 2013. Currently in production. Must comply with EASA "
            "CS-25 Airworthiness Standards and AS9100 Rev D Quality Management."
        ),
        "metadata": {"type": "AircraftProgram", "id": "PROG-A350"},
    },

    # ── Certifications ───────────────────────────────────────────────────────
    {
        "id": "doc-cert-faa",
        "text": (
            "FAA Airworthiness Directive AT-9100 is issued by the Federal Aviation Administration. "
            "It governs structural integrity of primary load-bearing fasteners in commercial aircraft. "
            "This is a mandatory, critical certification. Any defect in primary structural fasteners "
            "used in load-bearing assemblies may trigger re-evaluation of this directive compliance."
        ),
        "metadata": {"type": "Certification", "id": "CERT-FAA-AT9100", "risk_level": "CRITICAL"},
    },
    {
        "id": "doc-cert-as9100",
        "text": (
            "AS9100 Rev D is the Quality Management System standard for the aerospace industry, "
            "maintained by the International Aerospace Quality Group (IAQG). It is mandatory for "
            "suppliers and manufacturers. Triennial renewal. Covers quality processes across the "
            "entire manufacturing and supply chain."
        ),
        "metadata": {"type": "Certification", "id": "CERT-AS9100D", "risk_level": "HIGH"},
    },
    {
        "id": "doc-cert-easa",
        "text": (
            "EASA CS-25 sets the airworthiness standards for large aeroplanes, issued by the "
            "European Union Aviation Safety Agency. It is a mandatory, continuously renewed "
            "certification covering all structural airworthiness requirements. Critical rating."
        ),
        "metadata": {"type": "Certification", "id": "CERT-EASA-CS25", "risk_level": "CRITICAL"},
    },
    {
        "id": "doc-cert-nadcap",
        "text": (
            "NADCAP (National Aerospace and Defense Contractors Accreditation Program) is a "
            "special process accreditation issued by the Performance Review Institute. Covers "
            "heat treatment, NDT, and welding. Annual renewal. Medium risk level."
        ),
        "metadata": {"type": "Certification", "id": "CERT-NADCAP", "risk_level": "MEDIUM"},
    },

    # ── Suppliers ────────────────────────────────────────────────────────────
    {
        "id": "doc-sup-titanex",
        "text": (
            "TitanEx Advanced Materials is a Tier 1 approved aerospace supplier based in the USA. "
            "They supply titanium fasteners including the TF-2209 and TF-2210 series under "
            "contract PO-2022-TF at $84.50 per unit with 45-day lead time."
        ),
        "metadata": {"type": "Supplier", "id": "SUP-TITANEX"},
    },
    {
        "id": "doc-sup-eurofast",
        "text": (
            "EuroFasteners GmbH is a Tier 2 approved aerospace supplier based in Germany. "
            "They supply TF-2209 titanium fasteners under contract PO-2023-EF at $91.20 per "
            "unit with 60-day lead time."
        ),
        "metadata": {"type": "Supplier", "id": "SUP-EUROFAST"},
    },

    # ── ECOs ─────────────────────────────────────────────────────────────────
    {
        "id": "doc-eco-441",
        "text": (
            "Engineering Change Order ECO-441 titled 'Material Grade Upgrade — TF-2209 Series' "
            "was raised on 2023-04-12. Reason: Switch from Grade 2 to Grade 5 Titanium for "
            "improved fatigue life. Status: CLOSED. High impact. Approved by Raj Mehta "
            "(Senior Structural Engineer) on 2023-04-15, sign-off DER-STRUCT-441."
        ),
        "metadata": {"type": "ECO", "id": "ECO-441"},
    },
    {
        "id": "doc-eco-389",
        "text": (
            "Engineering Change Order ECO-389 titled 'Torque Specification Update — Wing Spar "
            "Fasteners' was raised on 2022-11-03. Reason: Revised installation torque to 45 Nm "
            "per updated fatigue analysis. Status: CLOSED. Medium impact. Approved by Sophie "
            "Laurent (Principal Materials & Processes Engineer)."
        ),
        "metadata": {"type": "ECO", "id": "ECO-389"},
    },
    {
        "id": "doc-eco-512",
        "text": (
            "Engineering Change Order ECO-512 titled 'Corrosion Inhibitor Coating Addition — "
            "TF-2209' was raised on 2024-01-18. Reason: Add Alodine 1200S coating after salt "
            "spray test failures. Status: OPEN. High impact. Approved by James Okafor "
            "(QA Lead) on 2024-01-25, sign-off DER-QA-512."
        ),
        "metadata": {"type": "ECO", "id": "ECO-512"},
    },
]


# ─── Embedding helper ─────────────────────────────────────────────────────────
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embed texts using Azure OpenAI."""
    response = az_client.embeddings.create(
        input=texts,
        model=EMBEDDING_DEPLOYMENT,
    )
    return [item.embedding for item in response.data]


# ─── Main ─────────────────────────────────────────────────────────────────────
def seed():
    console.print(Panel.fit(
        "[bold cyan]GraphRAG PoC — ChromaDB Seeder[/bold cyan]\n"
        f"Collection: [yellow]{COLLECTION_NAME}[/yellow]\n"
        f"Embedding model: [yellow]{EMBEDDING_DEPLOYMENT}[/yellow]",
        title="🌱 Seeding Vector Store"
    ))

    # Init ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Drop collection if exists (clean re-seed)
    try:
        client.delete_collection(COLLECTION_NAME)
        console.print("[yellow]⚠ Existing collection dropped.[/yellow]")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    console.print(f"\n[cyan]Embedding {len(DOCUMENTS)} documents via Azure OpenAI...[/cyan]")

    # Embed in one batch
    texts = [doc["text"] for doc in DOCUMENTS]
    embeddings = embed_texts(texts)
    console.print(f"[green]✓ Embeddings generated ({len(embeddings[0])} dims)[/green]")

    # Upsert into Chroma
    collection.add(
        ids=[doc["id"] for doc in DOCUMENTS],
        embeddings=embeddings,
        documents=texts,
        metadatas=[doc["metadata"] for doc in DOCUMENTS],
    )
    console.print(f"[green]✓ {len(DOCUMENTS)} chunks loaded into ChromaDB[/green]")

    # ── Test query — the breaking point ───────────────────────────────────────
    console.print(Panel.fit(
        "[bold red]🔴 BREAKING POINT QUERY TEST (Vector RAG)[/bold red]\n"
        '"A fatigue crack was found in TF-2209.\n'
        'Which regulatory compliance certifications are now at risk?"',
        title="Vector Search Test"
    ))

    query = "A fatigue crack was found in titanium fastener TF-2209. Which regulatory compliance certifications are now at risk?"
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["documents", "metadatas", "distances"],
    )

    console.print("\n[bold]Top-5 retrieved chunks (note: no chunk directly answers the question):[/bold]\n")
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ), 1):
        console.print(
            f"  [bold]{i}.[/bold] [{meta['type']}] {meta['id']} "
            f"(similarity: [yellow]{1-dist:.3f}[/yellow])\n"
            f"     {doc[:120]}...\n"
        )

    console.print(
        "[bold red]\n⚠ Vector RAG cannot trace TF-2209 → Wing Spar → Wing Assembly "
        "→ Boeing 787 → Certifications.[/bold red]\n"
        "[dim]It finds relevant-sounding documents, but cannot derive the 4-hop "
        "relationship path. This is the breaking point.[/dim]"
    )
    console.print("\n[bold green]✅ ChromaDB seeding complete![/bold green]")


if __name__ == "__main__":
    seed()
