"""
seed_neo4j.py
─────────────
Idempotent script that seeds Neo4j with a realistic Aerospace PLM dataset.

Domain  : Aerospace / Industrial PLM (Dassault Systèmes 3DEXPERIENCE style)
Scenario: Titanium fastener TF-2209 has a fatigue crack.
          We need to trace: Component → SubAssembly → Assembly
                          → AircraftProgram → Certification

Run:
    python data/seed_neo4j.py

Safe to re-run — uses MERGE so no duplicate nodes/edges.
"""

import asyncio
import os
from dotenv import load_dotenv
from neo4j import AsyncGraphDatabase
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# ─── Connection ───────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# ─── Dataset ──────────────────────────────────────────────────────────────────
# All MERGE statements — safe to re-run (idempotent).

SEED_QUERIES = [

    # ── 1. COMPONENTS (fasteners, brackets, panels) ───────────────────────────
    """
    MERGE (c:Component {id: 'TF-2209'})
    SET c.name     = 'Titanium Fastener TF-2209',
        c.material = 'Grade 5 Titanium (Ti-6Al-4V)',
        c.type     = 'Structural Fastener',
        c.spec     = 'NAS6204-6',
        c.weight_g = 12.4,
        c.status   = 'DEFECTIVE'
    """,
    """
    MERGE (c:Component {id: 'TF-2210'})
    SET c.name     = 'Titanium Fastener TF-2210',
        c.material = 'Grade 5 Titanium (Ti-6Al-4V)',
        c.type     = 'Structural Fastener',
        c.spec     = 'NAS6204-6',
        c.weight_g = 12.4,
        c.status   = 'ACTIVE'
    """,
    """
    MERGE (c:Component {id: 'AL-5501'})
    SET c.name     = 'Aluminum Skin Panel AL-5501',
        c.material = '7075-T6 Aluminum',
        c.type     = 'Structural Panel',
        c.spec     = 'BMS-7-323',
        c.weight_g = 840.0,
        c.status   = 'ACTIVE'
    """,
    """
    MERGE (c:Component {id: 'CF-3301'})
    SET c.name     = 'Carbon Fibre Rib CF-3301',
        c.material = 'CFRP T800',
        c.type     = 'Structural Rib',
        c.spec     = 'BMS-8-256',
        c.weight_g = 320.0,
        c.status   = 'ACTIVE'
    """,
    """
    MERGE (c:Component {id: 'HB-1101'})
    SET c.name     = 'High-Strength Bolt HB-1101',
        c.material = 'Inconel 718',
        c.type     = 'Fastener',
        c.spec     = 'NAS1352',
        c.weight_g = 18.2,
        c.status   = 'ACTIVE'
    """,

    # ── 2. SUB-ASSEMBLIES ─────────────────────────────────────────────────────
    """
    MERGE (sa:SubAssembly {id: 'SA-WING-SPAR-01'})
    SET sa.name        = 'Wing Spar Sub-assembly',
        sa.description = 'Primary load-bearing spar connecting wing root to tip',
        sa.zone        = 'Wing Box',
        sa.drawing_ref = 'DWG-WS-2209-A'
    """,
    """
    MERGE (sa:SubAssembly {id: 'SA-WING-SPAR-02'})
    SET sa.name        = 'Aft Wing Spar Sub-assembly',
        sa.description = 'Secondary spar providing torsional rigidity',
        sa.zone        = 'Wing Box',
        sa.drawing_ref = 'DWG-WS-2210-A'
    """,
    """
    MERGE (sa:SubAssembly {id: 'SA-FUSELAGE-FRAME-01'})
    SET sa.name        = 'Forward Fuselage Frame',
        sa.description = 'Structural frame section for nose fuselage',
        sa.zone        = 'Fuselage Section 41',
        sa.drawing_ref = 'DWG-FF-1101-B'
    """,

    # ── 3. ASSEMBLIES ─────────────────────────────────────────────────────────
    """
    MERGE (a:Assembly {id: 'ASM-LEFT-WING'})
    SET a.name        = 'Left Wing Assembly',
        a.description = 'Complete left wing structural assembly',
        a.weight_kg   = 4200.0,
        a.drawing_ref = 'DWG-LW-787-003'
    """,
    """
    MERGE (a:Assembly {id: 'ASM-RIGHT-WING'})
    SET a.name        = 'Right Wing Assembly',
        a.description = 'Complete right wing structural assembly',
        a.weight_kg   = 4200.0,
        a.drawing_ref = 'DWG-RW-787-004'
    """,
    """
    MERGE (a:Assembly {id: 'ASM-FUSELAGE'})
    SET a.name        = 'Main Fuselage Assembly',
        a.description = 'Primary fuselage barrel sections joined',
        a.weight_kg   = 18500.0,
        a.drawing_ref = 'DWG-FUS-787-001'
    """,

    # ── 4. AIRCRAFT PROGRAMS ──────────────────────────────────────────────────
    """
    MERGE (ap:AircraftProgram {id: 'PROG-B787'})
    SET ap.name         = 'Boeing 787 Dreamliner',
        ap.manufacturer = 'Boeing Commercial Airplanes',
        ap.category     = 'Wide-body Commercial Jet',
        ap.first_flight = '2009-12-15',
        ap.status       = 'IN_PRODUCTION'
    """,
    """
    MERGE (ap:AircraftProgram {id: 'PROG-A350'})
    SET ap.name         = 'Airbus A350 XWB',
        ap.manufacturer = 'Airbus S.A.S.',
        ap.category     = 'Wide-body Commercial Jet',
        ap.first_flight = '2013-06-14',
        ap.status       = 'IN_PRODUCTION'
    """,

    # ── 5. CERTIFICATIONS ─────────────────────────────────────────────────────
    """
    MERGE (cert:Certification {id: 'CERT-FAA-AT9100'})
    SET cert.standard   = 'FAA Airworthiness Directive AT-9100',
        cert.authority  = 'Federal Aviation Administration (FAA)',
        cert.scope      = 'Structural integrity of primary load-bearing fasteners',
        cert.mandatory  = true,
        cert.risk_level = 'CRITICAL'
    """,
    """
    MERGE (cert:Certification {id: 'CERT-AS9100D'})
    SET cert.standard   = 'AS9100 Rev D Quality Management',
        cert.authority  = 'International Aerospace Quality Group (IAQG)',
        cert.scope      = 'Quality management system for aerospace manufacturing',
        cert.mandatory  = true,
        cert.risk_level = 'HIGH'
    """,
    """
    MERGE (cert:Certification {id: 'CERT-EASA-CS25'})
    SET cert.standard   = 'EASA CS-25 Airworthiness Standards',
        cert.authority  = 'European Union Aviation Safety Agency (EASA)',
        cert.scope      = 'Large aeroplane structural airworthiness',
        cert.mandatory  = true,
        cert.risk_level = 'CRITICAL'
    """,
    """
    MERGE (cert:Certification {id: 'CERT-NADCAP'})
    SET cert.standard   = 'NADCAP Special Process Accreditation',
        cert.authority  = 'Performance Review Institute (PRI)',
        cert.scope      = 'Special processes: heat treatment, NDT, welding',
        cert.mandatory  = false,
        cert.risk_level = 'MEDIUM'
    """,

    # ── 6. SUPPLIERS ──────────────────────────────────────────────────────────
    """
    MERGE (s:Supplier {id: 'SUP-TITANEX'})
    SET s.name    = 'TitanEx Advanced Materials',
        s.country = 'USA',
        s.tier    = 1,
        s.contact = 'procurement@titanex.com',
        s.status  = 'APPROVED'
    """,
    """
    MERGE (s:Supplier {id: 'SUP-EUROFAST'})
    SET s.name    = 'EuroFasteners GmbH',
        s.country = 'Germany',
        s.tier    = 2,
        s.contact = 'supply@eurofasteners.de',
        s.status  = 'APPROVED'
    """,
    """
    MERGE (s:Supplier {id: 'SUP-ALUMINCO'})
    SET s.name    = 'Aluminco Aerospace',
        s.country = 'France',
        s.tier    = 1,
        s.contact = 'orders@aluminco.fr',
        s.status  = 'APPROVED'
    """,

    # ── 7. ENGINEERS ──────────────────────────────────────────────────────────
    """
    MERGE (e:Engineer {id: 'ENG-001'})
    SET e.name       = 'Raj Mehta',
        e.department = 'Structural Engineering',
        e.level      = 'Senior Engineer',
        e.email      = 'raj.mehta@aerospace.com'
    """,
    """
    MERGE (e:Engineer {id: 'ENG-002'})
    SET e.name       = 'Sophie Laurent',
        e.department = 'Materials & Processes',
        e.level      = 'Principal Engineer',
        e.email      = 'sophie.laurent@aerospace.com'
    """,
    """
    MERGE (e:Engineer {id: 'ENG-003'})
    SET e.name       = 'James Okafor',
        e.department = 'Quality Assurance',
        e.level      = 'QA Lead',
        e.email      = 'james.okafor@aerospace.com'
    """,

    # ── 8. ECOs (Engineering Change Orders) ───────────────────────────────────
    """
    MERGE (eco:ECO {id: 'ECO-441'})
    SET eco.title       = 'Material Grade Upgrade — TF-2209 Series',
        eco.date        = '2023-04-12',
        eco.reason      = 'Switch from Grade 2 to Grade 5 Titanium for fatigue life improvement',
        eco.status      = 'CLOSED',
        eco.impact      = 'HIGH'
    """,
    """
    MERGE (eco:ECO {id: 'ECO-389'})
    SET eco.title       = 'Torque Specification Update — Wing Spar Fasteners',
        eco.date        = '2022-11-03',
        eco.reason      = 'Revised installation torque to 45 Nm per updated fatigue analysis',
        eco.status      = 'CLOSED',
        eco.impact      = 'MEDIUM'
    """,
    """
    MERGE (eco:ECO {id: 'ECO-512'})
    SET eco.title       = 'Corrosion Inhibitor Coating Addition — TF-2209',
        eco.date        = '2024-01-18',
        eco.reason      = 'Add Alodine 1200S coating after salt spray test failures',
        eco.status      = 'OPEN',
        eco.impact      = 'HIGH'
    """,

    # ── 9. RELATIONSHIPS — BOM Chain (THE 4-HOP PATH) ─────────────────────────
    # TF-2209 → Wing Spar Sub-assembly (HOP 1)
    """
    MATCH (c:Component {id: 'TF-2209'}), (sa:SubAssembly {id: 'SA-WING-SPAR-01'})
    MERGE (c)-[:USED_IN {quantity: 48, position: 'Root-to-mid spar joints'}]->(sa)
    """,
    # TF-2209 also used in right wing spar
    """
    MATCH (c:Component {id: 'TF-2209'}), (sa:SubAssembly {id: 'SA-WING-SPAR-02'})
    MERGE (c)-[:USED_IN {quantity: 32, position: 'Mid-to-tip spar joints'}]->(sa)
    """,
    # Other components in Wing Spar
    """
    MATCH (c:Component {id: 'AL-5501'}), (sa:SubAssembly {id: 'SA-WING-SPAR-01'})
    MERGE (c)-[:USED_IN {quantity: 6, position: 'Spar skin panels'}]->(sa)
    """,
    """
    MATCH (c:Component {id: 'CF-3301'}), (sa:SubAssembly {id: 'SA-WING-SPAR-01'})
    MERGE (c)-[:USED_IN {quantity: 12, position: 'Spar ribs'}]->(sa)
    """,
    # HB-1101 in fuselage frame
    """
    MATCH (c:Component {id: 'HB-1101'}), (sa:SubAssembly {id: 'SA-FUSELAGE-FRAME-01'})
    MERGE (c)-[:USED_IN {quantity: 120, position: 'Frame joint bolts'}]->(sa)
    """,

    # Wing Spar Sub-assemblies → Left Wing Assembly (HOP 2)
    """
    MATCH (sa:SubAssembly {id: 'SA-WING-SPAR-01'}), (a:Assembly {id: 'ASM-LEFT-WING'})
    MERGE (sa)-[:PART_OF {structural_role: 'Primary spar'}]->(a)
    """,
    """
    MATCH (sa:SubAssembly {id: 'SA-WING-SPAR-02'}), (a:Assembly {id: 'ASM-LEFT-WING'})
    MERGE (sa)-[:PART_OF {structural_role: 'Aft spar'}]->(a)
    """,
    # Fuselage Frame → Fuselage Assembly
    """
    MATCH (sa:SubAssembly {id: 'SA-FUSELAGE-FRAME-01'}), (a:Assembly {id: 'ASM-FUSELAGE'})
    MERGE (sa)-[:PART_OF {structural_role: 'Forward pressure bulkhead frame'}]->(a)
    """,

    # Left Wing Assembly → Boeing 787 Program (HOP 3)
    """
    MATCH (a:Assembly {id: 'ASM-LEFT-WING'}), (ap:AircraftProgram {id: 'PROG-B787'})
    MERGE (a)-[:BELONGS_TO {ship_set: 'Line 1-500'}]->(ap)
    """,
    """
    MATCH (a:Assembly {id: 'ASM-RIGHT-WING'}), (ap:AircraftProgram {id: 'PROG-B787'})
    MERGE (a)-[:BELONGS_TO {ship_set: 'Line 1-500'}]->(ap)
    """,
    """
    MATCH (a:Assembly {id: 'ASM-FUSELAGE'}), (ap:AircraftProgram {id: 'PROG-B787'})
    MERGE (a)-[:BELONGS_TO {ship_set: 'Line 1-500'}]->(ap)
    """,
    # Airbus A350 also has a wing assembly (separate path, no TF-2209)
    """
    MATCH (a:Assembly {id: 'ASM-FUSELAGE'}), (ap:AircraftProgram {id: 'PROG-A350'})
    MERGE (a)-[:BELONGS_TO {ship_set: 'MSN 1-300'}]->(ap)
    """,

    # Boeing 787 → Certifications (HOP 4) ← THE ANSWER
    """
    MATCH (ap:AircraftProgram {id: 'PROG-B787'}), (cert:Certification {id: 'CERT-FAA-AT9100'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2010-01-01', renewal: 'Annual'}]->(cert)
    """,
    """
    MATCH (ap:AircraftProgram {id: 'PROG-B787'}), (cert:Certification {id: 'CERT-AS9100D'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2018-09-01', renewal: 'Triennial'}]->(cert)
    """,
    """
    MATCH (ap:AircraftProgram {id: 'PROG-B787'}), (cert:Certification {id: 'CERT-EASA-CS25'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2011-03-15', renewal: 'Continuous'}]->(cert)
    """,
    """
    MATCH (ap:AircraftProgram {id: 'PROG-B787'}), (cert:Certification {id: 'CERT-NADCAP'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2009-12-15', renewal: 'Annual'}]->(cert)
    """,
    # A350 certifications (EASA primarily)
    """
    MATCH (ap:AircraftProgram {id: 'PROG-A350'}), (cert:Certification {id: 'CERT-EASA-CS25'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2014-09-30', renewal: 'Continuous'}]->(cert)
    """,
    """
    MATCH (ap:AircraftProgram {id: 'PROG-A350'}), (cert:Certification {id: 'CERT-AS9100D'})
    MERGE (ap)-[:MUST_COMPLY_WITH {since: '2018-09-01', renewal: 'Triennial'}]->(cert)
    """,

    # ── 10. SUPPLIER RELATIONSHIPS ────────────────────────────────────────────
    """
    MATCH (c:Component {id: 'TF-2209'}), (s:Supplier {id: 'SUP-TITANEX'})
    MERGE (c)-[:SUPPLIED_BY {contract: 'PO-2022-TF', unit_price_usd: 84.50, lead_time_days: 45}]->(s)
    """,
    """
    MATCH (c:Component {id: 'TF-2209'}), (s:Supplier {id: 'SUP-EUROFAST'})
    MERGE (c)-[:SUPPLIED_BY {contract: 'PO-2023-EF', unit_price_usd: 91.20, lead_time_days: 60}]->(s)
    """,
    """
    MATCH (c:Component {id: 'TF-2210'}), (s:Supplier {id: 'SUP-TITANEX'})
    MERGE (c)-[:SUPPLIED_BY {contract: 'PO-2022-TF', unit_price_usd: 84.50, lead_time_days: 45}]->(s)
    """,
    """
    MATCH (c:Component {id: 'AL-5501'}), (s:Supplier {id: 'SUP-ALUMINCO'})
    MERGE (c)-[:SUPPLIED_BY {contract: 'PO-2021-AL', unit_price_usd: 312.00, lead_time_days: 30}]->(s)
    """,

    # ── 11. ECO RELATIONSHIPS ─────────────────────────────────────────────────
    """
    MATCH (c:Component {id: 'TF-2209'}), (eco:ECO {id: 'ECO-441'})
    MERGE (c)-[:MODIFIED_BY {change_type: 'Material upgrade'}]->(eco)
    """,
    """
    MATCH (c:Component {id: 'TF-2209'}), (eco:ECO {id: 'ECO-389'})
    MERGE (c)-[:MODIFIED_BY {change_type: 'Installation spec change'}]->(eco)
    """,
    """
    MATCH (c:Component {id: 'TF-2209'}), (eco:ECO {id: 'ECO-512'})
    MERGE (c)-[:MODIFIED_BY {change_type: 'Surface treatment addition'}]->(eco)
    """,
    # ECO approved by engineers
    """
    MATCH (eco:ECO {id: 'ECO-441'}), (e:Engineer {id: 'ENG-001'})
    MERGE (eco)-[:APPROVED_BY {approval_date: '2023-04-15', sign_off: 'DER-STRUCT-441'}]->(e)
    """,
    """
    MATCH (eco:ECO {id: 'ECO-389'}), (e:Engineer {id: 'ENG-002'})
    MERGE (eco)-[:APPROVED_BY {approval_date: '2022-11-10', sign_off: 'DER-MAT-389'}]->(e)
    """,
    """
    MATCH (eco:ECO {id: 'ECO-512'}), (e:Engineer {id: 'ENG-003'})
    MERGE (eco)-[:APPROVED_BY {approval_date: '2024-01-25', sign_off: 'DER-QA-512'}]->(e)
    """,
]


# ─── Verification query ───────────────────────────────────────────────────────
# This is the exact "Breaking Point" query we demo.
BREAKING_POINT_CYPHER = """
MATCH path =
    (c:Component {id: 'TF-2209'})
    -[:USED_IN]->
    (sa:SubAssembly)
    -[:PART_OF]->
    (a:Assembly)
    -[:BELONGS_TO]->
    (ap:AircraftProgram)
    -[:MUST_COMPLY_WITH]->
    (cert:Certification)
RETURN
    c.name           AS component,
    sa.name          AS sub_assembly,
    a.name           AS assembly,
    ap.name          AS aircraft_program,
    cert.standard    AS certification_at_risk,
    cert.authority   AS regulatory_body,
    cert.risk_level  AS risk_level
ORDER BY cert.risk_level
"""


# ─── Main ─────────────────────────────────────────────────────────────────────
async def seed():
    driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    console.print(Panel.fit(
        "[bold cyan]GraphRAG PoC — Neo4j Seeder[/bold cyan]\n"
        f"URI: [yellow]{NEO4J_URI}[/yellow]",
        title="🌱 Seeding PLM Dataset"
    ))

    async with driver.session() as session:
        # Clear existing data (for clean re-seed)
        console.print("\n[yellow]⚠ Clearing existing data...[/yellow]")
        await session.run("MATCH (n) DETACH DELETE n")

        # Run all seed queries
        console.print(f"\n[cyan]Seeding {len(SEED_QUERIES)} statements...[/cyan]")
        for i, query in enumerate(SEED_QUERIES, 1):
            await session.run(query)
            console.print(f"  [green]✓[/green] Statement {i:02d}/{len(SEED_QUERIES)}")

        # ── Node count summary ─────────────────────────────────────────────
        console.print("\n[bold]📊 Node Counts:[/bold]")
        for label in ["Component", "SubAssembly", "Assembly", "AircraftProgram",
                      "Certification", "Supplier", "Engineer", "ECO"]:
            result = await session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
            record = await result.single()
            console.print(f"  {label:<20} → [bold green]{record['cnt']}[/bold green]")

        # ── Relationship count ─────────────────────────────────────────────
        result = await session.run("MATCH ()-[r]->() RETURN count(r) AS cnt")
        record = await result.single()
        console.print(f"\n  {'Total Relationships':<20} → [bold green]{record['cnt']}[/bold green]")

        # ── Run breaking-point query to verify ────────────────────────────
        console.print(Panel.fit(
            "[bold red]🔴 BREAKING POINT QUERY VERIFICATION[/bold red]\n"
            '"A fatigue crack was found in TF-2209.\n'
            'Which regulatory compliance certifications are now at risk?"',
            title="Graph Traversal Test"
        ))

        result = await session.run(BREAKING_POINT_CYPHER)
        records = await result.data()

        if not records:
            console.print("[bold red]❌ No results — check your seed data![/bold red]")
        else:
            console.print(f"\n[bold green]✅ {len(records)} certification path(s) found:[/bold green]\n")
            seen_certs = set()
            for row in records:
                cert = row["certification_at_risk"]
                if cert not in seen_certs:
                    seen_certs.add(cert)
                    console.print(
                        f"  [bold red]⚠[/bold red]  {cert}\n"
                        f"       Authority  : {row['regulatory_body']}\n"
                        f"       Risk Level : [{'red' if row['risk_level'] == 'CRITICAL' else 'yellow'}]"
                        f"{row['risk_level']}[/{'red' if row['risk_level'] == 'CRITICAL' else 'yellow'}]\n"
                        f"       Path       : {row['component']} → {row['sub_assembly']} "
                        f"→ {row['assembly']} → {row['aircraft_program']}\n"
                    )

    await driver.close()
    console.print("[bold green]\n✅ Seeding complete![/bold green]")


if __name__ == "__main__":
    asyncio.run(seed())
