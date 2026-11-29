"""Graph-database ingestion (Week 1, Day 4).

* `ingest_kuzu`  - embedded graph database with Cypher; needs no server, so it runs (and is tested) anywhere.
* `ingest_neo4j` - the same load against a Neo4j server through the official Python driver (UNWIND batches).
Both are generated from `transform.SCHEMA`, and both are followed by a count reconciliation against the expected counts.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

from .neo4j_gen import CONV, constraints
from .transform import SCHEMA


def kuzu_ddl() -> list[str]:
    stmts = []
    for label, s in SCHEMA["nodes"].items():
        cols = ", ".join(f"{p} {t}" for p, t in s["props"].items())
        stmts.append(f"CREATE NODE TABLE {label}({cols}, PRIMARY KEY ({s['key']}))")
    for etype, e in SCHEMA["edges"].items():
        cols = "".join(f", {p} {t}" for p, t in e["props"].items())
        stmts.append(f"CREATE REL TABLE {etype}(FROM {e['src']} TO {e['dst']}{cols})")
    return stmts


def ingest_kuzu(graph_dir: Path, db_path: Path):
    """Build a fresh Kuzu database. Returns (connection, load-report DataFrame)."""
    import kuzu
    if db_path.exists():
        shutil.rmtree(db_path) if db_path.is_dir() else db_path.unlink()
    for ext in (".wal", ".shadow"):
        Path(str(db_path) + ext).unlink(missing_ok=True)
    db = kuzu.Database(str(db_path))
    conn = kuzu.Connection(db)
    for stmt in kuzu_ddl():
        conn.execute(stmt)
    rows = []
    for kind, spec in (("node", SCHEMA["nodes"]), ("relationship", SCHEMA["edges"])):
        for name, s in spec.items():
            t0 = time.time()
            conn.execute(f"COPY {name} FROM '{(graph_dir / s['file']).as_posix()}' (HEADER=true)")
            n = (conn.execute(f"MATCH (n:{name}) RETURN count(*)") if kind == "node"
                 else conn.execute(f"MATCH ()-[r:{name}]->() RETURN count(*)")).get_next()[0]
            rows.append({"kind": kind, "name": name, "loaded": int(n), "seconds": round(time.time() - t0, 2)})
    return conn, pd.DataFrame(rows)


def ingest_neo4j(graph_dir: Path, uri="bolt://localhost:7687", user="neo4j", password="fraudgraph123", batch=5000):
    """Load the same graph into a running Neo4j server. NOT executed in the build environment (no server there)."""
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(uri, auth=(user, password))
    rows = []
    with drv.session() as ses:
        for stmt in [s.strip() for s in constraints().split(";") if "CREATE CONSTRAINT" in s]:
            ses.run(stmt[stmt.index("CREATE CONSTRAINT"):])
        for label, s in SCHEMA["nodes"].items():
            props = ", ".join(f"{p}: " + CONV[t].format(v=f"row.{p}") for p, t in s["props"].items())
            q = f"UNWIND $rows AS row CREATE (:{label} {{{props}}})"
            df = pd.read_csv(graph_dir / s["file"], dtype=str, keep_default_na=False)
            t0 = time.time()
            for i in range(0, len(df), batch):
                ses.run(q, rows=df.iloc[i:i + batch].to_dict("records")).consume()
            rows.append({"kind": "node", "name": label, "loaded": ses.run(f"MATCH (n:{label}) RETURN count(*) AS c").single()["c"],
                         "seconds": round(time.time() - t0, 2)})
        for etype, e in SCHEMA["edges"].items():
            sk, dk = SCHEMA["nodes"][e["src"]]["key"], SCHEMA["nodes"][e["dst"]]["key"]
            props = ", ".join(f"{p}: " + CONV[t].format(v=f"row.{p}") for p, t in e["props"].items())
            q = (f"UNWIND $rows AS row MATCH (a:{e['src']} {{{sk}: row.src_id}}), (b:{e['dst']} {{{dk}: row.dst_id}}) "
                 f"CREATE (a)-[:{etype}{' {' + props + '}' if props else ''}]->(b)")
            df = pd.read_csv(graph_dir / e["file"], dtype=str, keep_default_na=False)
            t0 = time.time()
            for i in range(0, len(df), batch):
                ses.run(q, rows=df.iloc[i:i + batch].to_dict("records")).consume()
            rows.append({"kind": "relationship", "name": etype,
                         "loaded": ses.run(f"MATCH ()-[r:{etype}]->() RETURN count(*) AS c").single()["c"],
                         "seconds": round(time.time() - t0, 2)})
    drv.close()
    return pd.DataFrame(rows)
