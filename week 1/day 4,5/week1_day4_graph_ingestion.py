# %% [markdown]
# # Week 1 · Day 4 — Ingest the Property Graph into a Graph Database
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** load the modelled graph into a graph database engine and prove the load is complete and correct.
#
# **Which engine, honestly:** the project plan names Neo4j or Amazon Neptune. A Neo4j server could not be started in the
# build environment (no Docker), so this file runs the load on **Kuzu**, an embedded graph database that speaks Cypher, using
# the identical schema. `fg.ingest.ingest_neo4j` performs the same load against a Neo4j server; flip `USE_NEO4J` to run it on
# your machine after `docker compose up -d`.
#
# **Inputs:** `data/graph/*.csv` (Day 2), `results/w1d3_expected_counts.csv` (Day 3)
# **Outputs:** `data/graph_db` (the database), `results/w1d4_ddl.cypher`, `results/w1d4_ingestion_report.csv`,
# `results/w1d4_sample_queries.csv`, `results/w1d4_top_shared_devices.csv`, `results/w1d4_top_shared_identity_docs.csv`

# %%
import _bootstrap  # noqa: F401
import time
import pandas as pd

from fg.config import CFG
from fg.ingest import ingest_kuzu, ingest_neo4j, kuzu_ddl

CFG.ensure()
pd.options.display.float_format = "{:,.2f}".format
USE_NEO4J = False                    # True = also load into a running Neo4j server (docker compose up -d first)

# %% [markdown]
# ## 1. Create the schema and bulk-load every node and relationship type

# %%
(CFG.results_dir / "w1d4_ddl.cypher").write_text(";\n".join(kuzu_ddl()) + ";\n")
t0 = time.time()
conn, report = ingest_kuzu(CFG.graph_dir, CFG.kuzu_path)
total = time.time() - t0
print("\n".join(kuzu_ddl()[:3]), "\n...")
print(f"\nLoaded in {total:.1f} s")

# %% [markdown]
# ## 2. Reconcile: nodes and edges in the database must equal the Day 2 files

# %%
exp = pd.read_csv(CFG.results_dir / "w1d3_expected_counts.csv").rename(columns={"label": "name", "count": "expected"})
exp["kind"] = exp.kind.replace({"edge": "relationship"})
rec = report.merge(exp, on=["kind", "name"])
rec["match"] = rec.loaded == rec.expected
rec.to_csv(CFG.results_dir / "w1d4_ingestion_report.csv", index=False)
print(rec[["kind", "name", "expected", "loaded", "match", "seconds"]].to_string(index=False))
assert rec.match.all(), "load does not reconcile"
print(f"\nAll {len(rec)} node and relationship types reconcile. Nodes: {rec[rec.kind == 'node'].loaded.sum():,} | "
      f"relationships: {rec[rec.kind == 'relationship'].loaded.sum():,}")

# %% [markdown]
# ## 3. First queries on the live graph
# These already hint at where fraud rings hide: devices, identity documents and phones shared by several users.

# %%
Q = {
 "devices used by 3+ users": ("MATCH (d:Device)<-[:USES_DEVICE]-(u:User) WITH d, count(u) AS users WHERE users >= 3 "
                              "RETURN d.device_id AS device, users ORDER BY users DESC, device LIMIT 15"),
 "identity documents used by 2+ users": ("MATCH (i:IdentityDoc)<-[:HAS_ID_DOC]-(u:User) WITH i, count(u) AS users WHERE users >= 2 "
                                          "RETURN i.id_doc_hash AS id_doc, users ORDER BY users DESC, id_doc LIMIT 15"),
 "phones used by 2+ users": ("MATCH (p:Phone)<-[:HAS_PHONE]-(u:User) WITH p, count(u) AS users WHERE users >= 2 "
                             "RETURN p.phone_hash AS phone, users ORDER BY users DESC, phone LIMIT 15"),
 "IPs with the most users": ("MATCH (i:IPAddress)<-[:LOGGED_IN_FROM]-(u:User) WITH i, count(u) AS users "
                             "RETURN i.ip_id AS ip, i.is_vpn_proxy AS vpn, users ORDER BY users DESC LIMIT 10"),
 "largest money senders": ("MATCH (a:Account)-[t:TRANSFERRED_TO]->(b:Account) RETURN a.account_id AS account, "
                           "count(*) AS transfers, sum(t.amount) AS total_inr ORDER BY total_inr DESC LIMIT 10"),
 "inflows to external accounts (cash-out)": ("MATCH (a:Account)-[t:TRANSFERRED_TO]->(e:Account) WHERE e.is_external "
                                             "RETURN e.account_id AS external_account, count(*) AS transfers, sum(t.amount) AS total_inr "
                                             "ORDER BY total_inr DESC LIMIT 10"),
}
rows, res = [], {}
for name, q in Q.items():
    t0 = time.time(); df = conn.execute(q).get_as_df(); res[name] = df
    rows.append({"query": name, "rows_returned": len(df), "milliseconds": round(1000 * (time.time() - t0))})
    print(f"\n--- {name}\n{df.head(5).to_string(index=False)}")
pd.DataFrame(rows).to_csv(CFG.results_dir / "w1d4_sample_queries.csv", index=False)
res["devices used by 3+ users"].to_csv(CFG.results_dir / "w1d4_top_shared_devices.csv", index=False)
res["identity documents used by 2+ users"].to_csv(CFG.results_dir / "w1d4_top_shared_identity_docs.csv", index=False)

# %% [markdown]
# ## 4. Optional: the same load into Neo4j

# %%
if USE_NEO4J:
    neo = ingest_neo4j(CFG.graph_dir)
    neo.to_csv(CFG.results_dir / "w1d4_neo4j_ingestion_report.csv", index=False)
    print(neo.to_string(index=False))
else:
    print("USE_NEO4J = False: Neo4j load skipped (needs a running server). Set it to True after `docker compose up -d`.")
