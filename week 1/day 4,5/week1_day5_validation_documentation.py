# %% [markdown]
# # Week 1 · Day 5 — Graph Validation & Week 1 Documentation
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** (1) check the graph carries the structure fraud detection needs, (2) measure how far *simple* rules get, so that
# Week 2-3 methods have a baseline to beat, and (3) document Week 1 against the project plan.
#
# **Important:** ground-truth labels are used here ONLY to validate the graph (a simulation luxury). The rules below are not
# the detector — community detection, embeddings and XGBoost come in Weeks 2-3.
#
# **Inputs:** `data/graph_db` (Day 4), `data/graph/*.csv`, `data/raw/_labels_users.csv`
# **Outputs:** `results/w1d5_*.csv`, `reports/figures/w1d5_graph_profile.png`, `reports/figures/w1d5_ring_subgraph.png`,
# `reports/week1_summary.md`

# %%
import _bootstrap  # noqa: F401
import itertools
import kuzu
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fg.config import CFG

CFG.ensure()
pd.options.display.float_format = "{:,.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})
conn = kuzu.Connection(kuzu.Database(str(CFG.kuzu_path), read_only=True))
labels = pd.read_csv(CFG.raw_dir / "_labels_users.csv")
fraud = set(labels[labels.is_fraud == 1].user_id)
q = lambda s: conn.execute(s).get_as_df()

# %% [markdown]
# ## 1. Graph profile from the database

# %%
deg = q("MATCH (a:Account) OPTIONAL MATCH (a)-[o:TRANSFERRED_TO]->() WITH a, count(o) AS out_deg "
        "OPTIONAL MATCH ()-[i:TRANSFERRED_TO]->(a) RETURN a.account_id AS account, out_deg, count(i) AS in_deg")
shared = {
    "users per device": q("MATCH (d:Device)<-[:USES_DEVICE]-(u:User) RETURN d.device_id AS k, count(u) AS n"),
    "users per IP": q("MATCH (i:IPAddress)<-[:LOGGED_IN_FROM]-(u:User) RETURN i.ip_id AS k, count(u) AS n"),
    "users per phone": q("MATCH (p:Phone)<-[:HAS_PHONE]-(u:User) RETURN p.phone_hash AS k, count(u) AS n"),
    "users per identity doc": q("MATCH (i:IdentityDoc)<-[:HAS_ID_DOC]-(u:User) RETURN i.id_doc_hash AS k, count(u) AS n"),
}
prof = pd.DataFrame([{"measure": k, "entities": len(v), "mean": v.n.mean(), "p99": v.n.quantile(.99), "max": int(v.n.max()),
                      "shared_by_2plus": int((v.n >= 2).sum())} for k, v in shared.items()] +
                    [{"measure": "transfers out per account", "entities": len(deg), "mean": deg.out_deg.mean(),
                      "p99": deg.out_deg.quantile(.99), "max": int(deg.out_deg.max()), "shared_by_2plus": int((deg.out_deg >= 2).sum())},
                     {"measure": "transfers in per account", "entities": len(deg), "mean": deg.in_deg.mean(),
                      "p99": deg.in_deg.quantile(.99), "max": int(deg.in_deg.max()), "shared_by_2plus": int((deg.in_deg >= 2).sum())}])
prof.to_csv(CFG.results_dir / "w1d5_graph_profile.csv", index=False)
print(prof.to_string(index=False))

# %% [markdown]
# ## 2. Does the identity graph separate fraud rings? Four simple baseline rules
# Users are linked when they share a device, IP, phone or identity document. **Hubs** (an entity used by > 20 users, e.g. an
# office network) are legitimate look-alikes we deliberately planted — a good fraud graph must not be fooled by them.

# %%
links = {}
for tbl, kind in (("edges_uses_device", "device"), ("edges_logged_in_from", "ip"), ("edges_has_phone", "phone"), ("edges_has_id_doc", "doc")):
    e = pd.read_csv(CFG.graph_dir / f"{tbl}.csv")
    links[kind] = e.groupby("dst_id").src_id.apply(list)

def metrics(flagged: set, name: str):
    tp = len(flagged & fraud); p = tp / max(len(flagged), 1); r = tp / len(fraud)
    return {"rule": name, "users_flagged": len(flagged), "true_fraud_caught": tp, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0}

def components(max_hub=None):
    G = nx.Graph()
    for kind, g in links.items():
        for ent, us in g.items():
            if max_hub and len(us) > max_hub:
                continue
            G.add_edges_from((u, f"{kind}:{ent}") for u in us)
    return [[n for n in c if n.startswith("U")] for c in nx.connected_components(G)]

rules = []
big = {u for c in components() if len(c) >= 8 for u in c}
rules.append(metrics(big, "R1  in a shared-identity component of 8+ users"))
big_nh = {u for c in components(max_hub=20) if len(c) >= 8 for u in c}
rules.append(metrics(big_nh, "R2  same, hubs (>20 users) removed"))
pair = {}
for kind, g in links.items():
    for ent, us in g.items():
        if 2 <= len(us) <= 20:
            for a, b in itertools.combinations(sorted(set(us)), 2):
                pair.setdefault((a, b), set()).add(kind)
multi = {u for (a, b), kinds in pair.items() if len(kinds) >= 2 for u in (a, b)}
rules.append(metrics(multi, "R3  shares 2+ DIFFERENT link types with another user"))
tx = pd.read_csv(CFG.graph_dir / "edges_transferred_to.csv", parse_dates=["ts"])
large = tx[(tx.amount >= 8000) & (tx.status == "completed")]
D = nx.DiGraph(); D.add_edges_from(zip(large.src_id, large.dst_id))
cycles = list(nx.simple_cycles(D, length_bound=5))
own = pd.read_csv(CFG.graph_dir / "edges_owns.csv"); a2u = dict(zip(own.dst_id, own.src_id))
cyc_users = {a2u[a] for c in cycles for a in c if a in a2u}
rules.append(metrics(cyc_users, "R4  owns an account in a cycle of large transfers (<= 5 hops)"))
rules.append(metrics(multi | cyc_users, "R3 or R4 combined"))
R = pd.DataFrame(rules)
R.to_csv(CFG.results_dir / "w1d5_baseline_rules.csv", index=False)
print(R.to_string(index=False))
print(f"\nTotal fraud users: {len(fraud)} of {len(labels)} | cycles found on large completed transfers: {len(cycles):,}")

# %% [markdown]
# ## 3. Pictures

# %%
fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
for col, c in (("out_deg", "#1f77b4"), ("in_deg", "#d62728")):
    v = deg[col].value_counts().sort_index()
    ax[0, 0].loglog(np.clip(v.index.to_numpy(), 0.8, None), v.values, "o-", ms=3, color=c, label=col.replace("_", " "))
ax[0, 0].set_title("Account transfer degree (log-log)"); ax[0, 0].legend(); ax[0, 0].set_xlabel("transfers")
for k, c in zip(shared, ["#1f77b4", "#f2a900", "#9467bd", "#8c564b"]):
    v = shared[k].n.value_counts().sort_index()
    ax[0, 1].plot(v.index, v.values, "o-", ms=3, color=c, label=k)
ax[0, 1].set_yscale("log"); ax[0, 1].set_title("Users sharing one entity"); ax[0, 1].legend(fontsize=8); ax[0, 1].set_xlabel("users")
sizes = sorted((len(c) for c in components()), reverse=True)
ax[1, 0].bar(range(min(30, len(sizes))), sizes[:30], color="#1f77b4"); ax[1, 0].set_yscale("log")
ax[1, 0].set_title("30 largest identity components (users)"); ax[1, 0].set_xlabel("component rank")
x = np.arange(len(R)); w = 0.38
ax[1, 1].bar(x - w / 2, R.precision, w, label="precision", color="#1f77b4"); ax[1, 1].bar(x + w / 2, R.recall, w, label="recall", color="#2ca02c")
ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels([r.split()[0] if i < 4 else "R3+R4" for i, r in enumerate(R.rule)])
ax[1, 1].set_ylim(0, 1.05); ax[1, 1].legend(); ax[1, 1].set_title("Baseline rules vs ground truth")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w1d5_graph_profile.png", bbox_inches="tight"); plt.show()

# %%
ring = labels[labels.ring_id == "RING01"].user_id.tolist()
H = nx.Graph(); kind_of = {}
for kind, tbl in (("device", "edges_uses_device"), ("ip", "edges_logged_in_from"), ("phone", "edges_has_phone"), ("doc", "edges_has_id_doc")):
    e = pd.read_csv(CFG.graph_dir / f"{tbl}.csv"); e = e[e.src_id.isin(ring)]
    for s, d in zip(e.src_id, e.dst_id):
        H.add_edge(s, d); kind_of[d] = kind
for u in ring:
    kind_of[u] = "user"
colors = {"user": "#d62728", "device": "#1f77b4", "ip": "#f2a900", "phone": "#9467bd", "doc": "#8c564b"}
pos = nx.spring_layout(H, seed=4, k=0.5)
fig, ax = plt.subplots(figsize=(9, 6.5))
nx.draw_networkx_edges(H, pos, alpha=0.25, ax=ax)
for k, c in colors.items():
    ns = [n for n in H if kind_of.get(n) == k]
    nx.draw_networkx_nodes(H, pos, nodelist=ns, node_color=c, node_size=260 if k == "user" else 90, ax=ax, label=k, edgecolors="k", linewidths=0.4)
ax.legend(scatterpoints=1); ax.axis("off")
ax.set_title(f"RING01: {len(ring)} fraudulent users tied together by shared devices, IPs, phones and identity documents")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w1d5_ring_subgraph.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 4. Week 1 checklist (from the project plan) and summary

# %%
ing = pd.read_csv(CFG.results_dir / "w1d4_ingestion_report.csv")
cnt = pd.read_csv(CFG.results_dir / "w1d2_graph_counts.csv")
chk = pd.DataFrame([
    ("Extract relational transactional datasets and entity metadata", True,
     f"{len(pd.read_csv(CFG.raw_dir / 'transactions.csv')):,} transactions + users, accounts, devices, IPs (simulated, real schema)"),
    ("Architect a scalable property graph model (users, devices, bank accounts; transactions, shared IPs)", True,
     f"{(cnt.kind == 'node').sum()} node labels, {(cnt.kind == 'edge').sum()} relationship types; schema in results/w1d2_graph_schema.json"),
    ("Ingest the modelled data into a graph database engine", bool(ing.match.all()),
     f"{int(ing[ing.kind == 'node'].loaded.sum()):,} nodes and {int(ing[ing.kind == 'relationship'].loaded.sum()):,} relationships; all {len(ing)} types reconcile (Kuzu run; Neo4j scripts generated, not executed)"),
], columns=["requirement", "met", "evidence"])
chk["status"] = np.where(chk.met, "DONE", "REVIEW")
chk.to_csv(CFG.results_dir / "w1d5_week1_checklist.csv", index=False)
print(chk[["requirement", "status", "evidence"]].to_string(index=False))

best = R.sort_values("f1", ascending=False).iloc[0]
note = f"""# Week 1 Summary - Deep Graph Network Analytics for Syndicated Fraud Detection

## Plan vs delivery
{chk[['requirement', 'status', 'evidence']].to_markdown(index=False)}

## What the graph already shows
- {int((shared['users per device'].n >= 3).sum())} devices are shared by 3+ users; {int((shared['users per identity doc'].n >= 2).sum())} identity documents are used by 2+ users.
- Baseline rules (labels used only to validate): best is **{best.rule.strip()}** with precision {best.precision:.2f} and recall {best.recall:.2f}.
- R1 (a big shared-identity component) catches every fraud user but flags {int(R.iloc[0].users_flagged)} users in total, mostly legitimate chains
  (precision {R.iloc[0].precision:.2f}); removing hubs (R2) barely helps.
- **R3 and R4 score a perfect {best.f1:.2f} F1. Treat that as a warning about the simulator, not a success story:** the simulated rings
  share every kind of link and move money in clean cycles, so they are far easier to separate than real fraud. Week 2-3 should add
  harder rings (partial overlap, noise, camouflage transactions) before any accuracy is claimed.

## Honest flags
- The data are simulated with embedded fraud rings; real data will be messier and fraud far rarer.
- Neo4j scripts were generated and consistency-checked but not run (no server in the build environment); the load was executed on Kuzu.
- Ground-truth labels exist only because the data are simulated; they are never used to build the graph.
- Rule performance is measured on data the simulator built, so treat it as a pipeline sanity check, not an accuracy claim.
"""
(CFG.report_dir / "week1_summary.md").write_text(note, encoding="utf-8")
print(note)
