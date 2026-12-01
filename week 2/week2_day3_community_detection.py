# %% [markdown]
# # Week 2 · Day 3 — Community Detection: Louvain & Leiden
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** split the network into dense sub-graphs ("communities") and check that the fraud rings land together.
#
# * **Louvain** and **Leiden** both maximise *modularity* (how much denser a community is than chance). Leiden fixes Louvain's
#   known flaw of producing badly connected communities and is the current standard.
# * Three graphs are compared, because they tell us what each data source is worth:
#   **money-only** (accounts + transfers), **identity-only** (shared devices/IPs/phones/documents) and **combined** (users, with
#   both kinds of tie). The money-only graph is the *hard test*: it has no identity footprints at all.
# * A resolution sweep shows how sensitive the result is to the main tuning knob; an edge-drop test shows robustness.
#
# Labels are used only to score ring recovery and to validate an *unsupervised* community risk score.
#
# **Inputs:** `data/graph/*.csv`, `results/w2d2_account_metrics.csv` · **Outputs:** `results/w2d3_*.csv`, `reports/figures/w2d3_*.png`

# %%
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from fg.config import CFG
from fg import graphs, community as cm

CFG.ensure()
pd.options.display.float_format = "{:,.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})
lab = graphs.load_labels().set_index("user_id")
user_ring = lab.ring_id.fillna("").to_dict()
own = graphs.account_owner()
acct_ring = {a: user_ring.get(u, "") for a, u in own.items()}

# %% [markdown]
# ## 1. Build the three graphs

# %%
M = graphs.transfer_graph(directed=False)                                    # money-only, accounts
for u, v, d in M.edges(data=True):
    d["weight"] = d["n"]
I = graphs.user_identity_graph(max_hub=20)                                   # identity-only, users
for u, v, d in I.edges(data=True):
    d["weight"] = float(d["weight"])
tx = graphs.load_edges("edges_transferred_to"); tx = tx[tx.status == "completed"]
tx["su"], tx["du"] = tx.src_id.map(own), tx.dst_id.map(own)
uu = tx.dropna(subset=["su", "du"]); uu = uu[uu.su != uu.du].groupby(["su", "du"]).size().reset_index(name="n")
C = I.copy()                                                                 # combined, users
for r in uu.itertuples():
    w = np.log1p(r.n)
    C.add_edge(r.su, r.du, weight=C[r.su][r.du]["weight"] + w if C.has_edge(r.su, r.du) else w)
print(f"money {M.number_of_nodes():,} nodes / {M.number_of_edges():,} edges | identity {I.number_of_edges():,} edges | "
      f"combined {C.number_of_edges():,} edges (identity tie = 1 per shared link type, payment tie = ln(1+transfers))")

# %% [markdown]
# ## 2. Run Louvain and Leiden on each graph

# %%
runs = {}
rows = []
for gname, G, ents in (("money-only (accounts)", M, acct_ring), ("identity-only (users)", I, user_ring), ("combined (users)", C, user_ring)):
    for aname, fn in (("Louvain", cm.louvain), ("Leiden", cm.leiden)):
        part = fn(G)
        runs[(gname, aname)] = part
        rows.append({"graph": gname, "algorithm": aname, "modularity": cm.mod(G, part), **cm.partition_scores(part, ents)})
res = pd.DataFrame(rows)
res.to_csv(CFG.results_dir / "w2d3_community_metrics.csv", index=False)
print(res.to_string(index=False))

# %% [markdown]
# ## 3. Ring-by-ring recovery (Leiden, combined graph)
# `recovery` = share of a ring's members that land in one community; `purity` = share of that community that belongs to the ring.

# %%
rr = cm.ring_recovery(runs[("combined (users)", "Leiden")], user_ring)
rr.to_csv(CFG.results_dir / "w2d3_ring_recovery.csv", index=False)
print(rr.to_string(index=False))

# %% [markdown]
# ## 4. Resolution sweep (Leiden)
# Higher resolution = more, smaller communities. A good setting keeps modularity high **and** keeps rings whole.

# %%
sweep = []
for gname, G, ents in (("money-only (accounts)", M, acct_ring), ("combined (users)", C, user_ring)):
    for r in (0.25, 0.5, 1.0, 2.0, 4.0):
        part = cm.leiden(G, resolution=r)
        sweep.append({"graph": gname, "resolution": r, "modularity": cm.mod(G, part), **cm.partition_scores(part, ents)})
sweep = pd.DataFrame(sweep)
sweep.to_csv(CFG.results_dir / "w2d3_resolution_sweep.csv", index=False)
print(sweep[["graph", "resolution", "communities", "modularity", "mean_ring_recovery", "mean_ring_purity", "rings_recovered_90"]].to_string(index=False))

# %% [markdown]
# ## 5. Robustness: what if identity data are missing?
# Randomly delete a share of the identity ties (real data rarely captures every shared device or IP) and re-run Leiden.

# %%
rng = np.random.default_rng(2026)
rob = []
for drop in (0.0, 0.3, 0.5, 0.7, 0.9):
    Cd = C.copy()
    id_edges = [(a, b) for a, b in I.edges]
    kill = [id_edges[i] for i in rng.choice(len(id_edges), int(drop * len(id_edges)), replace=False)]
    for a, b in kill:
        w_pay = np.log1p(uu[((uu.su == a) & (uu.du == b)) | ((uu.su == b) & (uu.du == a))].n.sum())
        if w_pay > 0:
            Cd[a][b]["weight"] = w_pay
        else:
            Cd.remove_edge(a, b)
    part = cm.leiden(Cd)
    rob.append({"identity_ties_dropped": drop, "modularity": cm.mod(Cd, part), **cm.partition_scores(part, user_ring)})
rob = pd.DataFrame(rob)
rob.to_csv(CFG.results_dir / "w2d3_robustness.csv", index=False)
print(rob[["identity_ties_dropped", "communities", "mean_ring_recovery", "mean_ring_purity", "rings_recovered_90"]].to_string(index=False))

# %% [markdown]
# ## 6. An unsupervised community risk score (no labels used to build it)
# For each community on the combined graph: share of members within 2 hops of a cash-out account (from Day 2), plus how
# tightly the members share infrastructure. Labels are used afterwards only to check whether the top-ranked communities are rings.

# %%
acc = pd.read_csv(CFG.results_dir / "w2d2_account_metrics.csv")
near = acc[(~acc.is_external) & (acc.hops_to_cashout <= 2)].owner.dropna().unique()
part = runs[("combined (users)", "Leiden")]
df = pd.DataFrame({"user": list(part), "community": list(part.values())})
df["near_cashout"] = df.user.isin(near)
df["identity_degree"] = df.user.map(dict(I.degree()))
g = df.groupby("community").agg(users=("user", "size"), near_cashout_share=("near_cashout", "mean"), mean_identity_degree=("identity_degree", "mean"))
g["risk_score"] = g.near_cashout_share * np.log1p(g.mean_identity_degree) * (g.users >= 4)
g["fraud_users"] = df.assign(f=df.user.map(lab.is_fraud)).groupby("community").f.sum()
g["ring"] = df.assign(r=df.user.map(user_ring)).groupby("community").r.agg(lambda s: s[s != ""].mode().iat[0] if (s != "").any() else "")
g = g.sort_values("risk_score", ascending=False)
g.reset_index().to_csv(CFG.results_dir / "w2d3_top_communities.csv", index=False)
print(g.head(15).to_string())
k = int(lab.ring_id.replace("", np.nan).nunique())
print(f"\nOf the top {k} communities by risk score, {int((g.head(k).fraud_users > 0).sum())} contain fraud and "
      f"{int((g.head(k).fraud_users / g.head(k).users >= .9).sum())} are >=90% fraud.")

# %% [markdown]
# ## 7. Pictures

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
x = np.arange(len(res)); lab_x = [f"{g.split(' ')[0]}\n{a}" for g, a in zip(res.graph, res.algorithm)]
ax[0].bar(x, res.mean_ring_recovery, color=["#9ecae1", "#3182bd"] * 3); ax[0].set_xticks(x); ax[0].set_xticklabels(lab_x, fontsize=8)
ax[0].set_ylim(0, 1.05); ax[0].set_title("Mean ring recovery by graph and algorithm")
ax[1].plot(rob.identity_ties_dropped, rob.mean_ring_recovery, "o-", color="#2ca02c", label="recovery")
ax[1].plot(rob.identity_ties_dropped, rob.mean_ring_purity, "s--", color="#d62728", label="purity")
ax[1].set_xlabel("share of identity ties deleted"); ax[1].set_ylim(0, 1.05); ax[1].legend(); ax[1].set_title("Robustness to missing identity data")
sizes = pd.Series(runs[("combined (users)", "Leiden")]).value_counts().values
ax[2].hist(sizes, bins=40, color="#9467bd"); ax[2].set_yscale("log"); ax[2].set_title("Community sizes (Leiden, combined)"); ax[2].set_xlabel("users")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d3_community_comparison.png", bbox_inches="tight"); plt.show()

part = runs[("combined (users)", "Leiden")]
cid = g.index[0]
sub = C.subgraph([u for u, c in part.items() if c == cid])
pos = nx.spring_layout(sub, seed=3, weight="weight")
fig, ax = plt.subplots(figsize=(6.5, 5))
nx.draw_networkx(sub, pos, node_color=["#d62728" if lab.is_fraud.get(u, 0) else "#1f77b4" for u in sub], node_size=140,
                 with_labels=False, edge_color="#aaa", ax=ax)
ax.set_title(f"Top-risk community: {sub.number_of_nodes()} users (red = fraudulent)"); ax.axis("off")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d3_top_community.png", bbox_inches="tight"); plt.show()
pd.DataFrame({"user": list(part), "community": list(part.values())}).to_csv(CFG.results_dir / "w2d3_user_communities.csv", index=False)
