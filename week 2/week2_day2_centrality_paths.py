# %% [markdown]
# # Week 2 · Day 2 — Exploratory Graph Analytics II: Betweenness Centrality & Shortest Paths
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** find the accounts that *sit between* others (betweenness centrality) and measure how far apart entities are
# (shortest-path lengths) — the two ideas behind "money mule" and "layering" detection.
#
# * **Betweenness** = share of shortest paths passing through a node. Brokers and mules score high. Computed exactly would cost
#   O(V·E), so we use the standard **sampled estimator** (k = 500 random sources; seed fixed).
# * **Shortest paths** = hop distance. Short distances from an account to a cash-out (external) account are a red flag.
#
# Labels are used only to validate the rankings.
#
# **Inputs:** `data/graph/*.csv`, `results/w2d1_account_metrics.csv` · **Outputs:** `results/w2d2_*.csv`, `reports/figures/w2d2_*.png`

# %%
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from fg.config import CFG
from fg import graphs

CFG.ensure()
pd.options.display.float_format = "{:,.4f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})
rng = np.random.default_rng(2026)
D = graphs.transfer_graph(directed=True)
U = D.to_undirected()
acc = pd.read_csv(CFG.results_dir / "w2d1_account_metrics.csv").set_index("account")
lab = graphs.load_labels().set_index("user_id")
core = U.subgraph(max(nx.connected_components(U), key=len)).copy()      # 99.7% of accounts
print(f"Largest connected component: {core.number_of_nodes():,} accounts, {core.number_of_edges():,} edges")

# %% [markdown]
# ## 1. Betweenness centrality (sampled)

# %%
bc = nx.betweenness_centrality(core, k=500, seed=2026, normalized=True)
acc["betweenness"] = pd.Series(bc)
acc["betweenness"] = acc.betweenness.fillna(0.0)
top = acc.sort_values("betweenness", ascending=False).head(15)[["betweenness", "in_degree", "out_degree", "is_external", "owner", "is_fraud"]]
print(top.to_string())

# %% [markdown]
# ## 2. Shortest-path structure (small-world check)
# Hop distances from 300 random sources to every reachable account in the largest component.

# %%
sources = rng.choice(list(core.nodes), 300, replace=False)
dist = np.concatenate([np.fromiter(nx.single_source_shortest_path_length(core, s).values(), int) for s in sources])
dist = dist[dist > 0]
ecc = pd.Series({s: max(nx.single_source_shortest_path_length(core, s).values()) for s in sources[:100]})
paths = pd.DataFrame({"measure": ["average shortest path (hops)", "median", "95th percentile", "longest seen (diameter lower bound)",
                                  "sources sampled", "pairs measured"],
                      "value": [dist.mean(), np.median(dist), np.percentile(dist, 95), dist.max(), len(sources), len(dist)]})
paths.to_csv(CFG.results_dir / "w2d2_path_summary.csv", index=False)
print(paths.to_string(index=False))
hist = pd.Series(dist).value_counts(normalize=True).sort_index()

# %% [markdown]
# ## 3. Distance to a cash-out account
# For every account: the fewest hops to any **external** (off-platform) account, following the direction of the money.

# %%
ext = [n for n, e in nx.get_node_attributes(D, "is_external").items() if e]
R = D.reverse(copy=False)
d_to_ext = nx.multi_source_dijkstra_path_length(R, ext, weight=None)
acc["hops_to_cashout"] = pd.Series(d_to_ext)
acc["hops_to_cashout"] = acc.hops_to_cashout.fillna(99)
own = acc[~acc.is_external]
by_hops = own.groupby("hops_to_cashout").agg(accounts=("is_fraud", "size"), fraud_accounts=("is_fraud", "sum"))
by_hops["fraud_share"] = by_hops.fraud_accounts / by_hops.accounts
by_hops.reset_index().to_csv(CFG.results_dir / "w2d2_hops_to_cashout.csv", index=False)
print(by_hops.to_string())

# %% [markdown]
# ## 4. Identity-graph distances between users
# How many hops separate two members of the same ring through shared devices, IPs, phones and documents?

# %%
H, typ = graphs.hetero_graph(include_identity=True)
rows = []
for rid, members in lab[lab.ring_id != ""].groupby("ring_id").groups.items():
    members = list(members)
    ds = []
    for a in members[:6]:
        for b in members:
            if a < b:
                try:
                    ds.append(nx.shortest_path_length(H, a, b))
                except nx.NetworkXNoPath:
                    pass
    rows.append({"ring": rid, "members": len(members), "mean_hops_between_members": np.mean(ds), "max_hops": max(ds)})
ring_dist = pd.DataFrame(rows)
rng_legit = rng.choice(lab[lab.is_fraud == 0].index.to_numpy(), 80, replace=False)
legit_d = []
for a, b in zip(rng_legit[:40], rng_legit[40:]):
    try:
        legit_d.append(nx.shortest_path_length(H, a, b))
    except nx.NetworkXNoPath:
        pass
ring_dist.to_csv(CFG.results_dir / "w2d2_ring_member_distances.csv", index=False)
print(ring_dist.to_string(index=False))
print(f"\nRandom legitimate user pairs: mean {np.mean(legit_d):.1f} hops (through the whole network incl. money links)")

# %% [markdown]
# ## 5. Validation: do these measures rank fraud accounts first?

# %%
rows = []
for col, sign in (("betweenness", 1), ("hops_to_cashout", -1)):
    s = own[col] * sign
    k = int(own.is_fraud.sum())
    topk = own.assign(s=s).sort_values("s", ascending=False).head(k)
    rows.append({"measure": col, "auc_fraud_vs_legit": roc_auc_score(own.is_fraud, s), "precision_at_k(k=#fraud)": topk.is_fraud.mean()})
val = pd.DataFrame(rows)
val.to_csv(CFG.results_dir / "w2d2_centrality_validation.csv", index=False)
print(val.to_string(index=False))
acc.reset_index().to_csv(CFG.results_dir / "w2d2_account_metrics.csv", index=False)

# %% [markdown]
# ## 6. Pictures

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
b = own[own.betweenness > 0]
ax[0].hist(np.log10(b[b.is_fraud == 0].betweenness), bins=50, alpha=0.7, color="#1f77b4", label="legitimate", density=True)
ax[0].hist(np.log10(b[b.is_fraud == 1].betweenness), bins=30, alpha=0.7, color="#d62728", label="fraudulent", density=True)
ax[0].set_title("Betweenness centrality (log10)"); ax[0].legend()
ax[1].bar(hist.index, hist.values, color="#2ca02c"); ax[1].set_title(f"Shortest-path lengths (mean {dist.mean():.1f} hops)")
ax[1].set_xlabel("hops")
bh = by_hops[by_hops.index < 99]
ax[2].bar(bh.index.astype(int), bh.fraud_share, color="#d62728"); ax[2].set_title("Fraud share by hops to a cash-out account")
ax[2].set_xlabel("hops to nearest external account"); ax[2].set_ylabel("share of accounts that are fraudulent")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d2_centrality_paths.png", bbox_inches="tight"); plt.show()
