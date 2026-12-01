# %% [markdown]
# # Week 2 · Day 1 — Exploratory Graph Analytics I: Structure & Node Degree
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** measure the basic shape of the network — node degree, density, reciprocity, connected components, clustering — for
# the two graphs fraud lives in:
# * the **money graph**: accounts linked by completed transfers, and
# * the **identity graph**: users linked when they share a device, IP, phone or identity document.
#
# Ground-truth labels are used only to *validate* what the measures reveal (a simulation luxury), never to compute them.
#
# **Inputs:** `data/graph/*.csv` (Week 1) · **Outputs:** `results/w2d1_*.csv`, `reports/figures/w2d1_*.png`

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
pd.options.display.float_format = "{:,.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})

# %% [markdown]
# ## 1. Build the two analysis graphs

# %%
D = graphs.transfer_graph(directed=True)               # money graph (completed transfers)
U = D.to_undirected()
I = graphs.user_identity_graph(max_hub=20)             # identity graph (hubs > 20 users ignored)
print(f"Money graph    : {D.number_of_nodes():,} accounts, {D.number_of_edges():,} directed edges")
print(f"Identity graph : {I.number_of_nodes():,} users, {I.number_of_edges():,} sharing edges")

# %% [markdown]
# ## 2. Graph-level structure

# %%
def powerlaw_alpha(deg, xmin=3):
    d = np.array([x for x in deg if x >= xmin])
    return 1 + len(d) / np.sum(np.log(d / (xmin - 0.5)))

def summarise(G, name, directed=False):
    Gu = G.to_undirected() if directed else G
    comps = sorted((len(c) for c in nx.connected_components(Gu)), reverse=True)
    deg = [d for _, d in Gu.degree()]
    row = {"graph": name, "nodes": Gu.number_of_nodes(), "edges": Gu.number_of_edges(), "density": nx.density(Gu),
           "mean_degree": np.mean(deg), "median_degree": np.median(deg), "max_degree": max(deg),
           "isolated_nodes": int(sum(d == 0 for d in deg)), "components": len(comps), "largest_component": comps[0],
           "largest_component_share": comps[0] / Gu.number_of_nodes(),
           "avg_clustering": nx.average_clustering(Gu), "degree_assortativity": nx.degree_assortativity_coefficient(Gu),
           "powerlaw_alpha_deg>=3": powerlaw_alpha(deg)}
    if directed:
        row["reciprocity"] = nx.reciprocity(G)
    return row

summary = pd.DataFrame([summarise(D, "money graph (accounts)", directed=True),
                        summarise(I, "identity graph (users)")])
summary.to_csv(CFG.results_dir / "w2d1_graph_summary.csv", index=False)
print(summary.T.to_string(header=False))

# %% [markdown]
# ## 3. Node degree per account
# In-degree = distinct senders, out-degree = distinct receivers, strength = total INR moved.

# %%
own = graphs.account_owner()
lab = graphs.load_labels().set_index("user_id")
acc = pd.DataFrame({"account": list(D.nodes)})
acc["in_degree"] = acc.account.map(dict(D.in_degree())); acc["out_degree"] = acc.account.map(dict(D.out_degree()))
acc["degree"] = acc.in_degree + acc.out_degree
acc["in_amount"] = acc.account.map(dict(D.in_degree(weight="amount"))); acc["out_amount"] = acc.account.map(dict(D.out_degree(weight="amount")))
acc["is_external"] = acc.account.map(nx.get_node_attributes(D, "is_external")).astype(bool)
acc["owner"] = acc.account.map(own)
acc["is_fraud"] = acc.owner.map(lab.is_fraud).fillna(0).astype(int)
acc.to_csv(CFG.results_dir / "w2d1_account_metrics.csv", index=False)
print(acc.sort_values("in_amount", ascending=False).head(8).to_string(index=False))

# %% [markdown]
# ## 4. Does degree alone reveal fraud? (validation with labels)
# AUC = chance that a random fraudulent account scores higher than a random legitimate one (0.5 = no signal).

# %%
own_acc = acc[~acc.is_external]
rows = []
for col in ["in_degree", "out_degree", "degree", "in_amount", "out_amount"]:
    rows.append({"measure": col, "auc_fraud_vs_legit": roc_auc_score(own_acc.is_fraud, own_acc[col]),
                 "mean_fraud": own_acc[own_acc.is_fraud == 1][col].mean(), "mean_legit": own_acc[own_acc.is_fraud == 0][col].mean()})
dv = pd.DataFrame(rows)
dv.to_csv(CFG.results_dir / "w2d1_degree_validation.csv", index=False)
print(dv.to_string(index=False))
print(f"\nFraudulent accounts: {int(own_acc.is_fraud.sum())} of {len(own_acc):,}")

# %% [markdown]
# ## 5. Identity-graph components
# A connected component here is a cluster of users tied together by shared infrastructure.

# %%
comp = []
for i, c in enumerate(sorted(nx.connected_components(I), key=len, reverse=True)):
    if len(c) >= 2:
        fr = sum(lab.is_fraud.get(u, 0) for u in c)
        comp.append({"component": i, "users": len(c), "fraud_users": int(fr), "fraud_share": fr / len(c)})
comp = pd.DataFrame(comp)
comp.to_csv(CFG.results_dir / "w2d1_identity_components.csv", index=False)
print(comp.head(15).to_string(index=False))
print(f"\n{len(comp)} components with 2+ users; pure-fraud components: {int((comp.fraud_share == 1).sum())}; "
      f"mixed: {int(((comp.fraud_share > 0) & (comp.fraud_share < 1)).sum())}")

# %% [markdown]
# ## 6. Pictures

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for col, c in (("in_degree", "#d62728"), ("out_degree", "#1f77b4")):
    v = acc[col].value_counts().sort_index(); v = v[v.index > 0]
    ax[0].loglog(v.index, v.values, "o-", ms=3, color=c, label=col.replace("_", " "))
ax[0].set_title("Money graph: account degree (log-log)"); ax[0].set_xlabel("distinct counterparties"); ax[0].legend()
ax[1].hist(np.log10(acc[acc.in_amount > 0].in_amount), bins=50, color="#2ca02c")
ax[1].set_title("Total INR received per account (log10)"); ax[1].set_xlabel("log10 INR")
ideg = pd.Series(dict(I.degree())); v = ideg[ideg > 0].value_counts().sort_index()
ax[2].loglog(v.index, v.values, "o-", ms=4, color="#9467bd"); ax[2].set_title("Identity graph: users sharing infrastructure")
ax[2].set_xlabel("users linked to a user")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d1_degree_distributions.png", bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(8, 3.8))
top = comp.head(30)
ax.bar(range(len(top)), top.users - top.fraud_users, color="#1f77b4", label="legitimate users")
ax.bar(range(len(top)), top.fraud_users, bottom=top.users - top.fraud_users, color="#d62728", label="fraudulent users")
ax.set_yscale("log"); ax.set_xlabel("component rank"); ax.set_ylabel("users"); ax.legend()
ax.set_title("30 largest identity components: pure-fraud rings vs mixed chains")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d1_identity_components.png", bbox_inches="tight"); plt.show()
