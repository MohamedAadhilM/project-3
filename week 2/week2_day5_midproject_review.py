# %% [markdown]
# # Week 2 · Day 5 — Mid-Project Review (End of Week 2)
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** check the three mid-project criteria from the project plan against the evidence from Days 1-4, compare every method
# on one scale, and list plainly what is *not* established.
#
# 1. Relational data successfully transformed into a **persistent** property graph
# 2. Graph embeddings generated and validated
# 3. Initial macro-level community clusters identified
#
# **Inputs:** everything from Weeks 1-2 · **Outputs:** `results/w2d5_*.csv`, `reports/week2_summary.md`,
# `reports/figures/w2d5_week2_overview.png`

# %%
import _bootstrap  # noqa: F401
import kuzu
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fg.config import CFG, ROOT

CFG.ensure()
R = CFG.results_dir
pd.options.display.float_format = "{:,.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})

# %% [markdown]
# ## 1. Criterion 1 — is the graph really *persistent*?
# Close everything, re-open the database file from disk, and count again.

# %%
conn = kuzu.Connection(kuzu.Database(str(CFG.kuzu_path), read_only=True))
exp = pd.read_csv(R / "w1d3_expected_counts.csv")
got = []
for r in exp.itertuples():
    q = f"MATCH (n:{r.label}) RETURN count(*)" if r.kind == "node" else f"MATCH ()-[r:{r.label}]->() RETURN count(*)"
    got.append(int(conn.execute(q).get_next()[0]))
exp["reopened_count"] = got
exp["match"] = exp["count"] == exp.reopened_count
exp.to_csv(R / "w2d5_persistence_check.csv", index=False)
print(exp.to_string(index=False))

# %% [markdown]
# ## 2. One scale for every method
# Everything Week 2 produced, side by side. "Fraud AUC" = chance a random fraud entity outranks a random legitimate one.
# Rows marked *hard* use no identity links, or hold out entire rings.

# %%
d1 = pd.read_csv(R / "w2d1_degree_validation.csv").set_index("measure")
d2 = pd.read_csv(R / "w2d2_centrality_validation.csv").set_index("measure")
d3 = pd.read_csv(R / "w2d3_community_metrics.csv")
d3s = pd.read_csv(R / "w2d3_resolution_sweep.csv")
d3r = pd.read_csv(R / "w2d3_robustness.csv")
d4 = pd.read_csv(R / "w2d4_embedding_validation.csv").set_index("features")
knn = pd.read_csv(R / "w2d4_knn_purity.csv").set_index("embedding")
lc = d3[(d3.graph == "combined (users)") & (d3.algorithm == "Leiden")].iloc[0]
lm = d3[(d3.graph == "money-only (accounts)") & (d3.algorithm == "Leiden")].iloc[0]
hard = d3s[(d3s.graph == "money-only (accounts)") & (d3s.resolution == 4.0)].iloc[0]
cmp = pd.DataFrame([
    ("Day 1", "total INR moved by the account", "AUC", d1.loc["in_amount", "auc_fraud_vs_legit"], "easy (simulated fraud moves unrealistically large sums)"),
    ("Day 1", "number of distinct senders", "AUC", d1.loc["in_degree", "auc_fraud_vs_legit"], ""),
    ("Day 2", "betweenness centrality", "AUC", d2.loc["betweenness", "auc_fraud_vs_legit"], "weak: the top-15 are all legitimate hubs"),
    ("Day 2", "hops to a cash-out account", "AUC", d2.loc["hops_to_cashout", "auc_fraud_vs_legit"], "strong, but only rings pay external accounts here"),
    ("Day 3", "Leiden on combined graph", "rings recovered (of 12)", lc.rings_recovered_90, "identity + money ties"),
    ("Day 3", "Leiden on money-only graph, resolution 1", "rings recovered (of 12)", lm.rings_recovered_90, "hard: purity only %.2f" % lm.mean_ring_purity),
    ("Day 3", "Leiden on money-only graph, resolution 4", "rings recovered (of 12)", hard.rings_recovered_90, "hard: tuning matters"),
    ("Day 4", "baseline: KYC level + #accounts", "AUC, rings held out", d4.loc["baseline: KYC level + #accounts", "auc_mean"], "a trivial baseline is already strong"),
    ("Day 4", "GraphSAGE structure-only, full graph", "AUC, rings held out", d4.loc["GraphSAGE-struct [full]", "auc_mean"], ""),
    ("Day 4", "GraphSAGE structure-only, money-only", "AUC, rings held out", d4.loc["GraphSAGE-struct [money-only]", "auc_mean"], "hard"),
    ("Day 4", "Node2Vec, money-only", "AUC, rings held out", d4.loc["Node2Vec [money-only]", "auc_mean"], "does not transfer to unseen rings"),
    ("Day 4", "Node2Vec nearest neighbours in same ring", "share", knn.loc["Node2Vec [full]", "fraud_nn_same_ring"], "good for clustering, not for scoring"),
], columns=["day", "method", "metric", "value", "reading"])
cmp.to_csv(R / "w2d5_method_comparison.csv", index=False)
print(cmp.to_string(index=False))

# %% [markdown]
# ## 3. The mid-project checklist (pass thresholds are our own cut-offs; the plan states the criteria, not the numbers)

# %%
npz = np.load(R / "w2d4_embeddings.npz")
mats = [k for k in npz.files if k.startswith(("Node2Vec", "GraphSAGE"))]
shapes_ok = all(np.isfinite(npz[k]).all() and npz[k].shape[1] == 64 for k in mats)
sage_ok = d4.loc["GraphSAGE-struct [full]", "auc_mean"] >= 0.9 and d4.loc["GraphSAGE-struct [money-only]", "auc_mean"] >= 0.9
knn_ok = knn.loc["Node2Vec [full]", "fraud_nn_same_ring"] >= 0.8
checks = pd.DataFrame([
    ("1. Relational data transformed into a persistent property graph",
     "re-opened database file reproduces every node and edge count", bool(exp.match.all()),
     f"{int(exp[exp.kind == 'node']['count'].sum()):,} nodes and {int(exp[exp.kind == 'edge']['count'].sum()):,} edges after re-opening from disk"),
    ("2a. Graph embeddings generated for every entity", "6 finite 64-d matrices, one row per entity", bool(shapes_ok),
     f"{len(mats)} embedding matrices; {npz['nodes_full'].shape[0]:,} entities (full graph), {npz['nodes_money'].shape[0]:,} (money-only)"),
    ("2b. Embeddings validated: they separate fraud on unseen rings", "GraphSAGE structure-only AUC >= 0.9 with whole rings held out, on both graphs",
     bool(sage_ok), f"AUC {d4.loc['GraphSAGE-struct [full]', 'auc_mean']:.3f} (full), {d4.loc['GraphSAGE-struct [money-only]', 'auc_mean']:.3f} (money-only)"),
    ("2c. Embeddings validated: neighbours are meaningful", "a fraud user's 10 nearest neighbours are >= 80% from the same ring (Node2Vec)",
     bool(knn_ok), f"{knn.loc['Node2Vec [full]', 'fraud_nn_same_ring']:.2f}"),
    ("3. Macro-level community clusters identified", "Leiden recovers >= 10 of 12 rings at purity >= 0.9 on the combined graph",
     bool(lc.rings_recovered_90 >= 10), f"{int(lc.rings_recovered_90)} of 12 rings; {int(lc.communities)} communities; modularity {lc.modularity:.3f}"),
], columns=["criterion", "pass_rule", "passed", "evidence"])
checks["status"] = np.where(checks.passed, "PASS", "REVIEW")
checks.to_csv(R / "w2d5_checklist.csv", index=False)
print(checks[["criterion", "status", "evidence"]].to_string(index=False))

# %% [markdown]
# ## 4. Deliverables index

# %%
files = [("Day 1", "results/w2d1_graph_summary.csv"), ("Day 1", "results/w2d1_degree_validation.csv"),
         ("Day 1", "reports/figures/w2d1_degree_distributions.png"), ("Day 2", "results/w2d2_path_summary.csv"),
         ("Day 2", "results/w2d2_centrality_validation.csv"), ("Day 2", "reports/figures/w2d2_centrality_paths.png"),
         ("Day 3", "results/w2d3_community_metrics.csv"), ("Day 3", "results/w2d3_ring_recovery.csv"),
         ("Day 3", "results/w2d3_user_communities.csv"), ("Day 3", "reports/figures/w2d3_community_comparison.png"),
         ("Day 4", "results/w2d4_embeddings.npz"), ("Day 4", "results/w2d4_embedding_validation.csv"),
         ("Day 4", "reports/figures/w2d4_embedding_tsne.png"), ("Day 5", "results/w2d5_checklist.csv")]
idx = pd.DataFrame(files, columns=["day", "path"])
idx["exists"] = [(ROOT / p).exists() for p in idx.path]
idx.to_csv(R / "w2d5_deliverables_index.csv", index=False)
print(f"{int(idx.exists.sum())} of {len(idx)} deliverables present")

# %% [markdown]
# ## 5. One-page overview

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
m = cmp[cmp.metric.str.startswith("AUC")]
ax[0].barh(m.method.str.replace("GraphSAGE structure-only", "SAGE struct").str.slice(0, 40), m.value, color=["#d62728" if v < .6 else "#1f77b4" for v in m.value])
ax[0].axvline(0.5, color="k", ls=":"); ax[0].set_xlim(0, 1.05); ax[0].invert_yaxis(); ax[0].set_title("Fraud AUC by method"); ax[0].tick_params(axis="y", labelsize=7)
g = d3s[d3s.graph == "money-only (accounts)"]
ax[1].plot(g.resolution, g.mean_ring_purity, "o-", color="#d62728", label="money-only: purity")
gc = d3s[d3s.graph == "combined (users)"]
ax[1].plot(gc.resolution, gc.mean_ring_purity, "s-", color="#2ca02c", label="combined: purity")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("Leiden resolution"); ax[1].set_ylim(0, 1.05); ax[1].legend(); ax[1].set_title("Community purity vs resolution")
ax[2].plot(d3r.identity_ties_dropped, d3r.mean_ring_purity, "o-", color="#9467bd")
ax[2].set_xlabel("share of identity ties deleted"); ax[2].set_ylim(0, 1.05); ax[2].set_title("Community purity as identity data goes missing")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d5_week2_overview.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 6. Review note

# %%
note = f"""# Week 2 Mid-Project Review - Deep Graph Network Analytics for Syndicated Fraud Detection

## Checklist
{checks[['criterion', 'status', 'evidence']].to_markdown(index=False)}

## All methods on one scale
{cmp[['day', 'method', 'metric', 'value', 'reading']].to_markdown(index=False, floatfmt='.3f')}

## What this does NOT establish (read before presenting)
- **The simulated fraud is too easy.** A trivial baseline (KYC level + number of accounts) already reaches AUC {d4.loc['baseline: KYC level + #accounts', 'auc_mean']:.2f}, total amount moved reaches {d1.loc['in_amount', 'auc_fraud_vs_legit']:.2f}, and the combined-graph communities are perfect. These are pipeline checks, not accuracy claims.
- **Node2Vec does not transfer to unseen rings.** Its vectors encode *where* a node sits, so they cluster rings beautifully (neighbour purity {knn.loc['Node2Vec [full]', 'fraud_nn_same_ring']:.2f}) but a classifier trained on other rings scores AUC {d4.loc['Node2Vec [money-only]', 'auc_mean']:.2f}-{d4.loc['Node2Vec [full]', 'auc_mean']:.2f}. Use it for similarity and clustering; use GraphSAGE-style inductive embeddings for scoring.
- **Betweenness centrality did not flag fraud** (AUC {d2.loc['betweenness', 'auc_fraud_vs_legit']:.2f}); the busiest brokers are legitimate hubs. It is an exploration tool here, not a feature to lean on.
- **On the hard money-only graph, communities are less clean:** at the default resolution only {int(lm.rings_recovered_90)} of 12 rings are recovered at purity >= 0.9 (purity {lm.mean_ring_purity:.2f}); raising the resolution helps. Purity also falls to {d3r.mean_ring_purity.iloc[-1]:.2f} when 90% of identity ties are missing.
- **Tooling substitutions:** GraphSAGE was written in JAX (no PyTorch wheel could be installed), and community detection / centrality ran in networkx, igraph and leidenalg rather than Neo4j Graph Data Science, because no Neo4j server was available. Betweenness is a sampled estimate (500 sources).
- Node2Vec uses multi-threaded training, so AUCs move by about +/-0.02 between runs.
- Labels were used only to validate, never to build graphs, embeddings or community scores.
"""
(CFG.report_dir / "week2_summary.md").write_text(note, encoding="utf-8")
print(note)
