# %% [markdown]
# # Week 2 · Day 4 — Structural Embeddings: Node2Vec & GraphSAGE
# **Project 3 · Deep Graph Network Analytics for Syndicated Fraud Detection**
#
# **Goal:** give *every entity* (user, account, device, IP, phone, identity document) a dense 64-number "structural fingerprint" so
# that entities playing similar roles, or sitting in the same neighbourhood, get similar vectors. Week 3 feeds these to XGBoost.
#
# * **Node2Vec** — biased random walks over the graph, then skip-gram (word2vec): nodes that co-occur on walks get similar vectors.
# * **GraphSAGE-struct** — the same network fed only node type and degree, an ablation to separate what *structure* adds from what
#   the node attributes (amounts, KYC level, number of accounts) already tell us.
# * **GraphSAGE** — an *inductive* neural network: a node's vector is computed from its own features plus the average of its
#   neighbours', so **new nodes can be embedded without retraining** (needed for scoring new accounts in Week 4).
#   > PyTorch Geometric could not be installed in the build environment (disk limit), so GraphSAGE is implemented in JAX with the
#   > same mean-aggregator architecture and GraphSAGE's unsupervised random-walk loss.
#
# **Two graph versions** are embedded: **full** (money + identity links) and **money-only** — the hard test, with no shared
# devices/IPs/phones/documents at all.
#
# **Validation** (labels used only here): (1) can a simple classifier tell fraud users apart when *whole rings are held out*?
# (2) are a fraud user's nearest neighbours from the same ring? (3) does a 2-D map separate the rings?
#
# **Inputs:** `data/graph/*.csv`, `results/w2d1_account_metrics.csv` · **Outputs:** `results/w2d4_*.csv`, `results/w2d4_embeddings.npz`,
# `reports/figures/w2d4_*.png`

# %%
import _bootstrap  # noqa: F401
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fg.config import CFG
from fg import graphs, embeddings as em

CFG.ensure()
pd.options.display.float_format = "{:,.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold"})
lab = graphs.load_labels().set_index("user_id")
lab["ring_id"] = lab.ring_id.fillna("")
acc = pd.read_csv(CFG.results_dir / "w2d1_account_metrics.csv").set_index("account")
users = pd.read_csv(CFG.graph_dir / "nodes_user.csv").set_index("user_id")
own = graphs.account_owner()
n_acc = pd.Series(own).value_counts()
extra = {a: [np.log1p(r.in_amount), np.log1p(r.out_amount), float(r.is_external)] for a, r in acc.iterrows()}
extra.update({u: [r.kyc_level, n_acc.get(u, 0), 0.0] for u, r in users.iterrows()})            # label-free node attributes

# %% [markdown]
# ## 1. Build the graphs and train the four embeddings

# %%
variants = {"full": graphs.hetero_graph(include_identity=True), "money-only": graphs.hetero_graph(include_identity=False)}
emb, nodes_of, typ_of, hist = {}, {}, {}, {}
for vname, (G, typ) in variants.items():
    X = em.node_features(G, typ, extra)
    t = time.time(); nodes, Z = em.node2vec(G, dim=64, num_walks=6, walk_length=20, p=1.0, q=0.5)
    emb[("Node2Vec", vname)] = Z; nodes_of[vname] = nodes; typ_of[vname] = typ
    print(f"Node2Vec  [{vname:11s}] {G.number_of_nodes():,} nodes in {time.time() - t:.0f}s")
    t = time.time(); nodes2, Zs, h = em.graphsage(G, X, dim=64, steps=300)
    assert nodes2 == nodes
    emb[("GraphSAGE", vname)] = Zs; hist[vname] = h
    print(f"GraphSAGE [{vname:11s}] loss {h[0]:.3f} -> {h[-1]:.3f} in {time.time() - t:.0f}s")
    # structure-only ablation: node type + degree only (no amounts, KYC or account counts), so we can see what STRUCTURE adds
    t = time.time(); _, Zst, _ = em.graphsage(G, em.node_features(G, typ, None), dim=64, steps=300)
    emb[("GraphSAGE-struct", vname)] = Zst
    print(f"GraphSAGE-struct [{vname:11s}] (type + degree features only) in {time.time() - t:.0f}s")
pd.DataFrame({k: v for k, v in hist.items()}).rename_axis("step").reset_index().to_csv(CFG.results_dir / "w2d4_graphsage_loss.csv", index=False)
np.savez_compressed(CFG.results_dir / "w2d4_embeddings.npz",
                    **{f"{m}_{v}".replace("-", "_"): Z for (m, v), Z in emb.items()},
                    nodes_full=np.array(nodes_of["full"]), nodes_money=np.array(nodes_of["money-only"]),
                    types_full=np.array([typ_of["full"][n] for n in nodes_of["full"]]))
print("\nEmbeddings saved: results/w2d4_embeddings.npz (64 numbers per entity)")

# %% [markdown]
# ## 2. Validation 1 — classify fraud users with **whole rings held out**
# Random splits would leak: ring members have near-identical vectors, so a member in the training set gives away the others.
# We therefore hold out entire rings (StratifiedGroupKFold, groups = ring id; each legitimate user is its own group).

# %%
def user_matrix(vname, Z):
    idx = {n: i for i, n in enumerate(nodes_of[vname])}
    return Z[[idx[u] for u in lab.index]]

y = lab.is_fraud.to_numpy()
groups = np.where(lab.ring_id.fillna("") != "", lab.ring_id.fillna(""), pd.Series(lab.index, index=lab.index)).astype(str)
cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2026)
base = np.column_stack([users.loc[lab.index, "kyc_level"], lab.index.map(lambda u: n_acc.get(u, 0))])
cands = {"baseline: KYC level + #accounts": base}
for (m, v), Z in emb.items():
    cands[f"{m} [{v}]"] = user_matrix(v, Z)
rows = []
for name, M in cands.items():
    auc, ap = [], []
    for tr, te in cv.split(M, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(M[tr], y[tr]); s = clf.predict_proba(M[te])[:, 1]
        auc.append(roc_auc_score(y[te], s)); ap.append(average_precision_score(y[te], s))
    rows.append({"features": name, "auc_mean": np.mean(auc), "auc_min_fold": np.min(auc), "avg_precision": np.mean(ap)})
val = pd.DataFrame(rows)
val.to_csv(CFG.results_dir / "w2d4_embedding_validation.csv", index=False)
print(val.to_string(index=False))

# %% [markdown]
# ## 3. Validation 2 — are a fraud user's nearest neighbours from the same ring?

# %%
rows = []
for (m, v), Z in emb.items():
    M = user_matrix(v, Z)
    nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(M)
    _, ind = nn.kneighbors(M)
    ind = ind[:, 1:]
    ring = lab.ring_id.fillna("").to_numpy(); isf = lab.is_fraud.to_numpy()
    f = np.where(isf == 1)[0]
    same_ring = np.mean([(ring[ind[i]] == ring[i]).mean() for i in f])
    any_fraud = np.mean([isf[ind[i]].mean() for i in f])
    legit_fp = np.mean([isf[ind[i]].mean() for i in np.where(isf == 0)[0]])
    rows.append({"embedding": f"{m} [{v}]", "fraud_nn_same_ring": same_ring, "fraud_nn_any_fraud": any_fraud, "legit_nn_fraud": legit_fp})
knn = pd.DataFrame(rows)
knn.to_csv(CFG.results_dir / "w2d4_knn_purity.csv", index=False)
print(knn.to_string(index=False))

# %% [markdown]
# ## 4. Validation 3 — a 2-D map (t-SNE) of the user embeddings

# %%
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
rng = np.random.default_rng(2026)
legit_i = rng.choice(np.where(y == 0)[0], 1500, replace=False); fraud_i = np.where(y == 1)[0]
sel = np.concatenate([legit_i, fraud_i])
palette = plt.cm.tab20(np.linspace(0, 1, 12))
rings = sorted(lab.ring_id[lab.ring_id != ""].unique())
for a, ((m, v), Z) in zip(ax.ravel(), emb.items()):
    M = user_matrix(v, Z)[sel]
    P = TSNE(n_components=2, perplexity=30, init="pca", random_state=2026).fit_transform(M)
    a.scatter(P[:len(legit_i), 0], P[:len(legit_i), 1], s=5, c="#cccccc", label="legitimate (sample)")
    for k, r in enumerate(rings):
        m_ = (lab.ring_id.to_numpy()[sel] == r)
        a.scatter(P[m_, 0], P[m_, 1], s=22, color=palette[k], edgecolor="k", linewidth=0.3)
    a.set_title(f"{m} [{v}]"); a.set_xticks([]); a.set_yticks([])
fig.suptitle("User embeddings (t-SNE): grey = legitimate, colours = the 12 fraud rings", fontweight="bold")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d4_embedding_tsne.png", bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(hist["full"], label="full graph"); ax[0].plot(hist["money-only"], label="money-only"); ax[0].legend()
ax[0].set_title("GraphSAGE training loss"); ax[0].set_xlabel("step")
x = np.arange(len(val)); ax[1].bar(x, val.auc_mean, color="#1f77b4"); ax[1].set_xticks(x)
ax[1].set_xticklabels([f.replace(" [", "\n[").replace("baseline: ", "baseline\n") for f in val.features], fontsize=7)
ax[1].set_ylim(0, 1.05); ax[1].axhline(0.5, color="k", ls=":"); ax[1].set_title("Fraud-user AUC, whole rings held out")
plt.tight_layout(); plt.savefig(CFG.fig_dir / "w2d4_embedding_validation.png", bbox_inches="tight"); plt.show()
