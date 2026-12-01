"""Community detection helpers (Week 2, Day 3): Louvain (networkx) and Leiden (leidenalg + igraph) with ring-recovery scoring."""
from __future__ import annotations

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def louvain(G: nx.Graph, resolution: float = 1.0, seed: int = 2026) -> dict:
    comms = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    return {n: i for i, c in enumerate(comms) for n in c}


def leiden(G: nx.Graph, resolution: float = 1.0, seed: int = 2026) -> dict:
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[a], idx[b]) for a, b in G.edges], directed=False)
    g.es["weight"] = [d.get("weight", 1.0) for _, _, d in G.edges(data=True)]
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                    resolution_parameter=resolution, seed=seed, n_iterations=-1)
    return {nodes[i]: c for c, members in enumerate(part) for i in members}


def mod(G: nx.Graph, part: dict) -> float:
    groups = {}
    for n, c in part.items():
        groups.setdefault(c, set()).add(n)
    return modularity(G, list(groups.values()), weight="weight")


def ring_recovery(part: dict, entity_ring: dict) -> pd.DataFrame:
    """For each fraud ring: share of its members landing in its best community (recovery) and how pure that community is."""
    sizes = pd.Series(part).value_counts()
    rows = []
    for ring in sorted({r for r in entity_ring.values() if r}):
        members = [e for e, r in entity_ring.items() if r == ring and e in part]
        cs = pd.Series([part[m] for m in members]).value_counts()
        best, hit = cs.index[0], int(cs.iloc[0])
        rows.append({"ring": ring, "members": len(members), "in_best_community": hit, "recovery": hit / len(members),
                     "community_size": int(sizes[best]), "purity": hit / int(sizes[best])})
    return pd.DataFrame(rows)


def partition_scores(part: dict, entity_ring: dict) -> dict:
    fraud = [e for e, r in entity_ring.items() if r and e in part]
    rr = ring_recovery(part, entity_ring)
    return {"communities": len(set(part.values())), "largest": int(pd.Series(part).value_counts().iloc[0]),
            "mean_ring_recovery": rr.recovery.mean(), "mean_ring_purity": rr.purity.mean(),
            "rings_recovered_90": int(((rr.recovery >= .9) & (rr.purity >= .9)).sum()),
            "ari_fraud_rings": adjusted_rand_score([entity_ring[e] for e in fraud], [part[e] for e in fraud]),
            "nmi_fraud_rings": normalized_mutual_info_score([entity_ring[e] for e in fraud], [part[e] for e in fraud])}
