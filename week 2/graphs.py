"""Analysis-graph builders shared by Week 2 (built from the Week 1 node/edge CSVs)."""
from __future__ import annotations

import itertools

import networkx as nx
import pandas as pd

from .config import CFG

IDENTITY_EDGES = {"device": "edges_uses_device", "ip": "edges_logged_in_from", "phone": "edges_has_phone", "doc": "edges_has_id_doc"}


def load_edges(name: str, cfg=CFG) -> pd.DataFrame:
    return pd.read_csv(cfg.graph_dir / f"{name}.csv")


def load_labels(cfg=CFG) -> pd.DataFrame:
    """Ground truth (simulation only): used for VALIDATION, never to build a graph or fit a score."""
    return pd.read_csv(cfg.raw_dir / "_labels_users.csv")


def account_owner(cfg=CFG) -> dict:
    o = load_edges("edges_owns", cfg)
    return dict(zip(o.dst_id, o.src_id))


def transfer_graph(cfg=CFG, completed_only: bool = True, directed: bool = True):
    """Account-level money graph. Edge attributes: n (transfers), amount (total INR)."""
    tx = load_edges("edges_transferred_to", cfg)
    if completed_only:
        tx = tx[tx.status == "completed"]
    agg = tx.groupby(["src_id", "dst_id"]).agg(n=("txn_id", "size"), amount=("amount", "sum")).reset_index()
    G = nx.DiGraph() if directed else nx.Graph()
    for r in agg.itertuples():
        if directed or not G.has_edge(r.src_id, r.dst_id):
            G.add_edge(r.src_id, r.dst_id, n=r.n, amount=r.amount)
        else:                                     # merge reverse edges when undirected
            G[r.src_id][r.dst_id]["n"] += r.n
            G[r.src_id][r.dst_id]["amount"] += r.amount
    nodes = pd.read_csv(cfg.graph_dir / "nodes_account.csv")
    G.add_nodes_from(nodes.account_id)
    nx.set_node_attributes(G, dict(zip(nodes.account_id, nodes.is_external)), "is_external")
    return G


def identity_links(cfg=CFG) -> dict[str, pd.Series]:
    return {k: load_edges(t, cfg).groupby("dst_id").src_id.apply(list) for k, t in IDENTITY_EDGES.items()}


def user_identity_graph(cfg=CFG, max_hub: int = 20, kinds=("device", "ip", "phone", "doc")) -> nx.Graph:
    """User-to-user graph: edge weight = number of DIFFERENT entity types two users share (hubs > max_hub ignored)."""
    users = pd.read_csv(cfg.graph_dir / "nodes_user.csv").user_id
    links, pair = identity_links(cfg), {}
    for k in kinds:
        for ent, us in links[k].items():
            us = sorted(set(us))
            if 2 <= len(us) <= max_hub:
                for a, b in itertools.combinations(us, 2):
                    pair.setdefault((a, b), set()).add(k)
    G = nx.Graph()
    G.add_nodes_from(users)
    G.add_weighted_edges_from((a, b, len(s)) for (a, b), s in pair.items())
    return G


def hetero_graph(cfg=CFG, include_identity: bool = True) -> tuple[nx.Graph, dict]:
    """One undirected graph over ALL entities (User, Account, Device, IPAddress, Phone, IdentityDoc).
    Node ids are prefixed by type so keys cannot collide. Returns (graph, node_type dict)."""
    G, typ = nx.Graph(), {}

    def add_nodes(file, col, label, prefix=""):
        for v in pd.read_csv(cfg.graph_dir / file)[col]:
            n = prefix + v
            G.add_node(n); typ[n] = label

    add_nodes("nodes_user.csv", "user_id", "User"); add_nodes("nodes_account.csv", "account_id", "Account")
    own = load_edges("edges_owns", cfg)
    G.add_edges_from(zip(own.src_id, own.dst_id))
    tr = load_edges("edges_transferred_to", cfg)
    tr = tr[tr.status == "completed"].groupby(["src_id", "dst_id"]).size().reset_index(name="n")
    G.add_weighted_edges_from(zip(tr.src_id, tr.dst_id, tr.n))
    if include_identity:
        add_nodes("nodes_device.csv", "device_id", "Device"); add_nodes("nodes_ip.csv", "ip_id", "IPAddress")
        add_nodes("nodes_phone.csv", "phone_hash", "Phone", "ph:"); add_nodes("nodes_iddoc.csv", "id_doc_hash", "IdentityDoc", "id:")
        pre = {"edges_uses_device": "", "edges_logged_in_from": "", "edges_has_phone": "ph:", "edges_has_id_doc": "id:"}
        for t, p in pre.items():
            e = load_edges(t, cfg)
            G.add_edges_from((s, p + d) for s, d in zip(e.src_id, e.dst_id))
    return G, typ
