"""Node embeddings (Week 2, Day 4): Node2Vec (biased random walks + skip-gram) and GraphSAGE (inductive, JAX).

PyTorch Geometric is the usual GraphSAGE library, but no PyTorch wheel could be installed in the build environment (disk limit),
so GraphSAGE is implemented directly in JAX: mean aggregator, two layers, GraphSAGE's unsupervised random-walk co-occurrence loss.
"""
from __future__ import annotations

import numpy as np
import networkx as nx


def _index(G: nx.Graph):
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    nbrs = [[] for _ in nodes]
    for a, b in G.edges:
        nbrs[idx[a]].append(idx[b]); nbrs[idx[b]].append(idx[a])
    return nodes, idx, nbrs


def node2vec_walks(G: nx.Graph, num_walks=5, walk_length=20, p=1.0, q=0.5, seed=2026):
    """Second-order biased walks (Grover & Leskovec 2016) via rejection sampling.
    q < 1 pushes walks outward (structural/community exploration); p controls returning to the previous node."""
    rng = np.random.default_rng(seed)
    nodes, idx, nbrs = _index(G)
    nset = [set(n) for n in nbrs]
    top = max(1 / p, 1.0, 1 / q)
    walks = []
    for _ in range(num_walks):
        for s in rng.permutation(len(nodes)):
            if not nbrs[s]:
                continue
            walk = [s]
            while len(walk) < walk_length:
                cur = walk[-1]
                cand = nbrs[cur]
                if len(walk) == 1:
                    walk.append(cand[rng.integers(len(cand))]); continue
                prev = walk[-2]
                while True:
                    x = cand[rng.integers(len(cand))]
                    w = 1 / p if x == prev else (1.0 if x in nset[prev] else 1 / q)
                    if rng.random() < w / top:
                        break
                walk.append(x)
            walks.append(walk)
    return nodes, [[str(i) for i in w] for w in walks]


def node2vec(G: nx.Graph, dim=64, num_walks=5, walk_length=20, p=1.0, q=0.5, window=5, epochs=3, seed=2026):
    from gensim.models import Word2Vec
    nodes, walks = node2vec_walks(G, num_walks, walk_length, p, q, seed)
    m = Word2Vec(walks, vector_size=dim, window=window, min_count=1, sg=1, negative=5, workers=4, epochs=epochs, seed=seed)
    Z = np.zeros((len(nodes), dim), dtype=np.float32)
    for i in range(len(nodes)):
        if str(i) in m.wv:
            Z[i] = m.wv[str(i)]
    return nodes, Z


def graphsage(G: nx.Graph, X: np.ndarray, dim=64, hidden=64, steps=300, batch=8192, neg=5, lr=0.01, seed=2026, walks=None):
    """Unsupervised GraphSAGE (mean aggregator, 2 layers). X: (n_nodes, n_features) in the order of G.nodes.
    Returns (embeddings, loss_history)."""
    import jax
    import jax.numpy as jnp
    import optax

    nodes, idx, nbrs = _index(G)
    n = len(nodes)
    src = np.array([i for i, nb in enumerate(nbrs) for _ in nb]); dst = np.array([j for nb in nbrs for j in nb])
    deg = np.maximum(np.bincount(dst, minlength=n), 1).astype(np.float32)[:, None]
    src_j, dst_j, deg_j = jnp.array(src), jnp.array(dst), jnp.array(deg)

    def mean_neigh(H):
        return jax.ops.segment_sum(H[src_j], dst_j, num_segments=n) / deg_j

    rng = np.random.default_rng(seed)
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    f = X.shape[1]
    glorot = lambda k, a, b: jax.random.normal(k, (a, b)) * np.sqrt(2.0 / (a + b))
    params = {"s1": glorot(k1, f, hidden), "n1": glorot(k2, f, hidden), "s2": glorot(k3, hidden, dim), "n2": glorot(k4, hidden, dim)}
    Xj = jnp.array(X, dtype=jnp.float32)

    def encode(p):
        h = jax.nn.relu(Xj @ p["s1"] + mean_neigh(Xj) @ p["n1"])
        h = h / (jnp.linalg.norm(h, axis=1, keepdims=True) + 1e-8)
        z = h @ p["s2"] + mean_neigh(h) @ p["n2"]
        return z / (jnp.linalg.norm(z, axis=1, keepdims=True) + 1e-8)

    # positive pairs: nodes that co-occur within 2 steps of a short random walk (GraphSAGE's unsupervised objective)
    if walks is None:
        _, walks = node2vec_walks(G, num_walks=3, walk_length=6, p=1.0, q=1.0, seed=seed)
    W = np.array([[int(x) for x in w[:6]] for w in walks if len(w) >= 6])
    pos = np.concatenate([np.stack([W[:, 0], W[:, 1]], 1), np.stack([W[:, 0], W[:, 2]], 1), np.stack([W[:, 1], W[:, 2]], 1)])
    pos_j = jnp.array(pos)

    def loss_fn(p, bi, ni):
        Z = encode(p)
        zu, zv = Z[pos_j[bi, 0]], Z[pos_j[bi, 1]]
        zn = Z[ni]
        lp = jax.nn.log_sigmoid(10 * jnp.sum(zu * zv, 1))
        ln = jax.nn.log_sigmoid(-10 * jnp.einsum("bd,bkd->bk", zu, zn)).sum(1)
        return -(lp + ln).mean()

    opt = optax.adam(lr)
    state = opt.init(params)

    @jax.jit
    def step(p, s, bi, ni):
        l, g = jax.value_and_grad(loss_fn)(p, bi, ni)
        up, s = opt.update(g, s)
        return optax.apply_updates(p, up), s, l

    hist = []
    for t in range(steps):
        bi = jnp.array(rng.integers(0, len(pos), batch)); ni = jnp.array(rng.integers(0, n, (batch, neg)))
        params, state, l = step(params, state, bi, ni)
        hist.append(float(l))
    return nodes, np.array(encode(params)), hist


def node_features(G: nx.Graph, typ: dict, extra: dict | None = None) -> np.ndarray:
    """Small, label-free feature matrix: node-type one-hot, log degree, plus optional per-node extras (dict node -> list)."""
    types = ["User", "Account", "Device", "IPAddress", "Phone", "IdentityDoc"]
    rows = []
    for nd in G.nodes:
        oh = [1.0 if typ[nd] == t else 0.0 for t in types]
        rows.append(oh + [np.log1p(G.degree(nd))] + (extra.get(nd, [0.0, 0.0, 0.0]) if extra else [0.0, 0.0, 0.0]))
    X = np.array(rows, dtype=np.float32)
    mu, sd = X[:, 6:].mean(0), X[:, 6:].std(0) + 1e-6
    X[:, 6:] = (X[:, 6:] - mu) / sd
    return X
