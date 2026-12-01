# Week 2 Mid-Project Review - Deep Graph Network Analytics for Syndicated Fraud Detection

## Checklist
| criterion                                                       | status   | evidence                                                                |
|:----------------------------------------------------------------|:---------|:------------------------------------------------------------------------|
| 1. Relational data transformed into a persistent property graph | PASS     | 36,043 nodes and 92,660 edges after re-opening from disk                |
| 2a. Graph embeddings generated for every entity                 | PASS     | 6 embedding matrices; 36,043 entities (full graph), 14,217 (money-only) |
| 2b. Embeddings validated: they separate fraud on unseen rings   | PASS     | AUC 1.000 (full), 0.946 (money-only)                                    |
| 2c. Embeddings validated: neighbours are meaningful             | PASS     | 0.92                                                                    |
| 3. Macro-level community clusters identified                    | PASS     | 12 of 12 rings; 52 communities; modularity 0.699                        |

## All methods on one scale
| day   | method                                   | metric                  |   value | reading                                                 |
|:------|:-----------------------------------------|:------------------------|--------:|:--------------------------------------------------------|
| Day 1 | total INR moved by the account           | AUC                     |   0.998 | easy (simulated fraud moves unrealistically large sums) |
| Day 1 | number of distinct senders               | AUC                     |   0.793 |                                                         |
| Day 2 | betweenness centrality                   | AUC                     |   0.617 | weak: the top-15 are all legitimate hubs                |
| Day 2 | hops to a cash-out account               | AUC                     |   0.974 | strong, but only rings pay external accounts here       |
| Day 3 | Leiden on combined graph                 | rings recovered (of 12) |  12.000 | identity + money ties                                   |
| Day 3 | Leiden on money-only graph, resolution 1 | rings recovered (of 12) |   6.000 | hard: purity only 0.64                                  |
| Day 3 | Leiden on money-only graph, resolution 4 | rings recovered (of 12) |  10.000 | hard: tuning matters                                    |
| Day 4 | baseline: KYC level + #accounts          | AUC, rings held out     |   0.961 | a trivial baseline is already strong                    |
| Day 4 | GraphSAGE structure-only, full graph     | AUC, rings held out     |   1.000 |                                                         |
| Day 4 | GraphSAGE structure-only, money-only     | AUC, rings held out     |   0.946 | hard                                                    |
| Day 4 | Node2Vec, money-only                     | AUC, rings held out     |   0.024 | does not transfer to unseen rings                       |
| Day 4 | Node2Vec nearest neighbours in same ring | share                   |   0.924 | good for clustering, not for scoring                    |

## What this does NOT establish (read before presenting)
- **The simulated fraud is too easy.** A trivial baseline (KYC level + number of accounts) already reaches AUC 0.96, total amount moved reaches 1.00, and the combined-graph communities are perfect. These are pipeline checks, not accuracy claims.
- **Node2Vec does not transfer to unseen rings.** Its vectors encode *where* a node sits, so they cluster rings beautifully (neighbour purity 0.92) but a classifier trained on other rings scores AUC 0.02-0.60. Use it for similarity and clustering; use GraphSAGE-style inductive embeddings for scoring.
- **Betweenness centrality did not flag fraud** (AUC 0.62); the busiest brokers are legitimate hubs. It is an exploration tool here, not a feature to lean on.
- **On the hard money-only graph, communities are less clean:** at the default resolution only 6 of 12 rings are recovered at purity >= 0.9 (purity 0.64); raising the resolution helps. Purity also falls to 0.61 when 90% of identity ties are missing.
- **Tooling substitutions:** GraphSAGE was written in JAX (no PyTorch wheel could be installed), and community detection / centrality ran in networkx, igraph and leidenalg rather than Neo4j Graph Data Science, because no Neo4j server was available. Betweenness is a sampled estimate (500 sources).
- Node2Vec uses multi-threaded training, so AUCs move by about +/-0.02 between runs.
- Labels were used only to validate, never to build graphs, embeddings or community scores.
