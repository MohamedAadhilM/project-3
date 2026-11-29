# Week 1 Summary - Deep Graph Network Analytics for Syndicated Fraud Detection

## Plan vs delivery
| requirement                                                                                         | status   | evidence                                                                                                        |
|:----------------------------------------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------------------------------|
| Extract relational transactional datasets and entity metadata                                       | DONE     | 58,968 transactions + users, accounts, devices, IPs (simulated, real schema)                                    |
| Architect a scalable property graph model (users, devices, bank accounts; transactions, shared IPs) | DONE     | 6 node labels, 6 relationship types; schema in results/w1d2_graph_schema.json                                   |
| Ingest the modelled data into a graph database engine                                               | DONE     | 36,043 nodes and 92,660 relationships; all 12 types reconcile (Kuzu run; Neo4j scripts generated, not executed) |

## What the graph already shows
- 60 devices are shared by 3+ users; 9 identity documents are used by 2+ users.
- Baseline rules (labels used only to validate): best is **R3  shares 2+ DIFFERENT link types with another user** with precision 1.00 and recall 1.00.
- R1 (a big shared-identity component) catches every fraud user but flags 844 users in total, mostly legitimate chains
  (precision 0.16); removing hubs (R2) barely helps.
- **R3 and R4 score a perfect 1.00 F1. Treat that as a warning about the simulator, not a success story:** the simulated rings
  share every kind of link and move money in clean cycles, so they are far easier to separate than real fraud. Week 2-3 should add
  harder rings (partial overlap, noise, camouflage transactions) before any accuracy is claimed.

## Honest flags
- The data are simulated with embedded fraud rings; real data will be messier and fraud far rarer.
- Neo4j scripts were generated and consistency-checked but not run (no server in the build environment); the load was executed on Kuzu.
- Ground-truth labels exist only because the data are simulated; they are never used to build the graph.
- Rule performance is measured on data the simulator built, so treat it as a pipeline sanity check, not an accuracy claim.
