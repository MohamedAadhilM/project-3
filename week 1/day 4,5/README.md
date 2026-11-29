# Deep Graph Network Analytics for Syndicated Fraud Detection — Week 1

**Project 3 · Enterprise-Level Data Analytics.** Week 1 builds the data and graph foundation: relational extracts → property-graph
model → graph database, validated end to end.

| Day | File | What it delivers |
|---|---|---|
| 1 | `weeks/week1_day1_data_extraction.py` | Relational extracts (transactions + users, accounts, devices, IPs), schema profile, quality report |
| 2 | `weeks/week1_day2_property_graph_model.py` | Cleaning, 6-node-label / 6-relationship property-graph model, node/edge CSVs, schema diagram |
| 3 | `weeks/week1_day3_neo4j_scripts.py` | Neo4j constraints, indexes, `LOAD CSV`, bulk-import files, Docker Compose, consistency checks |
| 4 | `weeks/week1_day4_graph_ingestion.py` | Load into a graph database (Kuzu, tested) + Neo4j loader; count reconciliation; first queries |
| 5 | `weeks/week1_day5_validation_documentation.py` | Graph profile, baseline rules, ring visualisation, Week 1 checklist and summary |

```bash
pip install -r requirements.txt
python run_all.py --fresh        # all five days + tests (about 20 seconds)
docker compose up -d             # optional: Neo4j with APOC + GDS; then load with neo4j/load_csv.cypher
```

## Design in one paragraph
Accounts are the money nodes and a transfer is an edge `Account-[TRANSFERRED_TO]->Account`, so cycles and flows are native.
Devices, IP addresses, phones and identity documents are **nodes, not columns**, so two fraudsters sharing one sit two hops
apart. The schema (`src/fg/transform.py::SCHEMA`) is the single source of truth: Neo4j scripts and the Kuzu DDL are generated from it.

## Honest limits
Data are simulated (with embedded fraud rings and deliberate defects) because the project plan gives none; real extracts
following the schema in `src/fg/simulate.py` can replace `data/raw/`. The simple baseline rules score perfectly only because the
simulated rings are unrealistically clean. Neo4j was not started in the build environment; the load ran on Kuzu and the Neo4j
scripts are generated and consistency-checked but untested against a live server.
