import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fg import neo4j_gen  # noqa: E402
from fg.config import CFG  # noqa: E402
from fg.ingest import ingest_kuzu, kuzu_ddl  # noqa: E402
from fg.profile import PUBLIC, quality_checks  # noqa: E402
from fg.simulate import simulate  # noqa: E402
from fg.transform import SCHEMA, build_graph, clean, referential_check, write_graph_csv  # noqa: E402


@pytest.fixture(scope="module")
def tables():
    return simulate()


@pytest.fixture(scope="module")
def graph(tables):
    cleaned, _ = clean({k: v for k, v in tables.items() if k in PUBLIC})
    return cleaned, build_graph(cleaned)


def test_simulation_embeds_rings_and_defects(tables):
    lab = tables["_labels_users"]
    assert lab.is_fraud.sum() > 100 and lab.ring_id.replace("", pd.NA).nunique() == CFG.n_rings
    qc = quality_checks(tables).set_index("check")
    assert qc.loc["duplicate txn_id", "issue_rows"] == 25                 # injected defects are detectable
    assert qc.loc["to_account not in accounts", "issue_rows"] == 12


def test_cleaning_removes_every_high_severity_defect(graph):
    tx = graph[0]["transactions"]
    assert tx.txn_id.is_unique and tx.amount.notna().all() and (tx.amount > 0).all()
    assert tx.to_account.isin(set(graph[0]["accounts"].account_id)).all()


def test_graph_has_no_dangling_edges(graph):
    ref = referential_check(graph[1])
    assert ref.missing_src.sum() == 0 and ref.missing_dst.sum() == 0


def test_every_file_matches_schema(graph):
    for spec in SCHEMA["edges"].values():
        assert list(graph[1][spec["file"][:-4]].columns) == ["src_id", "dst_id", *spec["props"]]
    for spec in SCHEMA["nodes"].values():
        assert list(graph[1][spec["file"][:-4]].columns) == list(spec["props"])


def test_neo4j_and_kuzu_scripts_cover_schema():
    cy, ddl = neo4j_gen.load_csv(), kuzu_ddl()
    for label in SCHEMA["nodes"]:
        assert f"CREATE (:{label} " in cy and any(s.startswith(f"CREATE NODE TABLE {label}(") for s in ddl)
    for etype in SCHEMA["edges"]:
        assert f"-[:{etype}" in cy and any(s.startswith(f"CREATE REL TABLE {etype}(") for s in ddl)


def test_kuzu_ingestion_reconciles(graph, tmp_path):
    write_graph_csv(graph[1], tmp_path / "g")
    _, rep = ingest_kuzu(tmp_path / "g", tmp_path / "db")
    expected = {**{k: len(graph[1][s["file"][:-4]]) for k, s in SCHEMA["nodes"].items()},
                **{k: len(graph[1][s["file"][:-4]]) for k, s in SCHEMA["edges"].items()}}
    assert dict(zip(rep.name, rep.loaded)) == expected
