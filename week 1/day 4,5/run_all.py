"""Run Project 3 Week 1 end to end (Days 1-5) and the tests.   python run_all.py [--fresh]"""
import os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["week1_day1_data_extraction.py", "week1_day2_property_graph_model.py", "week1_day3_neo4j_scripts.py",
         "week1_day4_graph_ingestion.py", "week1_day5_validation_documentation.py"]

if "--fresh" in sys.argv:
    for d in ("data/raw", "data/graph", "data/neo4j_import", "data/graph_db", "results", "reports", "neo4j"):
        p = ROOT / d
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONWARNINGS": "ignore"}
log, failed = [], False
for s in STEPS:
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "weeks" / s)], cwd=ROOT / "weeks", env=env, capture_output=True, text=True)
    log.append(f"{'OK  ' if r.returncode == 0 else 'FAIL'} {s:42s} {time.time() - t:5.1f}s")
    print(log[-1], flush=True)
    if r.returncode:
        print(r.stderr[-1500:]); failed = True; break
t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")], cwd=ROOT, env=env,
                   capture_output=True, text=True)
log.append(("OK   pytest: " if t.returncode == 0 else "FAIL pytest: ") + (t.stdout.strip().splitlines() or [""])[-1])
print(log[-1])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "run_log.txt").write_text("\n".join(log) + "\n")
sys.exit(1 if failed or t.returncode else 0)
