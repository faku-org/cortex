"""Corre todos los tests de train/tests (CPU). Uso: train/.venv/Scripts/python.exe train/tests/run_all.py"""

import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
fails = 0
for t in [
    "test_sft.py",
    "test_calibrate.py",
    "test_result_cal.py",
    "test_runtime.py",
    "test_copy_constraint.py",
    "test_chain.py",
    "test_eval_router.py",
    "test_compare.py",
    "test_adapter.py",
    "test_hive_math.py",
    "test_hive_h1.py",
    "test_hive_h1_replay.py",
    "test_hive_compose.py",
    "test_wegraph.py",
    "test_kv_cache.py",
    "test_grammar.py",
    "test_serve_openai.py",
    "test_audit_trace.py",
    "test_hybrid_router.py",
    "test_hybrid_router_b.py",
    "test_hybrid_router_c.py",
    "test_runtime_exec.py",
]:
    print(f"=== {t}", flush=True)
    r = subprocess.run([sys.executable, t], cwd=here)
    fails += r.returncode != 0
print("TODOS OK" if not fails else f"{fails} test(s) fallaron")
sys.exit(1 if fails else 0)
