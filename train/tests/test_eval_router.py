"""eval_router genera runs/<id>/eval.json con las metricas por familia y accion (modelo diminuto, 24 ejemplos)."""
import json
import subprocess
import sys

from common import TMP, TRAIN, check, make_tiny_ckpt

ck = make_tiny_ckpt("tiny-eval")
r = subprocess.run([sys.executable, "eval_router.py", "--ckpt", str(ck), "--device", "cpu", "--limit", "24"],
                   cwd=TRAIN, capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-1200:])
check(r.returncode == 0, f"eval_router.py codigo 0 {r.stderr[-600:] if r.returncode else ''}")
rep = json.loads((TMP / "runs" / "tiny-eval" / "eval.json").read_text(encoding="utf-8"))
check(rep["overall"]["n"] == 24, "n = 24")
for k in ("accuracy", "acc_action", "abstain_correct", "hallucinations", "invalid_scripts", "ece_action", "ece_outcome"):
    check(k in rep["overall"], f"overall.{k}")
check(len(rep["by_family"]) >= 1 and all("by_action" in v for v in rep["by_family"].values()), "desglose por familia y accion")
check(len(rep["results"]) == 24 and all("reason" in x for x in rep["results"]), "resultados por ejemplo con razon de verify")
print("PASS test_eval_router")
