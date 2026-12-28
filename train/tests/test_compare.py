"""compare.py arma la tabla markdown lado a lado con dos eval.json falsos (router vs answer_only)."""
import json
import subprocess
import sys

from common import TMP, TRAIN, check


def fam(acc, hal, n=10):
    return {"n": n, "accuracy": acc, "hallucination_rate": hal, "hallucinations": round(hal * n)}


router = {"run": "fake-router", "mode": "router", "test": "t.jsonl",
          "overall": {"n": 40, "accuracy": 0.75, "hallucination_rate": 0.05, "hallucinations": 2, "abstain_correct": 0.9,
                      "ece_action": 0.04, "ece_outcome": 0.1, "invalid_scripts": 3},
          "by_family": {"hechos": fam(0.8, 0.0), "aritmetica": fam(0.9, 0.1), "imposibles": fam(0.9, 0.1)}}
base = {"run": "fake-base", "mode": "answer_only", "test": "t.jsonl",
        "overall": {"n": 40, "accuracy": 0.3, "hallucination_rate": 0.6, "hallucinations": 24, "abstain_correct": 0.0,
                    "ece_action": None, "ece_outcome": None, "invalid_scripts": None},
        "by_family": {"hechos": fam(0.5, 0.5), "aritmetica": fam(0.2, 0.8), "imposibles": fam(0.0, 1.0)}}
paths = []
for name, rep in (("a", router), ("b", base)):
    p = TMP / f"eval-{name}.json"
    p.write_text(json.dumps(rep), encoding="utf-8")
    paths.append(str(p))
out = TMP / "runs" / "compare-test.md"
r = subprocess.run([sys.executable, "compare.py", *paths, "--out", str(out)], cwd=TRAIN, capture_output=True, text=True, encoding="utf-8")
print(r.stdout)
check(r.returncode == 0, f"compare.py codigo 0 {r.stderr[-500:] if r.returncode else ''}")
md = out.read_text(encoding="utf-8")
check(md.strip() in r.stdout, "imprime lo mismo que escribe")
check("fake-router (router)" in md and "fake-base (answer_only)" in md, "columnas por run y modo")
check("| hechos | 80.0% / 0.0% (n=10) | 50.0% / 50.0% (n=10) |" in md, "fila por familia: exactitud / alucinacion lado a lado")
check("| ECE accion | 0.040 | - |" in md and "| scripts invalidos | 3 | - |" in md, "ECE y scripts invalidos: valor o '-'")
check("| abstenciones correctas | 90.0% | 0.0% |" in md, "abstenciones correctas")
r1 = subprocess.run([sys.executable, "compare.py", paths[0]], cwd=TRAIN, capture_output=True, text=True)
check(r1.returncode != 0, "con un solo eval.json falla")
print("PASS test_compare")
