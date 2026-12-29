"""eval_router genera runs/<id>/eval.json con las metricas por familia y accion (modelo diminuto, 24 ejemplos)."""

import json
import subprocess
import sys

from common import TMP, TRAIN, check, make_tiny_ckpt

ck = make_tiny_ckpt("tiny-eval")
r = subprocess.run(
    [
        sys.executable,
        "eval_router.py",
        "--ckpt",
        str(ck),
        "--device",
        "cpu",
        "--limit",
        "24",
    ],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    encoding="utf-8",
)
print(r.stdout[-1200:])
check(
    r.returncode == 0,
    f"eval_router.py codigo 0 {r.stderr[-600:] if r.returncode else ''}",
)
rep = json.loads((TMP / "runs" / "tiny-eval" / "eval.json").read_text(encoding="utf-8"))
check(rep["overall"]["n"] == 24, "n = 24")
for k in (
    "accuracy",
    "acc_action",
    "abstain_correct",
    "hallucinations",
    "invalid_scripts",
    "ece_action",
    "ece_outcome",
):
    check(k in rep["overall"], f"overall.{k}")
check(
    len(rep["by_family"]) >= 1
    and all("by_action" in v and "by_subtype" in v for v in rep["by_family"].values()),
    "desglose por familia, accion y subtipo",
)
check(
    len(rep["results"]) == 24 and all("reason" in x for x in rep["results"]),
    "resultados por ejemplo con razon de verify",
)
check(rep["mode"] == "router", "eval.json: mode = router")

# --- answer_only: genera directo y puntua con verify.ts ------------------------------------------------
ao_path = TMP / "runs" / "tiny-eval" / "eval-ao.json"
r = subprocess.run(
    [
        sys.executable,
        "eval_router.py",
        "--ckpt",
        str(ck),
        "--mode",
        "answer_only",
        "--device",
        "cpu",
        "--limit",
        "24",
        "--out",
        str(ao_path),
    ],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    encoding="utf-8",
)
print(r.stdout[-1200:])
check(
    r.returncode == 0,
    f"eval_router.py --mode answer_only codigo 0 {r.stderr[-600:] if r.returncode else ''}",
)
ao = json.loads(ao_path.read_text(encoding="utf-8"))
check(
    ao["mode"] == "answer_only" and ao["overall"]["n"] == 24,
    "eval answer_only: mode y n = 24",
)
check(
    all(x["pred"] == "answer" for x in ao["results"]),
    "answer_only: nunca emite otra accion",
)
ab = [x for x in ao["results"] if x["target"] == "abstain"]
check(
    ab
    and ao["overall"]["abstain_correct"] == 0
    and all(x["hallucination"] and not x["ok"] for x in ab),
    "unknown/imposibles: toda respuesta es alucinacion, abstain_correct = 0",
)
check(
    ao["overall"]["ece_action"] is None and ao["overall"]["invalid_scripts"] is None,
    "sin confianza ni scripts: ece/invalid_scripts = null",
)
check(
    all(
        k in ao["overall"] for k in ("accuracy", "hallucinations", "hallucination_rate")
    )
    and len(ao["by_family"]) >= 1,
    "metricas comparables por familia",
)
# --- reglas: la accion se puntua por el desenlace de la cadena --------------------------------------------
from eval_router import action_ok, summarize  # noqa: E402

check(
    action_ok("reglas", "execute", "search", "execute"),
    "reglas: search -> execute cuenta como execute",
)
check(
    action_ok("reglas", "abstain", "search", "abstain"),
    "reglas: search -> not_found cuenta como abstain",
)
check(
    not action_ok("reglas", "abstain", "search", "execute"),
    "reglas: inventar tras buscar es error",
)
check(
    not action_ok("facts", "abstain", "search", "abstain"),
    "otras familias: se compara la primera accion",
)
row = lambda tgt, pred, fin, ok: {
    "family": "reglas",
    "target": tgt,
    "pred": pred,
    "pred_final": fin,
    "ok": ok,
    "conf": 0.9,
    "act_ok": action_ok("reglas", tgt, pred, fin),
    "hallucination": False,
    "invalid_script": False,
    "exec_error": False,
    "retrieval_hit": None,
    "signature": "ok",
}
s = summarize(
    [
        row("execute", "search", "execute", True),
        row("abstain", "search", "execute", False),
    ]
)
check(s["acc_action"] == 0.5, "summarize usa act_ok")
print("PASS test_eval_router")
