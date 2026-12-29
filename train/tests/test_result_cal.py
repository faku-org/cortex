"""Calibracion de resultado (#32): features, ajuste y ECE."""

from common import check

import random

from result_cal import ece_from_rows, fit_result_calibrator, predict_result_conf

rng = random.Random(0)
rows = []
for i in range(300):
    conf = rng.random()
    ok = rng.random() < (0.15 + 0.5 * conf)
    p = {a: (1 - conf) / 3 for a in ["answer", "search", "execute", "abstain"]}
    p["answer"] = conf
    rows.append(
        {
            "conf": conf,
            "probs": p,
            "ok": ok,
            "not_found": rng.random() < 0.2,
            "invalid_script": False,
            "exec_error": False,
        }
    )
cal = fit_result_calibrator(rows)
check(
    len(cal["coef"]) == len(cal["features"]) == 2,
    "calibrador con 2 features (conf, not_found)",
)
check(0 <= cal["ece_result_after"] <= 1, "ece_result_after en [0,1]")
for r in rows:
    r["result_conf"] = predict_result_conf(cal, r)
before = cal["ece_action_before"]
after = ece_from_rows(rows)
check(
    after <= before + 0.05,
    f"ECE resultado ({after:.3f}) no peor que ECE accion ({before:.3f})",
)
print("PASS test_result_cal")
