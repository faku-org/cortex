"""Calibracion post-hoc de la confianza del resultado final (#32).

El router da P(accion) calibrada, pero esa confianza no mide si el resultado final es correcto
(ECE de resultado 0.475 en 2026-11-17). Aca se ajusta una regresion logistica chica sobre features
disponibles en inferencia (confianza de accion, probs por accion, entropia, flags de not_found /
script invalido / error de ejecucion) contra `verify.ok` en un split de desarrollo (val + augment-val).

Uso: features(row) -> vector; fit_result_calibrator(rows) -> dict; predict_result_conf(cal, row).
"""

import math

import torch

from router import ece

# Dos features que transfieren al externo: la confianza de accion y si el search dio not_found.
# Probar 10 features (probs por accion, entropia, flags) daba ECE 0.062 en sintetico pero 0.503
# en externo por sobreajuste al dev sintetico; esta version simple da ~0.03 / ~0.27.
FEATURES = ["conf", "not_found"]


def features(row: dict) -> list[float]:
    conf = float(row.get("conf") or 0.0)
    return [conf, 1.0 if row.get("not_found") else 0.0]


def fit_result_calibrator(rows: list[dict], l2: float = 0.01) -> dict:
    """Ajusta logistica P(ok | features) por LBFGS; devuelve dict serializable en JSON."""
    if not rows:
        raise ValueError("sin filas para calibrar el resultado")
    x = torch.tensor([features(r) for r in rows], dtype=torch.float32)
    # normalizar features (media 0, std 1) para que L2 sea comparable
    mu = x.mean(0)
    sd = x.std(0).clamp(min=1e-6)
    z = (x - mu) / sd
    y = torch.tensor(
        [1.0 if r.get("ok", False) else 0.0 for r in rows], dtype=torch.float32
    )
    w = torch.zeros(x.size(1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    def loss_fn():
        logits = z @ w + b
        return (
            torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            + l2 * (w * w).mean()
        )

    opt = torch.optim.LBFGS([w, b], lr=0.2, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits = z @ w + b
        result_conf = torch.sigmoid(logits)
        conf = torch.tensor([float(r.get("conf") or 0.0) for r in rows])
        ok = y.bool()
        cal = {
            "features": FEATURES,
            "mean": mu.tolist(),
            "std": sd.tolist(),
            "coef": w.tolist(),
            "intercept": float(b.item()),
            "n": len(rows),
            "ece_action_before": ece(conf, ok),
            "ece_result_after": ece(result_conf, ok),
            "accuracy": float(ok.float().mean().item()),
            "result_conf_mean": float(result_conf.mean().item()),
        }
    return cal


def predict_result_conf(cal: dict, row: dict) -> float:
    x = features(row)
    z = [(xi - m) / s for xi, m, s in zip(x, cal["mean"], cal["std"])]
    logit = cal["intercept"] + sum(wi * zi for wi, zi in zip(cal["coef"], z))
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


def ece_from_rows(rows: list[dict]) -> float:
    conf = torch.tensor([float(r.get("result_conf") or 0.0) for r in rows])
    ok = torch.tensor([bool(r.get("ok")) for r in rows])
    return ece(conf, ok)
