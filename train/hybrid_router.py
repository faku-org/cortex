"""Hybrid Hive module router: syntax rules, learned head, and uncertainty.

Targets: math, biology, base, abstain.
Does not use the H1 CONTRACT_DOMAINS template strings.
"""

from __future__ import annotations

import math
import re
import unicodedata

ROUTES = ("math", "biology", "base", "abstain")
ROUTE_IDS = {r: i for i, r in enumerate(ROUTES)}

ARITH_RE = re.compile(
    r"\d+\s*(?:mas|más|\+|menos|-|por|\*|dividido|/)\s*\d+",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"\w+", re.UNICODE)

MATH_CUES = {
    "triangulo",
    "cuadrado",
    "pentagono",
    "hexagono",
    "octogono",
    "poligono",
    "fraccion",
    "denominador",
    "numerador",
    "perimetro",
    "hipotenusa",
    "radio",
    "angulo",
    "primo",
    "ecuacion",
    "cociente",
    "producto",
    "transportador",
    "milimetro",
    "poligono",
    "vertice",
    "arista",
    "quebrado",
    "multiplo",
    "divisor",
    "raiz cuadrada",
    "area",
}
BIO_CUES = {
    "celula",
    "organulo",
    "mitocondria",
    "cloroplasto",
    "fotosintesis",
    "clorofila",
    "adn",
    "mitosis",
    "cromosoma",
    "bacteria",
    "ribosoma",
    "membrana",
    "alveolo",
    "hemoglobina",
    "insulina",
    "pancreas",
    "rinon",
    "neurona",
    "gameto",
    "savia",
    "higado",
    "pulmon",
    "corazon",
    "arteria",
    "globulo",
}


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(fold(text))


def _has_cue(folded: str, cues: set[str]) -> bool:
    return any(cue.strip() in folded for cue in cues)


def rule_route(prompt: str) -> dict:
    """Deterministic syntax and dependency rules. No dataset-template strings."""
    folded = fold(prompt)
    toks = tokens(prompt)
    arith = bool(ARITH_RE.search(prompt) or ARITH_RE.search(folded))
    math_hit = _has_cue(folded, MATH_CUES)
    bio_hit = _has_cue(folded, BIO_CUES)
    short = len(toks) <= 2
    if math_hit and bio_hit:
        return {
            "route": "abstain",
            "reason": "rule",
            "detail": "math and biology cues both present",
            "arith": arith,
            "math_cue": True,
            "bio_cue": True,
        }
    if short and not arith:
        return {
            "route": "abstain",
            "reason": "rule",
            "detail": "underspecified: two tokens or fewer",
            "arith": arith,
            "math_cue": math_hit,
            "bio_cue": bio_hit,
        }
    if arith and not math_hit and not bio_hit:
        return {
            "route": "base",
            "reason": "rule",
            "detail": "arithmetic expression, no domain adapter",
            "arith": True,
            "math_cue": False,
            "bio_cue": False,
        }
    if bio_hit and not math_hit:
        return {
            "route": "biology",
            "reason": "rule",
            "detail": "biology cue",
            "arith": arith,
            "math_cue": False,
            "bio_cue": True,
        }
    if math_hit and not bio_hit:
        return {
            "route": "math",
            "reason": "rule",
            "detail": "math cue",
            "arith": arith,
            "math_cue": True,
            "bio_cue": False,
        }
    return {
        "route": "base",
        "reason": "rule",
        "detail": "no domain cue, no arithmetic pattern",
        "arith": arith,
        "math_cue": math_hit,
        "bio_cue": bio_hit,
    }


def softmax(logits, temperature=1.0):
    t = max(float(temperature), 1e-6)
    xs = [float(x) / t for x in logits]
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    z = sum(exps)
    return [e / z for e in exps]


def learned_decision(logits, temperature=1.0) -> dict:
    probs = softmax(logits, temperature)
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top, second = order[0], order[1]
    return {
        "route": ROUTES[top],
        "probs": {ROUTES[i]: probs[i] for i in range(len(ROUTES))},
        "margin": probs[top] - probs[second],
        "confidence": probs[top],
        "reason": "learned_score",
        "detail": "argmax of calibrated 4-class head",
    }


def rule_fired(rule: dict) -> bool:
    """High-confidence cue rule: anything except the default no-cue base route."""
    return rule.get("detail") != "no domain cue, no arithmetic pattern"


def policy_decision(prompt: str, logits, temperature=1.0) -> dict:
    """Cue rule wins when it fires. Learned head only handles items with no rule."""
    rule = rule_route(prompt)
    learned = learned_decision(logits, temperature)
    disagree = rule["route"] != learned["route"]
    if rule_fired(rule):
        chosen = rule["route"]
        detail = "rule wins: " + rule["detail"]
        kind = "rule_wins"
        confidence = 1.0 if not disagree else learned["confidence"]
    else:
        chosen = learned["route"]
        detail = "no rule fired; learned head decides " + chosen
        kind = "learned_tiebreak"
        confidence = learned["confidence"]
    return {
        "route": chosen,
        "reason": kind,
        "detail": detail,
        "rule": rule,
        "learned": learned,
        "disagree": disagree,
        "low_margin": False,
        "margin": learned["margin"],
        "confidence": confidence,
        "probs": learned["probs"],
        "arith": bool(rule.get("arith")),
    }


def adapter_confidence(probs) -> float:
    """Learned probability mass on the two adapter routes."""
    if isinstance(probs, dict):
        return float(probs["math"] + probs["biology"])
    return float(probs[ROUTE_IDS["math"]] + probs[ROUTE_IDS["biology"]])


def guard_decision(prompt: str, logits, temperature=1.0, tau=0.5) -> dict:
    """Rule-wins policy plus a calibrated OOD guard for no-rule items.

    When a cue rule fires the rule wins, as in policy_decision. When no rule
    fires, the learned head may only pick an adapter if its adapter
    probability mass reaches tau (fit on val). Otherwise the route falls
    back to the better of base/abstain under the learned head. No template
    matching is involved.
    """
    dec = policy_decision(prompt, logits, temperature)
    if rule_fired(dec["rule"]):
        return dec
    learned = dec["learned"]
    probs = learned["probs"]
    conf = adapter_confidence(probs)
    if learned["route"] in ("math", "biology") and conf >= tau:
        dec["reason"] = "guard_pass"
        dec["detail"] = (
            f"no rule fired; adapter confidence {conf:.3f} >= tau {tau:.2f}; "
            + learned["route"]
        )
        dec["confidence"] = learned["confidence"]
        return dec
    base_p = float(probs["base"])
    abstain_p = float(probs["abstain"])
    fallback = "base" if base_p >= abstain_p else "abstain"
    dec["route"] = fallback
    dec["reason"] = "guard_block"
    dec["detail"] = (
        f"no rule fired; adapter confidence {conf:.3f} < tau {tau:.2f}; "
        + f"fallback {fallback}"
    )
    dec["confidence"] = max(base_p, abstain_p)
    return dec


def fit_ood_threshold(prompts, logits, gold_routes, temperature=1.0):
    """Pick tau on val no-rule items by exact-route accuracy of guard_decision."""
    best_tau, best_acc, best_n = 0.5, -1.0, 0
    candidates = [i / 20 for i in range(1, 20)]
    rows = [
        (p, lg, g)
        for p, lg, g in zip(prompts, logits, gold_routes)
        if not rule_fired(rule_route(p))
    ]
    best_n = len(rows)
    if not rows:
        return {"tau": 0.5, "val_acc": None, "n_no_rule_val": 0}
    for tau in candidates:
        correct = sum(
            int(guard_decision(p, lg, temperature, tau)["route"] == g)
            for p, lg, g in rows
        )
        acc = correct / len(rows)
        if acc > best_acc or (acc == best_acc and tau > best_tau):
            best_acc, best_tau = acc, tau
    return {"tau": best_tau, "val_acc": best_acc, "n_no_rule_val": best_n}


def hybrid_decision(prompt: str, logits, temperature=1.0, margin_min=0.15) -> dict:
    rule = rule_route(prompt)
    learned = learned_decision(logits, temperature)
    disagree = rule["route"] != learned["route"]
    low_margin = learned["margin"] < margin_min
    if rule["route"] == "abstain":
        chosen = "abstain"
        detail = "rule abstain: " + rule["detail"]
        kind = "rule"
    elif disagree or low_margin:
        if rule["route"] == "base" or learned["route"] == "base":
            chosen = "base"
        else:
            chosen = "abstain"
        detail = (
            "uncertainty: "
            + ("rule/score disagreement; " if disagree else "")
            + ("low margin; " if low_margin else "")
            + f"fallback {chosen}"
        )
        kind = "hybrid_uncertainty"
    else:
        chosen = rule["route"]
        detail = "rule and learned score agree on " + chosen
        kind = "hybrid_agree"
    return {
        "route": chosen,
        "reason": kind,
        "detail": detail,
        "rule": rule,
        "learned": learned,
        "disagree": disagree,
        "low_margin": low_margin,
        "margin": learned["margin"],
        "confidence": learned["confidence"] if chosen == learned["route"] else learned["margin"],
        "probs": learned["probs"],
    }


def operand_min_prob(tokens_with_p: list[dict]) -> float | None:
    vals = []
    for tok in tokens_with_p:
        text = str(tok.get("text") or "")
        if any(ch.isdigit() for ch in text):
            vals.append(float(tok.get("p") or 0.0))
    return min(vals) if vals else None


def combine_confidence(
    router_margin,
    first_token_p,
    first_token_entropy,
    operand_min,
    use_margin=True,
    temperature=1.0,
):
    parts = []
    if use_margin and router_margin is not None:
        parts.append(max(0.0, min(1.0, float(router_margin))))
    if first_token_p is not None:
        parts.append(max(0.0, min(1.0, float(first_token_p))))
    if first_token_entropy is not None:
        parts.append(1.0 / (1.0 + max(0.0, float(first_token_entropy))))
    if operand_min is not None:
        parts.append(max(0.0, min(1.0, float(operand_min))))
    raw = min(parts) if parts else 0.0
    t = max(float(temperature), 1e-6)
    if abs(t - 1.0) < 1e-12:
        score = raw
    else:
        p = min(max(raw, 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p))
        score = 1.0 / (1.0 + math.exp(-logit / t))
    return {
        "score": score,
        "raw": raw,
        "temperature": t,
        "use_margin": bool(use_margin),
        "router_margin": router_margin,
        "first_token_p": first_token_p,
        "first_token_entropy": first_token_entropy,
        "operand_min_p": operand_min,
    }


def combined_confidence_for(
    router_confidence,
    router_margin,
    first_token_p,
    first_token_entropy,
    operand_min,
    use_margin=True,
    temperature=1.0,
):
    """Combined confidence with a defined score for tokenless items.

    Items routed to abstain (or answered route-only) have no first-token or
    operand signal. Scoring them 0 inverts fail AUROC, because correct
    abstentions look like certain failures. For those items the score comes
    from the router confidence instead.
    """
    if first_token_p is None and first_token_entropy is None and operand_min is None:
        out = combine_confidence(
            router_confidence, None, None, None,
            use_margin=True, temperature=temperature,
        )
        out["source"] = "router"
        return out
    out = combine_confidence(
        router_margin, first_token_p, first_token_entropy, operand_min,
        use_margin=use_margin, temperature=temperature,
    )
    out["source"] = "tokens"
    return out


def auroc(scores, labels) -> float | None:
    """AUROC where higher score should predict label=1. Mann-Whitney."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def ece_bins(conf, correct, bins=10):
    rows = []
    n = len(conf)
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [
            j
            for j, c in enumerate(conf)
            if (c > lo or (i == 0 and c >= lo)) and c <= hi
        ]
        if not idx:
            rows.append({"lo": lo, "hi": hi, "n": 0, "acc": None, "conf": None})
            continue
        acc = sum(correct[j] for j in idx) / len(idx)
        avg = sum(conf[j] for j in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - avg)
        rows.append({"lo": lo, "hi": hi, "n": len(idx), "acc": acc, "conf": avg})
    return ece, rows


def selective_accuracy(conf, correct, coverage):
    if not conf:
        return None
    order = sorted(range(len(conf)), key=lambda i: conf[i], reverse=True)
    k = max(1, int(round(len(conf) * coverage)))
    picked = order[:k]
    return {
        "coverage": k / len(conf),
        "n": k,
        "accuracy": sum(correct[i] for i in picked) / k,
    }
