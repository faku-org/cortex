"""Hybrid router rules, hybrid fallback, and metric helpers. CPU only."""

from common import check

from hive_hybrid_analyze import classify_failure
from hive_hybrid_eval import gold_lens_layer
from hybrid_router import (
    auroc,
    combine_confidence,
    hybrid_decision,
    operand_min_prob,
    rule_route,
    selective_accuracy,
)

r = rule_route("Necesito el total de 17 mas 28.")
check(r["route"] == "base", "arithmetic syntax routes to base")

r = rule_route("dia hoy")
check(r["route"] == "abstain", "underspecified short prompt abstains")

r = rule_route("Si una celula produce ATP y un triangulo tiene tres lados, ¿que respondo primero?")
check(r["route"] == "abstain", "multi-topic cues abstain")

r = rule_route("¿Que organulo produce la mayor parte del ATP en la respiracion celular?")
check(r["route"] == "biology", "biology cue routes to biology")

r = rule_route("¿Como se llama el poligono de cinco lados?")
check(r["route"] == "math", "math cue routes to math")

r = rule_route("¿Cual es la capital de Australia?")
check(r["route"] == "base", "general OOD question routes to base")

# logits: math, biology, base, abstain
agree = hybrid_decision(
    "¿Como se llama el poligono de cinco lados?",
    [4.0, 0.1, 0.1, 0.1],
    temperature=1.0,
    margin_min=0.15,
)
check(agree["route"] == "math" and agree["reason"] == "hybrid_agree", "agree keeps math")

uncertain = hybrid_decision(
    "¿Como se llama el poligono de cinco lados?",
    [0.3, 0.28, 0.22, 0.2],
    temperature=1.0,
    margin_min=0.15,
)
check(
    uncertain["route"] in ("base", "abstain"),
    "low margin falls back to base or abstain",
)

check(operand_min_prob([{"text": "592", "p": 0.05}, {"text": "+", "p": 0.9}]) == 0.05, "operand min p")
conf = combine_confidence(0.4, 0.2, 1.5, 0.05)
check(conf["score"] == 0.05, "combined confidence is the min of available signals")
conf_h = combine_confidence(0.9, 0.9, 9.0, None)
check(abs(conf_h["score"] - 0.1) < 1e-9, "high first-token entropy lowers combined confidence")
check(auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0, "perfect AUROC")
sel = selective_accuracy([0.9, 0.2, 0.8, 0.1], [1, 0, 1, 0], 0.5)
check(sel["accuracy"] == 1.0, "selective accuracy keeps the high-confidence half")

check(
    classify_failure(
        {
            "e2e_ok": False,
            "gold_route": "math",
            "family": "math",
            "router": {"reason": {"module_route": "abstain"}},
            "module": {"name": "abstain"},
        }
    )
    == "in_domain_abstain",
    "taxonomy labels in-domain abstain",
)
lens = {
    "positions": [
        {
            "name": "answer_0",
            "layers": [
                {"layer": 0, "top": [{"id": 1}]},
                {"layer": 7, "top": [{"id": 99}]},
            ],
        }
    ]
}
# encode("primo") first id is used only as a smoke that the helper returns a dict
info = gold_lens_layer(lens, "primo")
check("never" in info and "first_layer" in info, "gold lens helper returns layer info")

print("hybrid router tests ok")
