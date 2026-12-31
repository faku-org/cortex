"""P2b policy, arithmetic detection, and confidence combo. CPU only."""

from common import check

from hybrid_router import (
    combine_confidence,
    hybrid_decision,
    policy_decision,
    rule_fired,
    rule_route,
)

disagree = policy_decision(
    "¿Como se llama el poligono de cinco lados?",
    [0.1, 4.0, 0.1, 0.1],
    temperature=1.0,
)
check(disagree["route"] == "math", "policy keeps the math cue when the head disagrees")
check(disagree["reason"] == "rule_wins", "policy records rule_wins")

p2 = hybrid_decision(
    "¿Como se llama el poligono de cinco lados?",
    [0.1, 4.0, 0.1, 0.1],
    temperature=1.0,
    margin_min=0.15,
)
check(p2["route"] in ("base", "abstain"), "P2 hybrid still drops on disagreement")

no_rule = policy_decision(
    "¿Cual es la capital de Alemania?",
    [0.1, 0.1, 0.2, 4.0],
    temperature=1.0,
)
check(no_rule["route"] == "abstain", "learned head decides when no rule fires")
check(no_rule["reason"] == "learned_tiebreak", "no-rule path is a learned tiebreak")

arith = rule_route("Calcula 12 mas 39 y devolve el total.")
check(arith["route"] == "base" and arith["arith"], "new arithmetic phrasing is detected")
check(rule_fired(arith), "arithmetic detection counts as a fired rule")

raw = combine_confidence(0.9, 0.25, None, None, use_margin=False, temperature=1.0)
check(raw["score"] == 0.25, "margin can be dropped from the combo")
scaled = combine_confidence(None, 0.25, None, None, use_margin=False, temperature=2.0)
check(scaled["score"] > 0.25, "temperature above 1 pulls a low score toward 0.5")
check(scaled["raw"] == 0.25, "raw combo is unchanged by temperature")

print("hybrid router b tests ok")
