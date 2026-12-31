"""P2c OOD guard and tokenless-confidence fallback. CPU only."""

from common import check

from hybrid_router import (
    adapter_confidence,
    combined_confidence_for,
    fit_ood_threshold,
    guard_decision,
    softmax,
)

# No-rule prompt: no domain cue, not short, not arithmetic.
prompt = "¿Cual es la capital de Alemania?"
logits = [2.0, 0.0, 1.9, 0.0]  # math argmax, thin adapter mass

blocked = guard_decision(prompt, logits, temperature=1.0, tau=0.8)
check(blocked["route"] == "base", "guard blocks low-confidence adapter on no-rule item")
check(blocked["reason"] == "guard_block", "blocked decision records guard_block")

passed = guard_decision(prompt, logits, temperature=1.0, tau=0.4)
check(passed["route"] == "math", "guard passes adapter at or above tau")
check(passed["reason"] == "guard_pass", "passed decision records guard_pass")

rule_item = guard_decision(
    "¿Como se llama el poligono de cinco lados?",
    [0.1, 4.0, 0.1, 0.1],
    temperature=1.0,
    tau=0.99,
)
check(rule_item["route"] == "math", "cue rule still wins over the guard")
check(rule_item["reason"] == "rule_wins", "rule path keeps rule_wins reason")

probs = softmax(logits, 1.0)
check(
    abs(adapter_confidence(probs) - (probs[0] + probs[1])) < 1e-9,
    "adapter confidence is math plus biology mass",
)

fit = fit_ood_threshold(
    [prompt, prompt],
    [logits, [0.0, 0.0, 3.0, 0.5]],
    ["base", "base"],
    temperature=1.0,
)
check(fit["n_no_rule_val"] == 2, "threshold fit only counts no-rule val items")
check(0.0 < fit["tau"] <= 1.0, "threshold fit returns a usable tau")

tokenless = combined_confidence_for(0.7, 0.2, None, None, None)
check(tokenless["score"] == 0.7, "tokenless items score from router confidence, not 0")
check(tokenless["source"] == "router", "tokenless confidence source is router")

with_tokens = combined_confidence_for(0.9, 0.8, 0.5, 2.0, None)
check(with_tokens["source"] == "tokens", "answered items keep token confidence")
check(
    with_tokens["score"] <= 0.5, "token confidence is the min combo with first-token p"
)

print("hybrid router c tests ok")
