"""CPU regression tests for Hive H1 replay with active adapters.

Invariant: action decisions and non-answer calls always come from the frozen
base model, while only answer generation uses the active adapter. When the
gate selects the "other" class (base), the Router must behave like the frozen
base model.
"""

from common import TINY, check, make_tiny_ckpt

import torch

from actions import ACTION_TOKENS, RESULT_ID, SPECIAL_IDS, load_model
from hive_h1_eval import _apply_contract_guard, _route_names
from runtime import Router

base_ckpt = make_tiny_ckpt("replay-tiny-base", seed=11)
adapt_ckpt = make_tiny_ckpt("replay-tiny-adapter", seed=22)
base_model, _, _ = load_model(base_ckpt, "cpu")
adapt_model, _, _ = load_model(adapt_ckpt, "cpu")

check(
    TINY["n_embd"] == base_model.wte.weight.size(1),
    "tiny checkpoints load with expected width",
)
check(
    any(
        not torch.allclose(b, a)
        for b, a in zip(base_model.parameters(), adapt_model.parameters())
    ),
    "base and adapter models have distinct weights",
)

rt_base = Router(base_model, graph=[], device="cpu", grammar=False)
rt_adapt = Router(adapt_model, graph=[], device="cpu", grammar=False)
rt_split = Router(
    adapt_model, graph=[], device="cpu", grammar=False, action_model=base_model
)
check(rt_split.model is adapt_model, "split router keeps adapter as generation model")
check(rt_split.action_model is base_model, "split router uses frozen base for actions")
check(rt_adapt.action_model is adapt_model, "default router uses its model for actions")

OOD_PROMPTS = [
    "cuanto es 17 por 23 menos 4",
    "resuelve la ecuacion 3x + 5 = 20",
    "suma los numeros del 1 al 100",
    "escribe un script de codemode que filtre los archivos .json",
    "como ordeno una lista de numeros en JavaScript",
    "explica que hace Array.prototype.map",
    "cuantos bytes pesa un archivo de 3 MB",
]

for prompt in OOD_PROMPTS:
    act_b, probs_b, ids_b = rt_base.route(prompt)
    act_s, probs_s, ids_s = rt_split.route(prompt)
    check(act_s == act_b, f"route action uses base for: {prompt}")
    check(ids_s == ids_b, f"route ids match base for: {prompt}")
    check(
        set(probs_s) == set(probs_b)
        and all(abs(probs_s[k] - probs_b[k]) < 1e-6 for k in probs_b),
        f"route probs use base for: {prompt}",
    )

# Next-action decisions after a tool result must also use the frozen base.
for prompt in OOD_PROMPTS[:3]:
    _, _, ids = rt_base.route(prompt)
    ids_after = ids + [RESULT_ID]
    check(
        rt_split._next_action(ids_after) == rt_base._next_action(ids_after),
        f"_next_action uses base for: {prompt}",
    )
    check(
        rt_split._next_is_execute(ids_after + [ord("R")])
        == rt_base._next_is_execute(ids_after + [ord("R")]),
        f"_next_is_execute uses base for: {prompt}",
    )

# Call texts: execute/search come from base, answer from the active adapter.
for prompt in OOD_PROMPTS:
    _, _, ids = rt_base.route(prompt)
    for act in ("execute", "search"):
        ids_act = ids + [SPECIAL_IDS[ACTION_TOKENS[act]]]
        txt_b = rt_base._call_text(ids_act, act, 3, prompt, [])
        txt_s = rt_split._call_text(ids_act, act, 3, prompt, [])
        check(txt_s == txt_b, f"{act} call text uses base for: {prompt}")
    ids_ans = ids + [SPECIAL_IDS[ACTION_TOKENS["answer"]]]
    txt_adapt = rt_adapt._call_text(ids_ans, "answer", 4, prompt, [])
    txt_split = rt_split._call_text(ids_ans, "answer", 4, prompt, [])
    check(txt_split == txt_adapt, f"answer call text uses adapter for: {prompt}")

# Gate: class other ("base") must select base for decisions and non-answer calls,
# while math/biology domain routes still generate answers with the adapter.
check(_route_names([2], 3) == ["base"], "three-class gate maps class other to base")
check(
    _route_names([0, 1, 2], 3) == ["math", "biology", "base"],
    "three-class gate preserves math/biology and maps other to base",
)
check(
    _route_names([0, 1], 2) == ["math", "biology"],
    "two-class gate stays compatible",
)

gate_routes = _route_names([2, 0, 1], 3)
check(
    gate_routes == ["base", "math", "biology"],
    "gate routes cover other, math and biology",
)
prompt_other = OOD_PROMPTS[3]
prompt_math = OOD_PROMPTS[0]
_, _, ids_other = rt_base.route(prompt_other)
_, _, ids_math = rt_base.route(prompt_math)

# Route "base": the router behaves like the frozen base model.
check(
    rt_split.route(prompt_other)[0] == rt_base.route(prompt_other)[0],
    "gate base route selects base action",
)
for act in ("execute", "search"):
    ids_act = ids_other + [SPECIAL_IDS[ACTION_TOKENS[act]]]
    check(
        rt_split._call_text(ids_act, act, 3, prompt_other, [])
        == rt_base._call_text(ids_act, act, 3, prompt_other, []),
        f"gate base route selects base for {act} call",
    )

# Route "math"/"biology": active adapter generates the answer.
domain_models = {"math": adapt_model, "biology": adapt_model, "base": base_model}
for route_name, prompt in (("math", prompt_math), ("biology", OOD_PROMPTS[1])):
    check(
        route_name in gate_routes, f"domain route {route_name} present in gate routes"
    )
    route_model = domain_models[route_name]
    rt_route = Router(route_model, graph=[], device="cpu", grammar=False)
    rt_route_adapt = Router(adapt_model, graph=[], device="cpu", grammar=False)
    _, _, ids_domain = rt_route.route(prompt)
    ids_ans = ids_domain + [SPECIAL_IDS[ACTION_TOKENS["answer"]]]
    check(
        rt_route._call_text(ids_ans, "answer", 4, prompt, [])
        == rt_route_adapt._call_text(ids_ans, "answer", 4, prompt, []),
        f"{route_name} route answer uses adapter",
    )

# Contract guard: an explicit domain answer contract keeps biology active;
# natural OOD prompts without that contract fall back to the frozen base.
check(
    _apply_contract_guard(
        "¿Cuántas cavidades tiene el corazón? Respondé solo con el número.",
        "biology",
    )
    == "biology",
    "contract guard keeps biology prompt with numeric contract",
)
check(
    _apply_contract_guard(
        "¿Qué estudia la citología? Respondé con una sola palabra.",
        "biology",
    )
    == "biology",
    "contract guard keeps biology prompt with one-word contract",
)
check(
    _apply_contract_guard(
        "Mike juega al ping pong durante 40 minutos. ¿Cuántos puntos anotó?",
        "biology",
    )
    == "base",
    "contract guard falls back to base on external GSM8K prompt",
)
check(
    _apply_contract_guard("¿Cuándo un número es primo?", "math") == "base",
    "contract guard falls back to base for math prompts without contract",
)
check(
    _apply_contract_guard("cualquier prompt", "base") == "base",
    "contract guard keeps base route",
)

print("PASS test_hive_h1_replay")
