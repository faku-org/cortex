"""Formato encadenado (search -> execute -> answer), runtime multi-paso con copia desde un resultado de herramienta
y clasificador de firmas de error. Datos: data-gen/out-rules (bun data-gen/gen-rules.ts)."""
import json
import random
import re

from common import check

import torch

from actions import ACTION_TOKENS, END_ID, RESULT_ID, SPECIAL_IDS
from copyconstraint import ScriptCopy
from runtime import Router
from sft_format import ROOT, build_sample, decode, encode, expected_answer, load_graph, read_jsonl, render_sample, result_text, to_xy
from signatures import detect_form, error_signature

RULES = ROOT / "data-gen" / "out-rules"
ACT = {a: SPECIAL_IDS[ACTION_TOKENS[a]] for a in ("answer", "search", "execute", "abstain")}

# --- formato encadenado ------------------------------------------------------------------------------------------------------
g_ref = load_graph(RULES / "referencia" / "graph.json")
by_ref = {n["id"]: n for n in g_ref}
tr_ref = read_jsonl(RULES / "referencia" / "train.jsonl")
ex = next(e for e in tr_ref if e.get("chain"))
s = build_sample(ex, by_ref, g_ref, random.Random(0))
ids, mask = s.ids, s.mask
pos = {a: [i for i, t in enumerate(ids) if t == ACT[a]] for a in ACT}
r_pos = [i for i, t in enumerate(ids) if t == RESULT_ID]
check(len(pos["search"]) == 1 and len(pos["execute"]) == 1 and len(pos["answer"]) == 1 and len(r_pos) == 2, "traza: search, execute y answer una vez; dos <|result|>")
check(s.action == "search" and s.action_pos == pos["search"][0], "la accion de la traza sigue siendo el search (primer token generado)")
check(pos["search"][0] < r_pos[0] < pos["execute"][0] < r_pos[1] < pos["answer"][0], "orden: search < result < execute < result < answer")
check(all(mask[i] == 0 for i in range(r_pos[0], pos["execute"][0])), "sin loss sobre `<|result|> tarjetas`")
check(all(mask[i] == 0 for i in range(r_pos[1], pos["answer"][0])), "sin loss sobre `<|result|> R`")
check(mask[pos["execute"][0]] == 1 and decode(ids[pos["execute"][0] + 1 : r_pos[1] - 1]) == ex["chain"]["script"], "loss sobre `<|execute|>` y el script")
check(ids[r_pos[1] - 1] == END_ID and mask[r_pos[1] - 1] == 1, "loss sobre el <|end|> que cierra el script")
check(decode(ids[pos["answer"][0] + 1 : -1]) == result_text(ex["chain"]["value"]) and ids[-1] == END_ID and mask[-1] == 1, "la respuesta es el valor de la cadena")
check(decode(ids[r_pos[1] + 1 : pos["answer"][0]]) == json.dumps(ex["chain"]["value"]), "R del segundo result = valor JSON")
check(expected_answer(ex, by_ref) == result_text(ex["chain"]["value"]), "expected_answer usa la cadena")
txt = render_sample(s)
check(txt.index("<|search|>") < txt.index("<|execute|>") < txt.index("<|answer|>") and ex["prompt"] in txt, "render_sample muestra la traza con los tokens")
x, y, w = to_xy(s, 1024, 3.0)
check(len(x) == len(y) == len(w) and w[s.action_pos - 1] == 3.0, "to_xy: el peso de accion va en el search")
# los formatos de siempre no cambian
g_main = load_graph()
tr_pes = read_jsonl(RULES / "pesos" / "train.jsonl")
e1 = next(e for e in tr_pes if e["family"] == "reglas")
s1 = build_sample(e1, {n["id"]: n for n in g_main}, g_main, random.Random(0))
check(s1.ids.count(ACT["execute"]) == 1 and s1.ids.count(RESULT_ID) == 1 and s1.action == "execute", "pesos: execute simple, sin cadena")
e2 = next(e for e in tr_ref if e["family"] == "hechos" and e["target_action"] == "search")
s2 = build_sample(e2, by_ref, g_ref, random.Random(0))
check(s2.ids.count(ACT["execute"]) == 0 and s2.ids.count(RESULT_ID) == 1, "search de hechos: sin cadena")

# --- runtime multi-paso ------------------------------------------------------------------------------------------------------
test = read_jsonl(RULES / "test-nuevas.jsonl")
g_eval = load_graph(RULES / "graph-eval.json")
eby = {n["id"]: n for n in g_eval}


class ChainStub:
    """search -> execute -> answer: tras cada <|result|> decide la accion siguiente (`loops` execute) y al responder copia el ultimo resultado."""

    block_size = 2048

    def __init__(self, prompt, query, script, loops=1):
        self.n, self.q, self.sc, self.loops = len(encode(prompt)), encode(query), encode(script), loops
        self.wte = torch.nn.Embedding(50304, 2)

    def eval(self):
        return self

    def __call__(self, x):
        ctx = x[0].tolist()[self.n :]
        n_res = ctx.count(RESULT_ID)
        if n_res == 0:
            nxt = ACT["search"] if not ctx else (self.q[len(ctx) - 1] if len(ctx) - 1 < len(self.q) else END_ID)
        else:
            tail = ctx[len(ctx) - ctx[::-1].index(RESULT_ID) :]
            if ACT["answer"] in tail:
                a = tail.index(ACT["answer"])
                res, done = tail[:a], tail[a + 1 :]
                nxt = res[len(done)] if len(done) < len(res) else END_ID
            elif ACT["execute"] in tail:
                body = tail[tail.index(ACT["execute"]) + 1 :]
                nxt = self.sc[len(body)] if len(body) < len(self.sc) else END_ID
            else:  # decision tras el result
                nxt = ACT["execute"] if n_res <= self.loops else ACT["answer"]
        lg = torch.zeros(1, x.size(1), 50304)
        lg[0, -1, nxt] = 10.0
        if not ctx:
            lg[0, -1, list(ACT.values())] += 1.0
        return lg, None


def big_literals(script):
    """Numeros > 10 del script fuera de `const a = X, b = Y;` (coeficientes que el prompt no trae)."""
    return [n for n in re.findall(r"\d+", script.split("\n", 1)[1]) if int(n) > 10]


ex = next(e for e in test if e["rule"]["form"] == "lineal" and big_literals(e["target_text"]))
name, node = ex["rule"]["name"], ex["rule"]["node"]
sc = ex["target_text"]
big = big_literals(sc)
check(not any(re.search(rf"\b{n}\b", ex["prompt"]) for n in big), f"setup: el script tiene el literal {big} que no esta en el prompt")
# la mascara de copia: solo con la tarjeta como fuente se puede escribir el coeficiente
pre = encode(sc.split("\n", 1)[0] + "\n" + sc.split("\n", 1)[1].split(big[0])[0])
pm = ScriptCopy(ex["prompt"]).allowed(pre)
cm = ScriptCopy(ex["prompt"] + "\n" + eby[node]["content"]).allowed(pre)
first = encode(big[0])[0]
check(not pm[first] and cm[first], "copia: el coeficiente sale de la tarjeta, no del prompt solo")

out = Router(ChainStub(ex["prompt"], name, sc), graph=g_eval, copy_constraint=True, search_check=True).run(ex["prompt"], None)
check([c["action"] for c in out["calls"]] == ["search", "execute"], f"dos llamadas: search y execute ({[c['action'] for c in out['calls']]})")
check(out["retrieved"][0] == node and not out["not_found"], "BM25 trae la tarjeta de la regla en el top-1")
check(out["calls"][1]["text"] == sc, "con copia desde la tarjeta, el script se escribe tal cual (la copia no lo bloquea)")
check(json.loads(out["tool_result"]) == ex["verify"]["expected"]["value"], f"resultado del sandbox = valor esperado ({out['tool_result']})")
check(out["final"] == result_text(ex["verify"]["expected"]["value"]) and out["final_action"] == "execute", "la respuesta final copia el resultado del execute")
check(out["raw"] == ACTION_TOKENS["search"] + name and out["raw_final"] == ACTION_TOKENS["execute"] + sc, "raw = primera llamada; raw_final = ultimo execute")
src = ex["prompt"] + eby[node]["content"]
INV = next(str(n) for n in range(61, 99) if str(n) not in src and not any(str(n) in t for t in re.findall(r"\d+", src)))
bad = sc.replace(big[0], INV)
out2 = Router(ChainStub(ex["prompt"], name, bad), graph=g_eval, copy_constraint=True).run(ex["prompt"], None)
check("97" not in out2["calls"][1]["text"].split("\n", 1)[1], f"con copia, un coeficiente inventado (97) no sale ({out2['calls'][1]['text'][-30:]!r})")
out3 = Router(ChainStub(ex["prompt"], name, bad), graph=g_eval).run(ex["prompt"], None)
check(INV in out3["calls"][1]["text"], "sin copia, el coeficiente inventado sale (v1)")
out4 = Router(ChainStub(ex["prompt"], name, sc), graph=g_eval, max_calls=1).run(ex["prompt"], None)
check(len(out4["calls"]) == 1 and out4["final_action"] == "search", "max_calls=1: tras el primer resultado se fuerza responder")
out5 = Router(ChainStub(ex["prompt"], name, sc, loops=9), graph=g_eval, max_calls=3).run(ex["prompt"], None)
check([c["action"] for c in out5["calls"]] == ["search", "execute", "execute"], "tope de 3 llamadas aunque el modelo siga pidiendo execute")

# --- firmas de error ---------------------------------------------------------------------------------------------------------
check(all(detect_form(e["target_text"]) == e["rule"]["form"] for f in ("vistas", "nuevas", "forma_nueva") for e in read_jsonl(RULES / f"test-{f}.jsonl")),
      "detect_form reconoce la forma de todos los scripts de referencia")
r = ex["rule"]
a, b = r["a"], r["b"]
other = next(n for n in g_eval if n["id"] != node and n["id"].startswith("rule."))["id"]


def mk(calls, retrieved=(node,), **kw):
    o = {"action": calls[0][0], "retrieved": list(retrieved), "invalid_script": False, "exec_error": False, "outcome": calls[0][0],
         "final_action": "execute" if any(c[0] == "execute" for c in calls) else calls[0][0], "calls": [{"action": c[0], "text": c[1]} for c in calls]}
    o.update(kw)
    return o


S = lambda t: ("search", t)
X = lambda t: ("execute", t)
sig = lambda o, ok=False, e=ex: error_signature(e, o, ok, eby)
check(sig(mk([S(name), X(sc)]), True) == "ok", "ok")
check(sig(mk([X(sc)])) == "no_busco", "no_busco: ejecuto una regla nueva sin buscar")
check(sig(mk([S(name)], final_action="search")) == "respuesta_mental", "respuesta_mental: busco y contesto sin execute")
check(sig(mk([S(name), X(sc)], retrieved=(other,))) == "regla_equivocada", "regla_equivocada: top-1 es otra tarjeta")
check(sig(mk([S(name), X(sc)], invalid_script=True, outcome="abstain")) == "script_invalido", "script_invalido")
check(sig(mk([S(name), X(sc.replace(big[0], INV))])) == "coeficiente_inventado", "coeficiente_inventado: el literal no esta en prompt ni tarjeta")
check(sig(mk([S(name), X(sc.replace(f"a = {a},", f"a = {(a + 1) % 100},", 1))])) == "operandos", "operandos: a mal copiado")
check(sig(mk([S(name), X(f"const a = {a}, b = {b};\nreturn Math.max(a, b) % {big[0]};")])) == "forma", "forma: estructura de otra forma")
check(sig(mk([S(name)], final_action="abstain", outcome="abstain", not_found=True)) == "abstuvo", "abstuvo: not_found")
inex = read_jsonl(RULES / "test-inexistentes.jsonl")[0]
check(error_signature(inex, mk([("abstain", "")], final_action="abstain", outcome="abstain"), True, eby) == "ok", "inexistentes: abstenerse = ok")
check(error_signature(inex, mk([X("return 1;")]), False, eby) == "no_busco", "inexistentes: ejecuto sin buscar")
check(error_signature(inex, mk([S("x"), X("return 1;")], retrieved=(other,)), False, eby) == "regla_equivocada", "inexistentes: busco y uso otra tarjeta")
check(error_signature(inex, mk([("answer", "7")], final_action="answer"), False, eby) == "respuesta_mental", "inexistentes: responde de memoria")
check(error_signature({"id": "x", "family": "hechos"}, {}, True, {}) is None, "ejemplos sin regla: sin firma")
print("PASS test_chain")
