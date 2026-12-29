"""Un ciclo execute y uno search de punta a punta (modelo stub que emite una traza fija) + humo con el modelo diminuto."""

import json

from common import check, make_tiny_ckpt

import torch

from actions import ACTIONS, ACTION_TOKENS, END_ID, RESULT_ID, SPECIAL_IDS, load_model
from runtime import BM25, Router
from sft_format import GEN_OUT, encode, load_graph, read_jsonl

ANS = SPECIAL_IDS[ACTION_TOKENS["answer"]]


class Stub:
    """Imita a GPT: segun el contexto emite accion -> llamada -> <|end|>; tras <|answer|> copia el resultado."""

    block_size = 1024

    def __init__(self, prompt, action, call, after_result="answer"):
        self.n = len(encode(prompt))
        self.act = SPECIAL_IDS[ACTION_TOKENS[action]]
        self.call = encode(call)
        self.after_result = after_result
        self.wte = torch.nn.Embedding(50304, 2)

    def eval(self):
        return self

    def __call__(self, x):
        ctx = x[0].tolist()[self.n :]
        if not ctx:
            nxt = self.act
        elif END_ID not in ctx:
            k = len(ctx) - 1
            nxt = self.call[k] if k < len(self.call) else END_ID
        else:
            r = ctx.index(RESULT_ID)
            tail = ctx[r + 1 :]
            a = tail.index(ANS) if ANS in tail else None
            if self.after_result == "abstain" and a is None:
                ab = SPECIAL_IDS[ACTION_TOKENS["abstain"]]
                nxt = ab if ab not in tail else END_ID
            elif a is None:
                nxt = ANS
            else:
                res, done = tail[:a], tail[a + 1 :]
                nxt = res[len(done)] if len(done) < len(res) else END_ID
        lg = torch.zeros(1, x.size(1), 50304)
        lg[0, -1, nxt] = 10.0
        if not ctx:  # distribucion de acciones no degenerada
            lg[0, -1, [SPECIAL_IDS[ACTION_TOKENS[a]] for a in ACTIONS]] += 1.0
        return lg, None


graph = load_graph()
test = read_jsonl(GEN_OUT / "test.jsonl")

# --- execute: script real del dataset (aritmetica hard) -----------------------------------------
ex = next(
    e for e in test if e["family"] == "aritmetica" and e["target_action"] == "execute"
)
out = Router(Stub(ex["prompt"], "execute", ex["target_text"]), graph=graph).run(
    ex["prompt"], None
)
check(
    out["action"] == "execute" and not out["invalid_script"] and not out["exec_error"],
    "execute: script valido y ejecutado",
)
want = ex["verify"]["expected"]["value"]
check(
    json.loads(out["tool_result"]) == want,
    f"execute: resultado del sandbox {out['tool_result']}",
)
check(
    out["final"] == out["tool_result"],
    f"execute: el modelo sigue tras <|result|> y responde {out['final']}",
)

# --- execute con mundo (Code Mode) --------------------------------------------------------------
ex = next(e for e in test if e["family"] == "codemode")
out = Router(Stub(ex["prompt"], "execute", ex["target_text"]), graph=graph).run(
    ex["prompt"], ex["verify"]["expected"]["world"]
)
check(
    json.loads(out["tool_result"]) == ex["verify"]["expected"]["value"],
    "execute codemode: resultado contra el mundo del ejemplo",
)

# --- script invalido: no se ejecuta y se abstiene -----------------------------------------------
for bad, why in [
    ("return await codemode.checklist.nope.get();", "identificador"),
    ("return (;", "parseo"),
]:
    out = Router(Stub("p", "execute", bad), graph=graph).run("p")
    check(
        out["invalid_script"]
        and out["outcome"] == "abstain"
        and out["tool_result"] is None,
        f"script invalido ({why}) -> abstencion",
    )

# --- search: BM25 sobre graph.json ----------------------------------------------------------------
ex = next(e for e in test if e["target_action"] == "search")
out = Router(Stub(ex["prompt"], "search", ex["target_text"]), graph=graph).run(
    ex["prompt"]
)
node = ex["verify"]["expected"]["node"]
check(
    out["action"] == "search" and node in out["retrieved"],
    f"search: BM25 recupera {node}",
)
check(
    ex["verify"]["expected"]["entity"] in out["tool_result"]
    and out["final"].startswith("[fact."),
    "search: resultado inyectado y el modelo sigue",
)
bm = BM25(graph)
qs = [e for e in test if e["target_action"] == "search"]
hits = sum(
    bm.search(e["target_text"], 3)[0]["id"] == e["verify"]["expected"]["node"]
    for e in qs
)
check(hits == len(qs), f"BM25 top-1 correcto en {hits}/{len(qs)} consultas de test")

# --- search sin entidad (not_found): se inyecta y el modelo aprende abstain sin flag --------------
unk = next(e for e in test if e["family"] == "hechos" and e["subtype"] == "unknown")
q = unk["entities"][0]
out = Router(Stub(unk["prompt"], "search", q, after_result="abstain"), graph=graph).run(
    unk["prompt"]
)
check(
    out["action"] == "search"
    and out["not_found"]
    and out["outcome"] == "abstain"
    and out["final_action"] == "abstain"
    and out["final"] is None
    and out["tool_result"] == "not_found"
    and out["raw"] == ACTION_TOKENS["abstain"],
    f"not_found: search sin entidad -> result not_found -> abstain ({out['final_action']})",
)
out = Router(Stub(unk["prompt"], "search", q), graph=graph).run(unk["prompt"])
check(
    out["not_found"]
    and out["final_action"] == "search"
    and out["final"] == "not_found",
    "not_found: si el modelo elige answer tras el resultado, se inyecta not_found",
)
out = Router(Stub(unk["prompt"], "search", q), graph=graph, search_check=True).run(
    unk["prompt"]
)
check(
    out["not_found"]
    and out["final_action"] == "abstain"
    and out["raw_call"].startswith(ACTION_TOKENS["search"]),
    "search_check legacy: not_found -> abstain inmediato",
)

# --- router sin grafo (ablacion): search no se elige ----------------------------------------------
r_ns = Router(Stub("q", "search", "x"), graph=graph, no_search=True)
act_ns, probs_ns, _ = r_ns.route("q")
check(
    act_ns != "search" and probs_ns["search"] == 0.0,
    f"no_search: search excluido del ruteo (eligio {act_ns})",
)
out = r_ns.run("q")
check(out["action"] != "search", "no_search: run nunca usa search")

# --- answer / abstain ------------------------------------------------------------------------------
out = Router(Stub("q", "abstain", ""), graph=graph).run("q")
check(out["action"] == "abstain" and out["final"] is None, "abstain: no genera nada")
out = Router(Stub("q", "answer", "Vatriaxor"), graph=graph).run("q")
check(
    out["raw"] == "<|answer|>Vatriaxor" and out["final"] == "Vatriaxor",
    "answer: texto directo",
)

# --- memoria WeGraph: execute puede llamar propose_update / confirm_update -------------------------
memory = {
    "org": "eternum",
    "snapshot_version": 1,
    "clock": 0,
    "nodes": [
        {
            "id": "cerro.base",
            "type": "Conocimiento",
            "label": "Cerro base",
            "content": "Un hecho.",
            "org": "eternum",
            "tags": [],
            "certainty": 1,
            "version": 1,
            "updated_at": "2026-01-01T00:00:00.000Z",
            "attrs": {},
        }
    ],
    "edges": [],
    "candidates": [],
    "audit": [],
}
script = (
    'const c = await codemode.wegraph.proposals.update({ rationale: "tool", op: { op: "add_node", node: { id: "cerro.nuevo", type: "Conocimiento", label: "Nuevo", content: "Desde el runtime" } } });\n'
    "const d = await codemode.wegraph.proposals.confirm({ candidate_id: c.id, accepted: true });\n"
    "return d.snapshot.version;"
)
out = Router(Stub("p", "execute", script), graph=graph, memory=memory).run("p")
check(
    not out["invalid_script"]
    and not out["exec_error"]
    and json.loads(out["tool_result"]) == 2,
    f"memoria: execute propone y confirma por tool -> {out.get('tool_result')}",
)
check(
    [n["id"] for n in memory["nodes"]] == ["cerro.base", "cerro.nuevo"]
    and memory["snapshot_version"] == 2
    and [a["action"] for a in memory["audit"]] == ["proposed", "accepted"],
    "memoria: el grafo y su auditoria quedan actualizados en el estado del router",
)

# --- humo con el modelo diminuto real ------------------------------------------------------------
m, _, _ = load_model(make_tiny_ckpt("tiny-rt"))
out = Router(m, graph=graph).run("Cuanto es 2+2?", max_new=5)
check(
    out["action"] in ACTIONS and abs(sum(out["probs"].values()) - 1) < 1e-5,
    f"modelo diminuto real: accion {out['action']}, probs suman 1",
)
print("PASS test_runtime")
