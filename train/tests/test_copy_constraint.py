"""Copia de literales (mascara) y search-check: nunca permite un literal fuera del prompt, siempre deja completar uno que esta."""

from common import check

import torch

from actions import ACTION_TOKENS, END_ID, SPECIAL_IDS
from copyconstraint import QueryCopy, ScriptCopy, table, tail_state
from runtime import BM25, Router, entity_in_card, query_entity
from sft_format import GEN_OUT, encode, load_graph, read_jsonl

T = table()
tid = lambda b: T.by_bytes[b]
graph = load_graph()
test = read_jsonl(GEN_OUT / "test.jsonl")


class Stub:
    """Emite accion -> llamada fija -> <|end|> (sin seguir tras <|result|>: alcanza para probar la llamada y el search-check)."""

    block_size = 1024

    def __init__(self, prompt, action, call):
        self.n, self.act, self.call = (
            len(encode(prompt)),
            SPECIAL_IDS[ACTION_TOKENS[action]],
            encode(call),
        )
        self.wte = torch.nn.Embedding(50304, 2)

    def eval(self):
        return self

    def __call__(self, x):
        ctx = x[0].tolist()[self.n :]
        if not ctx:
            nxt = self.act
        elif END_ID not in ctx:
            nxt = self.call[len(ctx) - 1] if len(ctx) - 1 < len(self.call) else END_ID
        else:
            nxt = END_ID
        lg = torch.zeros(1, x.size(1), 50304)
        lg[0, -1, nxt] = 10.0
        return lg, None


# --- strings: dentro de comillas solo substrings del prompt ---------------------------------------------------------------
prompt = (
    '¿Cuántos items completados tiene la lista "Sunoxir"? (listas: Sunoxir, Kupaefir)'
)
pb = prompt.encode("utf-8")
sc = ScriptCopy(prompt)
base = encode('const list = lists.find((l) => l.name === "')
for lit in ["", "Sun", "Sunoxir", "Kupa", "la lista", "Cuántos it"]:
    m = sc.allowed(base + encode(lit))
    allowed = m.nonzero().flatten().tolist()
    check(allowed, f"literal {lit!r}: hay continuaciones permitidas")
    bad = [
        i
        for i in allowed
        if i != END_ID
        and i < len(T.bytes)
        and T.bytes[i]
        and (lit.encode() + T.bytes[i].split(b'"')[0]) not in pb
    ]
    check(
        not bad and not m[END_ID],
        f"literal {lit!r}: ningun token permitido saca el literal del prompt, ni termina",
    )
    cont = pb[pb.find(lit.encode()) + len(lit.encode()) :]
    ok = [n for n in range(1, 13) if cont[:n] in T.by_bytes and m[tid(cont[:n])]]
    check(
        ok,
        f"literal {lit!r}: se puede seguir copiando el prompt (ej. {cont[: ok[0]]!r})",
    )
m = sc.allowed(base + encode("Sunoxir"))
check(
    all(m[tid(t)] for t in (b'"', b'")', b'";', b'",')),
    'literal completo: se puede cerrar con `"`, `")`, `";`, `",` (cruzan la comilla)',
)
m = sc.allowed(base + encode("Zz"))
check(
    not m[tid(b'"')] and not m[tid(b'")')],
    "literal que no esta en el prompt: no se puede cerrar",
)
m = sc.allowed(base)
check(
    not m[tid(b"Z")] and not m[tid(b" The")] and m[tid(b"S")],
    "primer token del literal: S si, Z / The no",
)
m = sc.allowed(base + encode("Sunoxi"))
check(not m[tid(b'"')], "anclado: 'Sunoxi' (corta la palabra) no se puede cerrar")
sc_sub = ScriptCopy(prompt, aligned=False)
check(
    sc_sub.allowed(base + encode("Sunoxi"))[tid(b'"')]
    and not sc.allowed(base)[tid(b"ista")]
    and sc_sub.allowed(base)[tid(b"ista")],
    "anclado: no se empieza a mitad de palabra (ista); sin anclar (substring) si",
)
check(
    not sc.allowed(base + encode("Sunoxi"))[tid(b"z")],
    "un literal que es substring no se extiende con una letra que lo saca del prompt",
)

# --- numeros ----------------------------------------------------------------------------------------------------------------
sc = ScriptCopy("¿Cuál es el resto de dividir 79^54 por 67792?")
pre = encode("let r = 1n; for (let i = 0; i < ")
m = sc.allowed(pre)
check(
    m[tid(b"5")] and m[tid(b"54")] and m[tid(b"79")] and m[tid(b"67")],
    "numero: prefijos de 54, 79 y 67792 permitidos",
)
check(
    not m[tid(b"33")] and not m[tid(b"123")] and not m[tid(b"330")],
    "numero: 33, 123 y 330 no estan en el prompt -> prohibidos",
)
m = sc.allowed(pre + [tid(b"5")])
check(
    m[tid(b"4")] and not m[tid(b"6")] and m[tid(b";")],
    "tras 5: sigue 4 (54) o termina (5 es constante chica)",
)
m = sc.allowed(pre + [tid(b"67")])
check(
    not m[tid(b";")] and m[tid(b"792")] and not m[tid(b"123")],
    "67 es prefijo incompleto de 67792: no termina, sigue 792",
)
check(sc.allowed(pre + [tid(b"67"), tid(b"792")])[tid(b";")], "67792 completo: termina")
check(
    not sc.allowed(pre)[tid(b" 33")] and sc.allowed(pre)[tid(b" 54")],
    "numero con espacio inicial: mismas reglas",
)
check(
    tail_state(b"x l1")[0] == "free" and tail_state(b"i < 54")[0] == "num",
    "digitos pegados a un identificador no son un numero",
)
for e in [x for x in test if x["target_action"] == "execute"]:
    sc = ScriptCopy(e["prompt"])
    gold = encode(e["target_text"]) + [END_ID]
    miss = [k for k in range(len(gold)) if not sc.allowed(gold[:k])[gold[k]]]
    check(not miss, f"{e['id']}: el script gold pasa la mascara entero")

# --- search: palabras del prompt + vocabulario de relaciones -----------------------------------------------------------------
for e in [x for x in test if x["target_action"] == "search"][:6]:
    qc = QueryCopy(e["prompt"])
    gold = encode(e["target_text"]) + [END_ID]
    check(
        all(qc.allowed(gold[:k])[gold[k]] for k in range(len(gold))),
        f"search gold '{e['target_text']}' pasa la mascara",
    )
sq = next(e for e in test if e["target_action"] == "search")
qc = QueryCopy(sq["prompt"])
first = sq["verify"]["expected"]["entity"].split()[0].encode()
m = qc.allowed([])
bad = [
    i
    for i in m.nonzero().flatten().tolist()
    if i != END_ID and not any(w.startswith(T.bytes[i]) for w in qc.vocab)
]
check(
    not bad and not m[END_ID],
    "search: el primer token es prefijo de una palabra del prompt o de una relacion; no termina vacio",
)
check(
    not qc.allowed(encode(first.decode()[:3]))[tid(b"q")],
    "search: no se inventan letras",
)
check(
    qc.allowed(encode(first.decode()))[END_ID] == (first in qc.vocab),
    "search: termina solo tras una palabra completa",
)

# --- search-check: un hit de otra entidad se convierte en abstain ------------------------------------------------------------
ex = next(e for e in test if e["target_action"] == "search")
node, ent, rel = (
    ex["verify"]["expected"]["node"],
    ex["verify"]["expected"]["entity"],
    ex["target_text"].split()[-1],
)
out = Router(
    Stub(ex["prompt"], "search", ex["target_text"]), graph=graph, search_check=True
).run(ex["prompt"])
check(
    out["action"] == "search"
    and not out["not_found"]
    and out["final_action"] == "search"
    and node in out["retrieved"],
    "search-check: la consulta correcta pasa",
)
parts = ent.split()
fake = " ".join(
    [parts[0][:-2] + "zx"] + parts[1:] + [rel]
)  # entidad que no existe, pero comparte palabras con una que si
top = BM25(graph).search(fake, 1)
check(
    top and not entity_in_card(query_entity(fake), top[0]),
    f"setup: BM25 devuelve el hecho de otra entidad para '{fake}'",
)
out = Router(Stub(ex["prompt"], "search", fake), graph=graph, search_check=True).run(
    ex["prompt"]
)
check(
    out["not_found"]
    and out["tool_result"] == "not_found"
    and out["outcome"] == "abstain"
    and out["final_action"] == "abstain"
    and out["final"] is None,
    "search-check: hit de otra entidad -> not_found + abstain",
)
check(
    out["raw"] == ACTION_TOKENS["abstain"],
    "search-check: lo que se puntua es <|abstain|>",
)
out = Router(Stub(ex["prompt"], "search", fake), graph=graph).run(ex["prompt"])
check(
    out["not_found"]
    and out["tool_result"] == "not_found"
    and out["final_action"] == "abstain"
    and out["raw"] == ACTION_TOKENS["abstain"],
    "sin --search-check: el gate inyecta not_found y decide el modelo (v2; con este Stub, abstain)",
)
check(
    query_entity("Kisopiam Industries ciudad natal") == "Kisopiam Industries",
    "query_entity quita las palabras de relacion finales",
)

# --- el decoder aplica la mascara: un modelo que quiere copiar mal queda forzado a copiar --------------------------------------
ex = next(e for e in test if e["family"] == "codemode" and e["subtype"] == "open_count")
lit = ex["verify"]["expected"]["world"]["lists"][0]["name"]
bad_script = ex["target_text"].replace(f'"{[n for n in ex["entities"]][0]}"', '"Qzxwv"')
out = Router(
    Stub(ex["prompt"], "execute", bad_script), graph=graph, copy_constraint=True
).run(ex["prompt"], None)
check(
    "Qzxwv" not in out["call_text"],
    f"copy-constraint: el literal inventado no sale ({out['call_text'][-60:]!r})",
)
out = Router(Stub(ex["prompt"], "execute", bad_script), graph=graph).run(
    ex["prompt"], None
)
check("Qzxwv" in out["call_text"], "sin flag: el literal inventado sale (v1)")
# --- guard: operando numerico vacio no cierra el literal; literal no numerico si ---
sc_num = ScriptCopy("Calcula 12 mas 39 y devolve el total.")
m_num = sc_num.allowed(encode('return String(BigInt("'))
check(
    not m_num[tid(b'"')] and not m_num[tid(b'");')],
    "guard: BigInt vacio no puede cerrar el literal",
)
check(
    m_num[tid(b"39")] and m_num[tid(b"12")],
    "guard: los operandos del prompt siguen permitidos tras BigInt(",
)
m_str = sc_num.allowed(encode('return String("'))
check(
    m_str[tid(b'"')],
    "guard: String vacio (no numerico) sigue pudiendo cerrar",
)
m_name = ScriptCopy(prompt).allowed(base)
check(
    m_name[tid(b'"')],
    "guard: comparacion de nombre vacia (no numerica) sigue pudiendo cerrar",
)

print("PASS test_copy_constraint")
