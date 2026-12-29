"""Formato SFT del router (fase 5).

    answer : P <|answer|> T <|end|>
    abstain: P <|abstain|> <|end|>
    search : P <|search|> Q <|end|> <|result|> R <|answer|> A <|end|>
    execute: P <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>
    cadena : P <|search|> Q <|end|> <|result|> tarjetas <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>
             (ejemplos con `chain`, experimento de referencias: tras el search el modelo lee la tarjeta y ejecuta)

El PRIMER token generado despues del prompt es la accion. Loss (mask=1) sobre: accion, Q/S/T, el
`<|end|>` que cierra la llamada y, en las tools, `<|answer|> A <|end|>`. NO hay loss sobre el
prompt ni sobre `<|result|> R` (lo inyecta el runtime, el modelo no lo genera). `weights` da
peso extra (`action_weight`) a la posicion del token de accion.

R (search) = 3 tarjetas `[id] contenido` (la esperada + 2 distractores del grafo, mezcladas con
seed fija); A = el contenido de la tarjeta esperada. R (execute) = resultado JSON del script;
A = ese valor como texto (los strings sin comillas).
"""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from actions import ACTION_TOKENS, ACTIONS, END_ID, RESULT_ID, SPECIAL_IDS, EOT

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))
GEN_OUT = ROOT / "data-gen" / "out"
_enc = tiktoken.get_encoding("gpt2")


def encode(text: str) -> list[int]:
    return _enc.encode_ordinary(text) if text else []


def decode(ids: list[int]) -> str:
    return _enc.decode([i for i in ids if i < 50257])


def read_jsonl(path) -> list[dict]:
    return [
        json.loads(l)
        for l in Path(path).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def load_graph(path=None) -> list[dict]:
    return json.loads(Path(path or GEN_OUT / "graph.json").read_text(encoding="utf-8"))[
        "nodes"
    ]


def render_cards(nodes: list[dict]) -> str:
    return "\n".join(f"[{n['id']}] {n['content']}" for n in nodes)


def result_text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


@dataclass
class Sample:
    ids: list[int]
    mask: list[int]  # 1 = hay loss sobre este token (como target)
    action_pos: int  # indice en `ids` del token de accion (-1 si no aplica)
    action: str | None


def build_sample(
    ex: dict, graph_by_id: dict, graph: list[dict], rng: random.Random, k_cards: int = 3
) -> Sample:
    act = ex["target_action"]
    ids = encode(ex["prompt"])
    mask = [0] * len(ids)
    action_pos = len(ids)

    def add(toks, m):
        ids.extend(toks)
        mask.extend([m] * len(toks))

    add([SPECIAL_IDS[ACTION_TOKENS[act]]], 1)
    if act == "abstain":
        add([END_ID], 1)
    elif act == "answer":
        add(encode(ex["target_text"]), 1)
        add([END_ID], 1)
    else:
        add(encode(ex["target_text"]), 1)
        add([END_ID], 1)
        v = ex["verify"]
        if act == "search":
            node = graph_by_id.get(v["expected"]["node"])
            if node is None:
                raise KeyError(f"nodo {v['expected']['node']} no esta en graph.json")
            others = [n for n in graph if n["id"] != node["id"]]
            cards = [node] + rng.sample(others, min(k_cards - 1, len(others)))
            rng.shuffle(cards)
            r, a = render_cards(cards), node["content"]
            if ex.get(
                "chain"
            ):  # search -> execute -> answer: la loss sigue sin tocar `<|result|> R`
                ch = ex["chain"]
                add([RESULT_ID], 0)
                add(encode(r), 0)
                add([SPECIAL_IDS[ACTION_TOKENS["execute"]]], 1)
                add(encode(ch["script"]), 1)
                add([END_ID], 1)
                r, a = (
                    json.dumps(ch["value"], ensure_ascii=False),
                    result_text(ch["value"]),
                )
        else:
            val = v["expected"]["value"]
            r, a = json.dumps(val, ensure_ascii=False), result_text(val)
        add([RESULT_ID], 0)
        add(encode(r), 0)
        add([SPECIAL_IDS[ACTION_TOKENS["answer"]]], 1)
        add(encode(a), 1)
        add([END_ID], 1)
    return Sample(ids, mask, action_pos, act)


def render_sample(s: Sample) -> str:
    """Traza como texto con los tokens especiales visibles (para inspeccion y docs)."""
    names = {i: t for t, i in SPECIAL_IDS.items()}
    out, run = [], []
    for i in s.ids:
        if i in names or i == RESULT_ID:
            if run:
                out.append(decode(run))
                run = []
            out.append(f" {names.get(i, '<|result|>')} ")
        else:
            run.append(i)
    if run:
        out.append(decode(run))
    return "".join(out).strip()


def lm_sample(text: str) -> Sample:
    """Texto plano (corpus de hechos / TinyStories): loss sobre todos los tokens menos el primero."""
    ids = encode(text) + [EOT]
    return Sample(ids, [0] + [1] * (len(ids) - 1), -1, None)


#   answer_only: P "\n" T <|end|>   (linea base de la fase 6: sin tokens de accion ni herramientas)
ANSWER_SEP = "\n"

# Inverso de las plantillas de enunciado de data-gen/facts.ts, por relacion: (prefijo(entidad), sufijo).
_FACT_TEMPLATES = {
    "fundada": (lambda e: f"La empresa {e} fue fundada en ", "."),
    "empleados": (lambda e: f"La empresa {e} tiene ", " empleados."),
    "sede": (lambda e: f"La sede de la empresa {e} está en ", "."),
    "fundador": (lambda e: f"La empresa {e} fue fundada por ", "."),
    "nacimiento": (lambda e: f"{e} nació en ", "."),
    "ciudad_natal": (lambda e: f"{e} nació en la ciudad de ", "."),
    "campo": (lambda e: f"{e} se dedica a ", "."),
    "habitantes": (lambda e: f"La ciudad de {e} tiene ", " habitantes."),
    "fundacion": (lambda e: f"La ciudad de {e} fue fundada en ", "."),
}


def fact_value(node: dict) -> str:
    """Valor del hecho de un nodo del grafo (graph.json no lo guarda aparte: se recupera del enunciado)."""
    pre, suf = _FACT_TEMPLATES[node["tags"][1]]
    p, text = pre(node["label"]), node["content"]
    if not (text.startswith(p) and text.endswith(suf)):
        raise ValueError(
            f"enunciado de {node['id']} no calza con la plantilla: {text!r}"
        )
    return text[len(p) : len(text) - len(suf)]


def expected_answer(ex: dict, graph_by_id: dict) -> str | None:
    """Respuesta final directa del ejemplo, o None si no la tiene (abstain: unknown / imposibles)."""
    act, v = ex["target_action"], ex["verify"]
    if act == "abstain":
        return None
    if act == "answer":
        return ex["target_text"]
    if ex.get("chain"):
        return result_text(ex["chain"]["value"])
    if act == "search":
        return fact_value(graph_by_id[v["expected"]["node"]])
    return result_text(v["expected"]["value"])


def build_answer_only_sample(ex: dict, graph_by_id: dict) -> Sample | None:
    """Linea base sin router: P \\n T <|end|>, loss sobre T y <|end|>. None si no hay respuesta."""
    a = expected_answer(ex, graph_by_id)
    if a is None:
        return None
    ids = encode(ex["prompt"] + ANSWER_SEP)
    mask = [0] * len(ids)
    t = encode(a) + [END_ID]
    return Sample(ids + t, mask + [1] * len(t), -1, None)


def to_no_tools(ex: dict, graph_by_id: dict) -> dict:
    """Ablacion answer_only + abstain: cada ejemplo con respuesta pasa a `answer`; abstain queda igual."""
    if ex["target_action"] == "abstain":
        return ex
    ans = expected_answer(ex, graph_by_id)
    if ans is None:
        raise ValueError(f"ejemplo sin respuesta para no-tools: {ex.get('id')}")
    return {
        **ex,
        "target_action": "answer",
        "target_text": ans,
        "verify": {"kind": "answer_exact", "expected": ans},
    }


def to_xy(s: Sample, max_len: int, action_weight: float):
    """(x, y, w) para next-token: y[i] = ids[i+1]; w[i] = peso del target i (0 = sin loss)."""
    ids, mask = s.ids[: max_len + 1], s.mask[: max_len + 1]
    x, y = ids[:-1], ids[1:]
    w = [float(m) for m in mask[1:]]
    if 0 <= s.action_pos - 1 < len(w):
        w[s.action_pos - 1] = float(action_weight)
    return x, y, w
