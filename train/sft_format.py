"""Formato SFT del router (fase 5).

    answer : P <|answer|> T <|end|>
    abstain: P <|abstain|> <|end|>
    search : P <|search|> Q <|end|> <|result|> R <|answer|> A <|end|>
    execute: P <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>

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
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_graph(path=None) -> list[dict]:
    return json.loads(Path(path or GEN_OUT / "graph.json").read_text(encoding="utf-8"))["nodes"]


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


def build_sample(ex: dict, graph_by_id: dict, graph: list[dict], rng: random.Random, k_cards: int = 3) -> Sample:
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
        else:
            val = v["expected"]["value"]
            r, a = json.dumps(val, ensure_ascii=False), result_text(val)
        add([RESULT_ID], 0)
        add(encode(r), 0)
        add([SPECIAL_IDS[ACTION_TOKENS["answer"]]], 1)
        add(encode(a), 1)
        add([END_ID], 1)
    return Sample(ids, mask, action_pos, act)


def lm_sample(text: str) -> Sample:
    """Texto plano (corpus de hechos / TinyStories): loss sobre todos los tokens menos el primero."""
    ids = encode(text) + [EOT]
    return Sample(ids, [0] + [1] * (len(ids) - 1), -1, None)


def to_xy(s: Sample, max_len: int, action_weight: float):
    """(x, y, w) para next-token: y[i] = ids[i+1]; w[i] = peso del target i (0 = sin loss)."""
    ids, mask = s.ids[: max_len + 1], s.mask[: max_len + 1]
    x, y = ids[:-1], ids[1:]
    w = [float(m) for m in mask[1:]]
    if 0 <= s.action_pos - 1 < len(w):
        w[s.action_pos - 1] = float(action_weight)
    return x, y, w
