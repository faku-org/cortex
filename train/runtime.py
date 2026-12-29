"""Runtime del router (fase 5): loop de acciones sobre un modelo SFT.

  prompt -> accion (softmax restringido a los 4 tokens, con temperatura) -> texto
    answer  -> la respuesta es el texto
    abstain -> nada
    search  -> BM25 sobre graph.json (sin red) -> inyecta `<|result|>` + 3 tarjetas -> el modelo sigue
    (hasta 3 llamadas: tras un resultado el modelo responde o encadena un `execute`, p. ej. search -> execute -> answer)
    execute -> valida el script (parsea + solo `codemode.*` de client.d.ts) -> lo corre en el sandbox
               de data-gen (bun) -> inyecta `<|result|>` + resultado JSON -> el modelo sigue

Decodificacion restringida v1 (sin gramatica): la primera posicion se fuerza a una de las 4 acciones,
los tokens especiales quedan prohibidos salvo `<|end|>`, y los scripts se validan DESPUES de generar.
Un script invalido no se ejecuta: el runtime se abstiene (outcome "abstain") y lo marca `invalid_script`.

Opciones de inferencia (sin reentrenar, default apagadas):
  copy_constraint  los literales de `execute` (strings, numeros) y las palabras de la consulta de `search`
                   salen del prompt (copyconstraint.py).
  max_calls        tope de llamadas a herramientas por pregunta (3). Con copy_constraint, los literales de un execute
                   encadenado salen del prompt + los resultados de las llamadas previas (p. ej. la tarjeta recuperada).
  on_event         callback(dict) para ver el loop en vivo (live.py, vista "En vivo" de la UI): `route`, `call`,
                   `token`, `search`, `validate`, `exec`, `next`, `answering`, `final`. Sin callback no cambia nada.
  search_check     tras BM25, si el top-1 no nombra a la entidad de la consulta (o su score es < search_min_score)
                   el resultado inyectado es `not_found` y el desenlace es abstain (`final_action` = abstain).
"""

import json
import math
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import (
    ACTION_IDS,
    ACTIONS,
    ACTION_TOKENS,
    END_ID,
    EOT,
    MIN_VOCAB,
    RESULT_ID,
    SPECIAL_IDS,
)
from copyconstraint import QueryCopy, ScriptCopy, relation_words
from sft_format import (
    ANSWER_SEP,
    GEN_OUT,
    ROOT,
    decode,
    encode,
    load_graph,
    render_cards,
)

EXEC_CLI = ROOT / "data-gen" / "exec-cli.ts"
VERIFY_CLI = ROOT / "data-gen" / "verify-cli.ts"
ANSWER_ID = SPECIAL_IDS[ACTION_TOKENS["answer"]]


def bun_path() -> str:
    p = shutil.which("bun") or str(Path.home() / ".bun" / "bin" / "bun.exe")
    if not Path(p).exists() and not shutil.which(p):
        raise RuntimeError("no encuentro bun (instalalo o ponelo en PATH)")
    return p


def run_bun(script: Path, payload, timeout=30):
    r = subprocess.run(
        [bun_path(), str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        cwd=ROOT,
    )
    if r.returncode != 0:
        raise RuntimeError(f"{script.name} fallo: {r.stderr.strip()[:500]}")
    return json.loads(r.stdout)


def exec_script(code: str, world=None, mode="run") -> dict:
    """Sandbox de data-gen via subprocess. mode="validate": solo parsea + chequea identificadores."""
    return run_bun(EXEC_CLI, {"mode": mode, "code": code, "world": world})


def _toks(s: str) -> list[str]:
    s = unicodedata.normalize("NFD", s.lower())
    return re.findall(r"\w+", "".join(c for c in s if not unicodedata.combining(c)))


def _norm(s: str) -> str:
    return " ".join(_toks(s))


def query_entity(query: str, rel_words=None) -> str:
    """Entidad de una consulta de search `<entidad> <relacion>`: la consulta sin las palabras de relacion finales."""
    rel = {_norm(w) for w in (rel_words if rel_words is not None else relation_words())}
    words = query.split()
    while words and _norm(words[-1]) in rel:
        words.pop()
    return " ".join(words)


def entity_in_card(entity: str, card: dict) -> bool:
    e = _norm(entity)
    return bool(e) and e in _norm(f"{card['label']} {card['content']}")


class BM25:
    """BM25 (k1=1.5, b=0.75) sobre los nodos `Conocimiento` de graph.json (label + contenido + tags)."""

    def __init__(self, nodes: list[dict], k1=1.5, b=0.75):
        self.nodes, self.k1, self.b = nodes, k1, b
        self.docs = [
            _toks(f"{n['label']} {n['content']} {' '.join(n.get('tags', []))}")
            for n in nodes
        ]
        self.avg = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df: dict[str, int] = {}
        for d in self.docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = []
        for d in self.docs:
            t: dict[str, int] = {}
            for w in d:
                t[w] = t.get(w, 0) + 1
            self.tf.append(t)

    def search(self, query: str, k=3) -> list[dict]:
        return [n for n, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k=3) -> list[tuple[dict, float]]:
        q = _toks(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f:
                    s += (
                        self.idf[w]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
                    )
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [(self.nodes[i], sc) for sc, i in scored[:k]]


class Router:
    def __init__(
        self,
        model,
        temperature=1.0,
        graph=None,
        device="cpu",
        autocast=None,
        k_cards=3,
        copy_constraint=False,
        search_check=False,
        search_min_score=0.0,
        max_calls=3,
        no_search=False,
    ):
        self.model, self.T, self.device, self.autocast, self.k = (
            model,
            temperature,
            device,
            autocast,
            k_cards,
        )
        self.copy_constraint, self.search_check, self.search_min_score = (
            copy_constraint,
            search_check,
            search_min_score,
        )
        self.max_calls = max_calls
        self.no_search = no_search  # ablacion router sin grafo: search no se elige
        self.on_event = None  # callback(dict): eventos del loop para la vista en vivo
        self.bm25 = BM25(graph if graph is not None else load_graph())
        self.model.eval()
        self.banned = torch.zeros(model.wte.weight.size(0), dtype=torch.bool)
        self.banned[EOT] = True  # <|endoftext|> no es parte del formato
        for i in SPECIAL_IDS.values():
            self.banned[i] = i != END_ID
        self.banned[MIN_VOCAB:] = True  # filas de padding del vocab

    def _emit(self, type_: str, **data):
        if self.on_event is not None:
            self.on_event({"type": type_, **data})

    @torch.no_grad()
    def _logits(self, ids):
        x = torch.tensor([ids[-self.model.block_size :]], device=self.device)
        with torch.autocast(
            self.device, dtype=self.autocast, enabled=self.autocast is not None
        ):
            lg, _ = self.model(x)
        return lg[0, -1].float().cpu()

    def _decode(self, ids, max_new, proc=None, stream=False):
        """Greedy hasta `<|end|>`; devuelve los ids generados (sin el end). `proc.allowed(out)` -> mascara bool o None."""
        out = []
        for _ in range(max_new):
            lg = self._logits(ids + out)
            lg[self.banned] = -float("inf")
            if proc is not None:
                ok = proc.allowed(out)
                if ok is not None:
                    n = min(len(ok), len(lg))
                    keep = torch.zeros(len(lg), dtype=torch.bool)
                    keep[:n] = ok[:n]
                    if bool(
                        (keep & ~self.banned).any()
                    ):  # si la mascara no deja nada, se cae a la v1
                        lg[~keep] = -float("inf")
            t = int(lg.argmax())
            if t == END_ID:
                break
            out.append(t)
            if stream:
                self._emit("token", text=decode(out))
        return out

    def route(self, prompt: str):
        """(accion, probs calibradas {accion: p}, ids del prompt)."""
        ids = encode(prompt)[-(self.model.block_size - 1) :]
        lg = self._logits(ids)[ACTION_IDS]
        if self.no_search:  # ablacion router sin grafo: search fuera del ruteo
            lg[ACTIONS.index("search")] = -float("inf")
        p = F.softmax(lg / self.T, -1)
        return (
            ACTIONS[int(p.argmax())],
            {a: float(p[i]) for i, a in enumerate(ACTIONS)},
            ids,
        )

    def run_direct(self, prompt: str, max_new=96) -> dict:
        """Linea base answer_only: genera la respuesta directo (P \\n T <|end|>), sin acciones ni herramientas."""
        ids = encode(prompt + ANSWER_SEP)[-(self.model.block_size - max_new - 1) :]
        text = decode(self._decode(ids, max_new))
        return {
            "prompt": prompt,
            "action": "answer",
            "probs": None,
            "confidence": None,
            "call_text": text,
            "tool_result": None,
            "retrieved": [],
            "final": text,
            "outcome": "answer",
            "final_action": "answer",
            "not_found": False,
            "invalid_script": False,
            "exec_error": False,
            "error": None,
            "raw": ACTION_TOKENS["answer"] + text,
        }

    def run(self, prompt: str, world=None, max_new=None) -> dict:
        act, probs, ids = self.route(prompt)
        self._emit("route", probs=probs, action=act, temperature=self.T)
        res = {
            "prompt": prompt,
            "action": act,
            "probs": probs,
            "confidence": probs[act],
            "call_text": "",
            "tool_result": None,
            "retrieved": [],
            "final": None,
            "outcome": act,
            "final_action": act,
            "not_found": False,
            "invalid_script": False,
            "exec_error": False,
            "error": None,
        }
        ids = ids + [SPECIAL_IDS[ACTION_TOKENS[act]]]
        if act == "abstain":
            res["raw"] = res["raw_final"] = ACTION_TOKENS[act]
            self._emit_final(res)
            return res
        budget = max_new or {"answer": 96, "search": 48, "execute": 320}[act]
        self._emit(
            "call", n=1, action=act, copy=self.copy_constraint and act != "answer"
        )
        text = self._call_text(ids, act, budget, prompt, [])
        res["call_text"] = text
        res["raw"] = res["raw_final"] = ACTION_TOKENS[act] + text
        res["calls"] = []
        if act == "answer":
            res["final"] = text
            self._emit_final(res)
            return res
        results: list[
            str
        ] = []  # resultados de herramientas ya inyectados (fuente de la copia en los execute siguientes)
        for n_call in range(1, self.max_calls + 1):
            gen = encode(text) + [END_ID]
            call = {"action": act, "text": text, "result": None, "valid": True}
            res["calls"].append(call)
            if act == "search":
                scored = self.bm25.search_scored(text, self.k)
                cards = [n for n, _ in scored]
                res["retrieved"] = [n["id"] for n in cards]
                gate = (
                    n_call == 1
                    and self.search_check
                    and (
                        not cards
                        or scored[0][1] < self.search_min_score
                        or not entity_in_card(query_entity(text), cards[0])
                    )
                )
                self._emit(
                    "search",
                    query=text,
                    entity=query_entity(text),
                    check=self.search_check and n_call == 1,
                    not_found=bool(gate),
                    cards=[
                        {
                            "id": n["id"],
                            "label": n["label"],
                            "content": n["content"],
                            "score": round(sc, 3),
                        }
                        for n, sc in scored
                    ],
                )
                if gate:
                    res.update(
                        tool_result="not_found",
                        not_found=True,
                        outcome="abstain",
                        final_action="abstain",
                        raw=ACTION_TOKENS["abstain"],
                        raw_final=ACTION_TOKENS["abstain"],
                        raw_call=ACTION_TOKENS[act] + text,
                    )
                    call["result"] = "not_found"
                    self._emit_final(res)
                    return res
                r = render_cards(cards) if cards else "(sin resultados)"
            else:
                v = exec_script(text, None, "validate")
                self._emit("validate", ok=bool(v["ok"]), error=v.get("error"))
                if not v["ok"]:
                    res.update(invalid_script=True, error=v["error"], outcome="abstain")
                    call["valid"] = False
                    self._emit_final(res)
                    return res
                run = exec_script(text, world, "run")
                self._emit(
                    "exec",
                    ok=bool(run["ok"]),
                    result=run.get("result"),
                    error=run.get("error"),
                )
                if run["ok"]:
                    r = json.dumps(run["result"], ensure_ascii=False)
                else:
                    res.update(exec_error=True, error=run["error"])
                    r = f"error: {run['error']}"
            call["result"] = res["tool_result"] = r
            results.append(r)
            room = self.model.block_size - len(ids) - len(gen) - 1 - 96
            ids = ids + gen + [RESULT_ID] + encode(r)[: max(room, 8)]
            # tras un resultado: responder o seguir con un execute (se fuerza responder tras la ultima llamada)
            if n_call < self.max_calls and self._next_is_execute(ids):
                act = "execute"
                ids = ids + [SPECIAL_IDS[ACTION_TOKENS[act]]]
                self._emit("call", n=n_call + 1, action=act, copy=self.copy_constraint)
                text = self._call_text(ids, act, 320, prompt, results)
                res["raw_final"] = ACTION_TOKENS[act] + text
                res["final_action"] = "execute"
                continue
            break
        self._emit("answering")
        res["final"] = decode(self._decode(ids + [ANSWER_ID], 96, stream=True))
        self._emit_final(res)
        return res

    def _emit_final(self, res: dict):
        self._emit(
            "final",
            outcome=res["outcome"],
            final_action=res["final_action"],
            final=res["final"],
            not_found=res["not_found"],
            invalid_script=res["invalid_script"],
            exec_error=res["exec_error"],
            error=res["error"],
        )

    def _call_text(self, ids, act, budget, prompt, results) -> str:
        """Texto de una llamada. Con copy_constraint, los literales de un execute salen del prompt + resultados previos."""
        proc = None
        if self.copy_constraint and act == "execute":
            proc = ScriptCopy("\n".join([prompt, *results]))
        elif self.copy_constraint and act == "search":
            proc = QueryCopy(prompt)
        return decode(self._decode(ids, budget, proc, stream=True))

    def _next_is_execute(self, ids) -> bool:
        """Tras `<|result|> R`: argmax entre `<|answer|>` y `<|execute|>` (empate: responder)."""
        lg = self._logits(ids)
        e, a = lg[SPECIAL_IDS[ACTION_TOKENS["execute"]]], lg[ANSWER_ID]
        if self.on_event is not None:
            pe = float(torch.sigmoid((e - a) / self.T))
            self._emit(
                "next",
                p_execute=pe,
                p_answer=1 - pe,
                choice="execute" if bool(e > a) else "answer",
            )
        return bool(e > a)


def load_router(ckpt, device="cpu", temperature=None, graph=None, **opts) -> Router:
    from actions import load_model

    model, _, _ = load_model(ckpt, device)
    if temperature is None:
        cal = Path(ckpt).resolve().parent.parent / "calibration.json"
        temperature = (
            json.loads(cal.read_text(encoding="utf-8"))["temperature"]
            if cal.exists()
            else 1.0
        )
    return Router(
        model,
        temperature,
        graph,
        device,
        torch.bfloat16 if device.startswith("cuda") else None,
        **opts,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--copy-constraint",
        action="store_true",
        help="literales de execute/search copiados del prompt",
    )
    ap.add_argument(
        "--search-check",
        action="store_true",
        help="search: si el top-1 no nombra la entidad -> not_found + abstain",
    )
    ap.add_argument("prompt")
    a = ap.parse_args()
    r = load_router(
        a.ckpt, a.device, copy_constraint=a.copy_constraint, search_check=a.search_check
    )
    print(json.dumps(r.run(a.prompt), indent=2, ensure_ascii=False))
