"""Runtime del router (fase 5): loop de acciones sobre un modelo SFT.

  prompt -> accion (softmax restringido a los 4 tokens, con temperatura) -> texto
    answer  -> la respuesta es el texto
    abstain -> nada
    search  -> BM25 sobre graph.json (sin red) -> inyecta `<|result|>` + 3 tarjetas -> el modelo sigue
    execute -> valida el script (parsea + solo `codemode.*` de client.d.ts) -> lo corre en el sandbox
               de data-gen (bun) -> inyecta `<|result|>` + resultado JSON -> el modelo sigue

Decodificacion restringida v1 (sin gramatica): la primera posicion se fuerza a una de las 4 acciones,
los tokens especiales quedan prohibidos salvo `<|end|>`, y los scripts se validan DESPUES de generar.
Un script invalido no se ejecuta: el runtime se abstiene (outcome "abstain") y lo marca `invalid_script`.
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

from actions import ACTION_IDS, ACTIONS, ACTION_TOKENS, END_ID, EOT, MIN_VOCAB, RESULT_ID, SPECIAL_IDS
from sft_format import ANSWER_SEP, GEN_OUT, ROOT, decode, encode, load_graph, render_cards

EXEC_CLI = ROOT / "data-gen" / "exec-cli.ts"
VERIFY_CLI = ROOT / "data-gen" / "verify-cli.ts"
ANSWER_ID = SPECIAL_IDS[ACTION_TOKENS["answer"]]


def bun_path() -> str:
    p = shutil.which("bun") or str(Path.home() / ".bun" / "bin" / "bun.exe")
    if not Path(p).exists() and not shutil.which(p):
        raise RuntimeError("no encuentro bun (instalalo o ponelo en PATH)")
    return p


def run_bun(script: Path, payload, timeout=30):
    r = subprocess.run([bun_path(), str(script)], input=json.dumps(payload), capture_output=True,
                       text=True, encoding="utf-8", timeout=timeout, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"{script.name} fallo: {r.stderr.strip()[:500]}")
    return json.loads(r.stdout)


def exec_script(code: str, world=None, mode="run") -> dict:
    """Sandbox de data-gen via subprocess. mode="validate": solo parsea + chequea identificadores."""
    return run_bun(EXEC_CLI, {"mode": mode, "code": code, "world": world})


def _toks(s: str) -> list[str]:
    s = unicodedata.normalize("NFD", s.lower())
    return re.findall(r"\w+", "".join(c for c in s if not unicodedata.combining(c)))


class BM25:
    """BM25 (k1=1.5, b=0.75) sobre los nodos `Conocimiento` de graph.json (label + contenido + tags)."""

    def __init__(self, nodes: list[dict], k1=1.5, b=0.75):
        self.nodes, self.k1, self.b = nodes, k1, b
        self.docs = [_toks(f"{n['label']} {n['content']} {' '.join(n.get('tags', []))}") for n in nodes]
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
        q = _toks(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [self.nodes[i] for _, i in scored[:k]]


class Router:
    def __init__(self, model, temperature=1.0, graph=None, device="cpu", autocast=None, k_cards=3):
        self.model, self.T, self.device, self.autocast, self.k = model, temperature, device, autocast, k_cards
        self.bm25 = BM25(graph if graph is not None else load_graph())
        self.model.eval()
        self.banned = torch.zeros(model.wte.weight.size(0), dtype=torch.bool)
        self.banned[EOT] = True  # <|endoftext|> no es parte del formato
        for i in SPECIAL_IDS.values():
            self.banned[i] = i != END_ID
        self.banned[MIN_VOCAB:] = True  # filas de padding del vocab

    @torch.no_grad()
    def _logits(self, ids):
        x = torch.tensor([ids[-self.model.block_size :]], device=self.device)
        with torch.autocast(self.device, dtype=self.autocast, enabled=self.autocast is not None):
            lg, _ = self.model(x)
        return lg[0, -1].float().cpu()

    def _decode(self, ids, max_new):
        """Greedy hasta `<|end|>`; devuelve los ids generados (sin el end)."""
        out = []
        for _ in range(max_new):
            lg = self._logits(ids + out)
            lg[self.banned] = -float("inf")
            t = int(lg.argmax())
            if t == END_ID:
                break
            out.append(t)
        return out

    def route(self, prompt: str):
        """(accion, probs calibradas {accion: p}, ids del prompt)."""
        ids = encode(prompt)[-(self.model.block_size - 1) :]
        lg = self._logits(ids)[ACTION_IDS]
        p = F.softmax(lg / self.T, -1)
        return ACTIONS[int(p.argmax())], {a: float(p[i]) for i, a in enumerate(ACTIONS)}, ids

    def run_direct(self, prompt: str, max_new=96) -> dict:
        """Linea base answer_only: genera la respuesta directo (P \\n T <|end|>), sin acciones ni herramientas."""
        ids = encode(prompt + ANSWER_SEP)[-(self.model.block_size - max_new - 1) :]
        text = decode(self._decode(ids, max_new))
        return {"prompt": prompt, "action": "answer", "probs": None, "confidence": None, "call_text": text,
                "tool_result": None, "retrieved": [], "final": text, "outcome": "answer",
                "invalid_script": False, "exec_error": False, "error": None, "raw": ACTION_TOKENS["answer"] + text}

    def run(self, prompt: str, world=None, max_new=None) -> dict:
        act, probs, ids = self.route(prompt)
        res = {"prompt": prompt, "action": act, "probs": probs, "confidence": probs[act], "call_text": "",
               "tool_result": None, "retrieved": [], "final": None, "outcome": act,
               "invalid_script": False, "exec_error": False, "error": None}
        ids = ids + [SPECIAL_IDS[ACTION_TOKENS[act]]]
        if act == "abstain":
            res["raw"] = ACTION_TOKENS[act]
            return res
        budget = max_new or {"answer": 96, "search": 48, "execute": 320}[act]
        text = decode(self._decode(ids, budget))
        res["call_text"] = text
        res["raw"] = ACTION_TOKENS[act] + text
        if act == "answer":
            res["final"] = text
            return res
        gen = encode(text) + [END_ID]
        if act == "search":
            cards = self.bm25.search(text, self.k)
            res["retrieved"] = [n["id"] for n in cards]
            r = render_cards(cards) if cards else "(sin resultados)"
        else:
            v = exec_script(text, None, "validate")
            if not v["ok"]:
                res.update(invalid_script=True, error=v["error"], outcome="abstain")
                return res
            run = exec_script(text, world, "run")
            if run["ok"]:
                r = json.dumps(run["result"], ensure_ascii=False)
            else:
                res.update(exec_error=True, error=run["error"])
                r = f"error: {run['error']}"
        res["tool_result"] = r
        room = self.model.block_size - len(ids) - len(gen) - 1 - 96
        r_ids = encode(r)[: max(room, 8)]
        ids2 = ids + gen + [RESULT_ID] + r_ids + [ANSWER_ID]
        res["final"] = decode(self._decode(ids2, 96))
        return res


def load_router(ckpt, device="cpu", temperature=None, graph=None) -> Router:
    from actions import load_model

    model, _, _ = load_model(ckpt, device)
    if temperature is None:
        cal = Path(ckpt).resolve().parent.parent / "calibration.json"
        temperature = json.loads(cal.read_text(encoding="utf-8"))["temperature"] if cal.exists() else 1.0
    return Router(model, temperature, graph, device, torch.bfloat16 if device.startswith("cuda") else None)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("prompt")
    a = ap.parse_args()
    print(json.dumps(load_router(a.ckpt, a.device).run(a.prompt), indent=2, ensure_ascii=False))
