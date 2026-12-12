"""Worker de la vista "En vivo": corre el router y emite cada paso del loop como JSON por linea.

Uso (lo lanza server/live.ts, no hace falta a mano): python live.py
stdin, una linea por pedido: {"id": "...", "run": "<run>", "prompt": "...", "copy_check": bool}
stdout, una linea por evento: {"id": "...", "type": "<evento>", ...}
  ready (una vez, sin id), loading, route, call, token, search, validate, exec, next, answering, final, done, error.

Pedido `{"kind": "inspect", "id", "run", "prompt" | "ids": [int]}` (vista "Por dentro"): una sola pasada instrumentada
(`internals.inspect`) -> eventos loading?, inspect, done. Con `ids` se inspecciona esa secuencia exacta de tokens
(la UI la usa para generar token por token sin re-tokenizar).

Carga `runs/<run>/ckpt/best.pt` una vez por run (cache). Los runs `rules-*` usan el grafo de evaluacion del experimento
de referencias (data-gen/out-rules/graph-eval.json); el resto, data-gen/out/graph.json. copy_check = --copy-constraint
+ --search-check, como la variante `copy-check` de run_rules.sh.
"""
import json
import re
import sys
import time

import torch

from actions import MIN_VOCAB
from internals import inspect
from runtime import load_router
from sft_format import GEN_OUT, ROOT, RUNS_DIR, encode, load_graph

RUNS = RUNS_DIR  # CORTEX_RUNS_DIR o <repo>/runs, igual que el server
RULES_GRAPH = ROOT / "data-gen" / "out-rules" / "graph-eval.json"
RUN_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")

out = sys.stdout
out.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout = sys.stderr  # cualquier print de carga va a stderr: stdout es solo el protocolo
models: dict = {}  # run -> (model, temperature)


def send(ev: dict):
    out.write(json.dumps(ev, ensure_ascii=False) + "\n")
    out.flush()


def graph_for(run: str) -> tuple[str, list]:
    if run.startswith("rules-") and RULES_GRAPH.exists():
        return "reglas", load_graph(RULES_GRAPH)
    return "general", load_graph(GEN_OUT / "graph.json")


def router_for(run: str, copy_check: bool, device: str, rid: str):
    if run not in models:
        send({"id": rid, "type": "loading", "run": run})
        models[run] = load_router(RUNS / run / "ckpt" / "best.pt", device)
    base = models[run]
    name, graph = graph_for(run)
    # el modelo pesado se reutiliza; el Router (BM25 + opciones) es barato de armar por pedido
    r = type(base)(base.model, base.T, graph, base.device, base.autocast, base.k,
                   copy_constraint=copy_check, search_check=copy_check, max_calls=base.max_calls)
    return r, name


def handle_inspect(req: dict, rid: str, run: str, device: str):
    raw = req.get("ids")
    if raw is not None:
        if not isinstance(raw, list) or not all(isinstance(i, int) and 0 <= i < MIN_VOCAB for i in raw):
            return send({"id": rid, "type": "error", "message": "ids invalidos"})
        ids = raw
    else:
        ids = encode(str(req.get("prompt", "")))
    if not ids:
        return send({"id": rid, "type": "error", "message": "la pregunta esta vacia"})
    router, _ = router_for(run, False, device, rid)
    send({"id": rid, "type": "inspect", **inspect(router.model, ids, router.T), "run": run, "device": device})
    send({"id": rid, "type": "done", "seconds": 0})


def handle(req: dict, device: str):
    rid, run, prompt = str(req.get("id", "")), str(req.get("run", "")), str(req.get("prompt", "")).strip()
    if not RUN_RE.match(run) or not (RUNS / run / "ckpt" / "best.pt").exists():
        return send({"id": rid, "type": "error", "message": f"no hay checkpoint para {run!r}"})
    if req.get("kind") == "inspect":
        return handle_inspect(req, rid, run, device)
    if not prompt:
        return send({"id": rid, "type": "error", "message": "la pregunta esta vacia"})
    router, graph = router_for(run, bool(req.get("copy_check")), device, rid)
    router.on_event = lambda ev: send({"id": rid, **ev})
    t0 = time.perf_counter()
    send({"id": rid, "type": "start", "run": run, "prompt": prompt, "graph": graph, "copy_check": router.copy_constraint,
          "temperature": router.T, "device": device})
    router.run(prompt)
    send({"id": rid, "type": "done", "seconds": round(time.perf_counter() - t0, 2)})


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    send({"type": "ready", "device": device})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            handle(req, device)
        except Exception as e:  # un pedido roto no tira el worker
            send({"id": str(req.get("id", "")), "type": "error", "message": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
