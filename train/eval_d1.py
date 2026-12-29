"""Evalua un modelo de decision d1 (Liquid) sobre el mismo test del router.

Llama a un endpoint System One (`/v1/systemone`) con una pregunta `choice` de 4 acciones
(answer/search/execute/abstain) por ejemplo y guarda aciertos, confianza por accion y confusion.

Uso local (llama-server con d1-omni, endpoint /v1/systemone):
  python eval_d1.py --endpoint http://127.0.0.1:8080/v1/systemone --name d1-omni-600M \
    --test ../data-gen/out-v2/test.jsonl --out ../runs/eval-d1/d1-omni-600M.json
Uso hosted (API de Liquid):
  python eval_d1.py --endpoint https://api.liquid.ai/decisions/v1/systemone --model d1.2 \
    --api-key-env LIQUID_API_KEY --name d1.2 --test ... --out ...
Uso OpenCode Go (decision models jev-1.16 / gemini-decision-2, credencial OAuth local):
  python eval_d1.py --endpoint https://opencode.ai/inference/go/systemone/v1/systemone \
    --model jev-1.16 --auth-opencode --name jev-1.16 --test ... --out ...
"""

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from sft_format import GEN_OUT, read_jsonl

ACTIONS = ["answer", "search", "execute", "abstain"]
INSTRUCTIONS = (
    "Elegí la accion correcta para responder la pregunta del usuario, "
    "usando el contrato del router de Cortex."
)
CRITERIA = {
    "answer": "Responder de memoria con lo que el modelo sabe: hechos de conocimiento general "
    "o datos que ya estan en sus pesos.",
    "search": "Consultar un grafo externo de hechos: preguntas sobre una entidad concreta "
    "(empresa, persona o ciudad) cuyo dato puede estar guardado afuera.",
    "execute": "Escribir y ejecutar un script corto: aritmetica, factoriales, potencias o "
    "consultas a listas e items de una API (Code Mode).",
    "abstain": "Abstenerse: la pregunta es imposible de responder (futuro, datos privados o "
    "entidades inexistentes) o no hay forma de saberlo.",
}


def make_payload(prompt: str, model: str | None) -> dict:
    payload = {
        "state": prompt,
        "questions": {
            "action": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": CRITERIA,
            }
        },
    }
    if model:
        payload["model"] = model
    return payload


def post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract(resp: dict) -> dict:
    """Acepta la respuesta del System One (Liquid) y la de llama.cpp; devuelve choice/probs/conf."""
    ans = (
        resp.get("answers", resp).get("action", {})
        if isinstance(resp.get("answers", resp), dict)
        else {}
    )
    if isinstance(ans, str):
        return {
            "choice": ans,
            "probabilities": {a: (1.0 if a == ans else 0.0) for a in ACTIONS},
            "confidence": 1.0,
        }
    probs = (
        ans.get("probabilities") or ans.get("distribution") or ans.get("scores") or {}
    )
    if isinstance(probs, list):
        probs = {a: float(p) for a, p in zip(ACTIONS, probs)}
    choice = ans.get("choice") or ans.get("label") or ans.get("value")
    conf = ans.get("confidence", ans.get("probability"))
    if choice is None and probs:
        choice = max(probs, key=probs.get)
    if conf is None and probs and choice in probs:
        conf = probs[choice]
    return {"choice": choice, "probabilities": probs, "confidence": conf}


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    if not conf:
        return 0.0
    tot = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [
            j
            for j, c in enumerate(conf)
            if (lo <= c < hi) or (i == bins - 1 and hi <= c <= 1.0)
        ]
        if idx:
            rate = sum(correct[j] for j in idx) / len(idx)
            conf_mean = sum(conf[j] for j in idx) / len(idx)
            tot += len(idx) / len(conf) * abs(rate - conf_mean)
    return tot


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    ok = [bool(r["ok"]) for r in rows]
    conf = [
        float(r["confidence"]) if r.get("confidence") is not None else 0.5 for r in rows
    ]
    per = {}
    for a in ACTIONS:
        npred = sum(r["pred"] == a for r in rows)
        ntrue = sum(r["target"] == a for r in rows)
        tp = sum(r["pred"] == a and r["target"] == a for r in rows)
        per[a] = {
            "precision": tp / npred if npred else None,
            "recall": tp / ntrue if ntrue else None,
            "support": ntrue,
            "predicted": npred,
        }
    return {
        "n": n,
        "accuracy": sum(ok) / n,
        "acc_action": sum(ok) / n,
        "ece_action": ece(conf, ok),
        "per_action": per,
    }


def opencode_token() -> str:
    """Token OAuth de la cuenta OpenCode activa (endpoint inference/go de OpenCode)."""
    out = subprocess.run(
        ["opencode", "auth", "export"], capture_output=True, text=True, check=True
    )
    for cred in json.loads(out.stdout):
        if cred.get("integrationID") == "opencode" and cred.get("active"):
            token = cred.get("value", {}).get("access")
            if token:
                return token
    raise SystemExit("no hay credencial activa de OpenCode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=str(GEN_OUT / "test.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/systemone")
    ap.add_argument(
        "--model",
        help="modelo hosted (ej. d1.2, jev-1.16); omitir para llama-server local",
    )
    ap.add_argument("--name", help="nombre del reporte (default: model o endpoint)")
    ap.add_argument("--api-key-env", default="LIQUID_API_KEY")
    ap.add_argument(
        "--auth-from-opencode",
        action="store_true",
        help="usa el token OAuth activo de OpenCode (inference/go de OpenCode)",
    )
    ap.add_argument(
        "--header",
        action="append",
        default=[],
        metavar="Name:Value",
        help="header extra",
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--sleep", type=float, default=0.0)
    a = ap.parse_args()
    name = a.name or a.model or "d1"
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    for raw in a.header:
        hname, _, value = raw.partition(":")
        if not hname or not value:
            raise SystemExit(f"header invalido: {raw}")
        headers[hname.strip()] = value.strip()
    if a.auth_from_opencode:
        headers["Authorization"] = f"Bearer {opencode_token()}"
    elif a.model:
        key = os.environ.get(a.api_key_env)
        if not key:
            raise SystemExit(f"falta {a.api_key_env} para el endpoint hosted")
        headers["Authorization"] = f"Bearer {key}"
    examples = read_jsonl(a.test)[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.with_suffix(".jsonl")
    cached = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["id"]] = row
    t0 = time.time()
    with cache.open("a", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            if ex["id"] in cached:
                continue
            payload = make_payload(ex["prompt"], a.model)
            last = None
            for attempt in range(3):
                try:
                    resp = post(a.endpoint, payload, headers, a.timeout)
                    got = extract(resp)
                    if got["choice"] not in ACTIONS:
                        raise ValueError(f"choice inesperado: {got}")
                    row = {
                        "id": ex["id"],
                        "family": ex["family"],
                        "subtype": ex["subtype"],
                        "target": ex["target_action"],
                        "pred": got["choice"],
                        "ok": got["choice"] == ex["target_action"],
                        "confidence": got["confidence"],
                        "probabilities": got["probabilities"],
                    }
                    break
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
                    last = e
                    if attempt == 2:
                        raise SystemExit(f"fallo en {ex['id']}: {last}")
                    time.sleep(1.0 + attempt)
            cached[ex["id"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(examples)}", flush=True)
            if a.sleep:
                time.sleep(a.sleep)
    rows = [cached[e["id"]] for e in examples if e["id"] in cached]
    fams = sorted({r["family"] for r in rows})
    by_family = {f: summarize([r for r in rows if r["family"] == f]) for f in fams}
    by_subtype = {
        f"{f}/{st}": summarize(
            [r for r in rows if r["family"] == f and r["subtype"] == st]
        )
        for f in fams
        for st in sorted({r["subtype"] for r in rows if r["family"] == f})
    }
    rep = {
        "name": name,
        "model": a.model,
        "endpoint": a.endpoint,
        "test": a.test,
        "instructions": INSTRUCTIONS,
        "criteria": CRITERIA,
        "seconds": round(time.time() - t0, 1),
        "overall": summarize(rows),
        "by_family": by_family,
        "by_subtype": by_subtype,
        "results": rows,
    }
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    o = rep["overall"]
    print(
        f"name={name} n={o['n']} acc_action={o['acc_action']:.3f} ece_action={o['ece_action']:.3f}"
    )
    for f, s in by_family.items():
        print(f"  {f}: n={s['n']} acc={s['accuracy']:.3f} ece={s['ece_action']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
