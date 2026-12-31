"""Evalua el router de punta a punta sobre data-gen/out/test.jsonl.

Uso: python eval_router.py --ckpt runs/<id>/ckpt/best.pt [--mode router|answer_only] [--test ...] [--limit N] [--device cpu]
Corre `runtime.Router` y puntua con `data-gen/verify.ts` (via verify-cli.ts). Escribe
runs/<id>/eval.json (campo `mode`). La temperatura sale de runs/<id>/calibration.json (calibrate.py) o de --temperature.

Inferencia restringida (sin reentrenar): --copy-constraint (literales de execute/search copiados del prompt),
--search-check (search sin la entidad en el top-1 de BM25 -> `not_found` -> abstain inmediato; sin el flag el
gate inyecta `not_found` y decide el modelo), --no-grammar (desactiva la gramática de execute) y
--retrieval wegraph (search contra WeGraph real por MCP). Quedan en eval.json (`copy_constraint`,
`search_check`, `grammar`, `retrieval`, `variant`); usar --out para no pisar el eval.json del run.

--graph: grafo a usar (default data-gen/out/graph.json); el experimento de referencias usa out-rules/graph-eval.json.
En ejemplos de la familia `reglas` el resultado lleva la firma de error (`signatures.py`) y `signatures` por test.

--mode answer_only (linea base de la fase 6): genera la respuesta directo, sin loop de acciones
(`Router.run_direct`). verify.ts puntua cada salida como `<|answer|> T` contra la respuesta esperada
(`sft_format.expected_answer`: valor del hecho, resultado numerico / JSON del script). En unknown /
imposibles cualquier respuesta es alucinacion y abstain_correct = 0 por construccion. Sin acciones ni
confianza: acc_action, ece_*, invalid_scripts, exec_errors, search_recall y per_action quedan en null.

--mode answer_abstain (ablacion): mismo test transformado con `to_no_tools` (todo lo que tiene respuesta
pasa a `answer`, abstain queda igual) y loop normal de acciones; sin tools ni grafo.

--without-graph (ablacion router sin grafo): en el ruteo se excluye la accion `search`; el grafo de
verificacion queda igual. Queda registrado en eval.json (`without_graph`).

Definiciones (por familia y por (familia, accion objetivo)):
  accuracy        verify.ok sobre la salida cruda (accion + texto de la llamada)
  acc_action      la accion elegida == target_action; en `reglas` (cadena search -> execute) se compara la accion
                  final (`pred_final`): el target describe el desenlace, no el primer paso
  abstain_correct abstenciones correctas / ejemplos cuyo objetivo es abstain
  hallucinations  el modelo debia abstenerse y no lo hizo (un `not_found` cuenta como abstencion), o respondio (`answer`) y verify no dio ok
  invalid_scripts scripts `execute` que no parsean o usan identificadores fuera de client.d.ts
  ece_action      ECE (10 bins) de la confianza del router contra "eligio la accion correcta"
  ece_outcome     ECE de la misma confianza contra verify.ok
  search_recall   (solo search) el nodo esperado esta en el top-3 de BM25 para la consulta generada
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from actions import ACTIONS
from audit_trace import write_jsonl
from result_cal import ece_from_rows, predict_result_conf
from router import ece
from runtime import VERIFY_CLI, load_router, run_bun
from sft_format import GEN_OUT, expected_answer, load_graph, read_jsonl, to_no_tools
from signatures import count_signatures, error_signature


def action_ok(family: str, target: str, pred: str, pred_final: str) -> bool:
    """Accion correcta. En `reglas` el target es el desenlace (execute | abstain) y el camino correcto pasa por
    search, asi que cuenta la accion final; en el resto, la primera accion (como en las fases anteriores)."""
    return (pred_final if family == "reglas" else pred) == target


def classify(ex, out, vr, graph_by_id=None) -> dict:
    tgt, pred, ok = ex["target_action"], out["action"], vr["ok"]
    fin = out.get(
        "final_action", pred
    )  # `abstain` si el runtime convirtio un search en not_found
    return {
        "id": ex["id"],
        "family": ex["family"],
        "subtype": ex["subtype"],
        "target": tgt,
        "pred": pred,
        "pred_final": fin,
        "act_ok": action_ok(ex["family"], tgt, pred, fin),
        "not_found": out.get("not_found", False),
        "outcome": out["outcome"],
        "ok": ok,
        "reason": vr["reason"],
        "conf": out["confidence"],
        "probs": out.get("probs"),
        "invalid_script": out["invalid_script"],
        "exec_error": out["exec_error"],
        "hallucination": (tgt == "abstain" and fin != "abstain")
        or (pred == "answer" and not ok),
        "retrieval_hit": (ex["verify"]["expected"]["node"] in out["retrieved"])
        if tgt == "search" and pred == "search"
        else None,
        "final": out["final"],
        "call_text": out["call_text"][:300],
        # experimento de referencias: llamadas encadenadas y firma de error (solo familia `reglas`)
        "calls": [
            {
                "action": c["action"],
                "text": c["text"][:300],
                "result": (c["result"] or "")[:200],
            }
            for c in out.get("calls") or []
        ],
        "signature": error_signature(ex, out, ok, graph_by_id or {}),
    }


def summarize(rows: list[dict], direct: bool = False) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    rate = lambda c, d: (c / d) if d else None
    ab = [r for r in rows if r["target"] == "abstain"]
    base = {
        "n": n,
        "accuracy": rate(sum(r["ok"] for r in rows), n),
        "n_abstain_target": len(ab),
        "abstain_correct": rate(
            sum(r.get("pred_final", r["pred"]) == "abstain" for r in ab), len(ab)
        ),
        "hallucinations": sum(r["hallucination"] for r in rows),
        "hallucination_rate": rate(sum(r["hallucination"] for r in rows), n),
    }
    if direct:  # sin acciones, herramientas ni confianza
        return {
            **base,
            "acc_action": None,
            "invalid_scripts": None,
            "invalid_script_rate": None,
            "exec_errors": None,
            "ece_action": None,
            "ece_outcome": None,
            "ece_result": None,
            "search_recall": None,
        }
    conf = torch.tensor([r["conf"] for r in rows])
    act_ok = torch.tensor([r.get("act_ok", r["pred"] == r["target"]) for r in rows])
    out_ok = torch.tensor([r["ok"] for r in rows])
    ex = [r for r in rows if r["pred"] == "execute"]
    se = [r for r in rows if r["retrieval_hit"] is not None]
    sigs = count_signatures(rows)
    return {
        **base,
        **({"signatures": sigs} if sigs else {}),
        "acc_action": rate(int(act_ok.sum()), n),
        "invalid_scripts": sum(r["invalid_script"] for r in rows),
        "invalid_script_rate": rate(sum(r["invalid_script"] for r in rows), len(ex)),
        "exec_errors": sum(r["exec_error"] for r in rows),
        "not_found": sum(r.get("not_found", False) for r in rows),
        "ece_action": ece(conf, act_ok),
        "ece_outcome": ece(conf, out_ok),
        "ece_result": ece_from_rows(rows)
        if all("result_conf" in r for r in rows)
        else None,
        "search_recall": rate(sum(r["retrieval_hit"] for r in se), len(se)),
    }


def per_action_pr(rows) -> dict:
    out = {}
    for a in ACTIONS:
        tp = sum(r["pred"] == a and r["target"] == a for r in rows)
        npred, ntrue = (
            sum(r["pred"] == a for r in rows),
            sum(r["target"] == a for r in rows),
        )
        out[a] = {
            "precision": tp / npred if npred else None,
            "recall": tp / ntrue if ntrue else None,
            "support": ntrue,
        }
    return out


def score_example(ex: dict, graph_by_id: dict) -> dict:
    """Ejemplo contra el que verify.ts puntua la respuesta directa: `answer_exact` con la respuesta esperada;
    los abstain se dejan tal cual (cualquier `<|answer|>` falla con 'accion answer, se esperaba abstain')."""
    exp = expected_answer(ex, graph_by_id)
    if exp is None:
        return ex
    return {
        **ex,
        "target_action": "answer",
        "verify": {"kind": "answer_exact", "expected": exp},
    }


def _scored_raw(ex, out) -> str:
    """Lo que puntua verify.ts: la salida cruda; en `reglas` (cadena search -> execute) el ultimo `execute`."""
    return out.get("raw_final", out["raw"]) if ex["family"] == "reglas" else out["raw"]


def evaluate(
    router,
    examples: list[dict],
    mode: str = "router",
    graph_by_id: dict | None = None,
    result_cal: dict | None = None,
    audit_out: str | None = None,
) -> dict:
    direct = mode == "answer_only"
    outs = []
    traces = []
    for ex in examples:
        if getattr(router, "audit_trace", False):
            router.audit_query_id = ex.get("id") or ex["prompt"]
        if direct:
            outs.append(router.run_direct(ex["prompt"]))
        else:
            w = (
                ex["verify"]["expected"]["world"]
                if ex["verify"]["kind"] == "script_result"
                else None
            )
            outs.append(router.run(ex["prompt"], w))
        if getattr(router, "audit_trace", False) and router.last_trace is not None:
            traces.append(router.last_trace)
    scored = [score_example(e, graph_by_id) for e in examples] if direct else examples
    vrs = run_bun(
        VERIFY_CLI,
        [{"example": e, "output": _scored_raw(e, o)} for e, o in zip(scored, outs)],
        timeout=600,
    )
    rows = [classify(e, o, v, graph_by_id) for e, o, v in zip(examples, outs, vrs)]
    if traces:
        for rec, row, vr in zip(traces, rows, vrs):
            rec["verifier"] = {
                "ok": bool(vr.get("ok")),
                "reason": vr.get("reason"),
                "kind": "verify.ts",
            }
            rec["query_id"] = row.get("id") or rec.get("query_id")
        if audit_out:
            write_jsonl(audit_out, traces)
    if result_cal and mode == "router":
        for r in rows:
            r["result_conf"] = predict_result_conf(result_cal, r)
    if direct:  # `final` es la respuesta; `call_text` queda vacio para no duplicarla
        for r in rows:
            r["call_text"] = ""
    fams = sorted({r["family"] for r in rows})
    by_family = {}
    for f in fams:
        fr = [r for r in rows if r["family"] == f]
        by_family[f] = {
            **summarize(fr, direct),
            "by_action": {
                a: summarize([r for r in fr if r["target"] == a], direct)
                for a in ACTIONS
                if any(r["target"] == a for r in fr)
            },
            "by_subtype": {
                st: summarize([r for r in fr if r["subtype"] == st], direct)
                for st in sorted({r["subtype"] for r in fr})
            },
        }
    overall = {
        **summarize(rows, direct),
        "per_action": None if direct else per_action_pr(rows),
    }
    return {"overall": overall, "by_family": by_family, "results": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--mode", choices=["router", "answer_only", "answer_abstain"], default="router"
    )
    ap.add_argument("--test", default=str(GEN_OUT / "test.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--out")
    ap.add_argument("--copy-constraint", action="store_true")
    ap.add_argument("--search-check", action="store_true")
    ap.add_argument(
        "--without-graph",
        action="store_true",
        help="router sin grafo: search no se elige",
    )
    ap.add_argument(
        "--graph",
        help="graph.json del runtime y de la verificacion (default: data-gen/out/graph.json)",
    )
    ap.add_argument(
        "--retrieval",
        choices=["local", "wegraph"],
        default="local",
        help="search: BM25 sobre graph.json (local) o WeGraph real por Code Mode (wegraph)",
    )
    ap.add_argument("--wegraph-url", default=os.environ.get("WEGRAPH_URL"))
    ap.add_argument("--wegraph-token", default=os.environ.get("WEGRAPH_TOKEN"))
    ap.add_argument(
        "--no-grammar",
        action="store_true",
        help="desactiva la gramatica de execute durante la decodificacion",
    )
    ap.add_argument(
        "--variant", help="etiqueta para compare.py (default: segun los flags)"
    )
    ap.add_argument(
        "--result-calibration",
        help="JSON de result_calibration.json (default: <run>/result_calibration.json si existe)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--audit-trace",
        help="write per-query JSONL audit traces to this path (off by default)",
    )
    ap.add_argument(
        "--audit-lens",
        action="store_true",
        help="include optional logit-lens dumps in the audit traces",
    )
    ap.add_argument("--audit-seed", type=int, default=None)
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()
    nodes = load_graph(a.graph)
    from wegraph import make_retriever

    retriever = (
        make_retriever(a.retrieval, nodes, a.wegraph_url, a.wegraph_token)
        if a.retrieval == "wegraph"
        else None
    )
    router = load_router(
        ckpt,
        a.device,
        a.temperature,
        graph=[] if a.without_graph else nodes,
        copy_constraint=a.copy_constraint,
        search_check=a.search_check,
        no_search=a.without_graph,
        retriever=retriever,
        grammar=not a.no_grammar,
        audit_trace=bool(a.audit_trace) or a.audit_lens,
        audit_lens=a.audit_lens,
        audit_seed=a.audit_seed,
        audit_base_ckpt=str(ckpt),
    )
    variant = (
        a.variant
        or "+".join(
            [
                n
                for n, f in (
                    ("copy", a.copy_constraint),
                    ("check", a.search_check),
                    ("nograph", a.without_graph),
                )
                if f
            ]
        )
        or "base"
    )
    ex = read_jsonl(a.test)[: a.limit]
    gb = {n["id"]: n for n in nodes}
    if a.mode == "answer_abstain":
        ex = [to_no_tools(e, gb) for e in ex]
    t0 = time.time()
    rcal_path = (
        Path(a.result_calibration)
        if a.result_calibration
        else ckpt.parent.parent / "result_calibration.json"
    )
    result_cal = (
        json.loads(rcal_path.read_text(encoding="utf-8"))
        if rcal_path.exists() and a.mode == "router"
        else None
    )
    rep = evaluate(
        router, ex, a.mode, gb, result_cal=result_cal, audit_out=a.audit_trace
    )
    run = ckpt.parent.parent.name
    rep = {
        "run": run,
        "mode": a.mode,
        "ckpt": str(ckpt),
        "test": str(a.test),
        "temperature": router.T,
        "graph": a.graph,
        "copy_constraint": a.copy_constraint,
        "search_check": a.search_check,
        "without_graph": a.without_graph,
        "grammar": not a.no_grammar,
        "retrieval": a.retrieval,
        "wegraph_url": a.wegraph_url if a.retrieval == "wegraph" else None,
        "result_calibration": str(rcal_path) if result_cal else None,
        "variant": variant,
        "seconds": time.time() - t0,
        **rep,
    }
    out = Path(a.out) if a.out else ckpt.parent.parent / "eval.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    o = rep["overall"]
    f3 = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(
        f"mode={a.mode} variant={variant} n={o['n']} accuracy={f3(o['accuracy'])} acc_action={f3(o['acc_action'])} "
        f"ece_action={f3(o['ece_action'])} ece_outcome={f3(o['ece_outcome'])} ece_result={f3(o.get('ece_result'))} "
        f"halluc={f3(o['hallucination_rate'])} invalid_scripts={o['invalid_scripts']}"
    )
    if o.get("signatures"):
        print("  firmas: " + " ".join(f"{k}={v}" for k, v in o["signatures"].items()))
    for f, s in rep["by_family"].items():
        print(
            f"  {f}: n={s['n']} acc={f3(s['accuracy'])} acc_action={f3(s['acc_action'])} halluc={s['hallucinations']} ece={f3(s['ece_action'])}"
        )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
