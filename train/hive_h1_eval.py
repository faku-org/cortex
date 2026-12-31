"""Hive H1 evaluation: domain accuracy, replay, router metrics and latency.

Modular mode evaluates:
  - A_modular: domain router picks math or biology adapter per query;
  - C_oracle: correct adapter forced (isolates router error);
  - router head accuracy and ECE on held-out domain test prompts;
  - replay tasks: arithmetic, Code Mode traces, router action logits
    (val + augment-val) and external eval n=386;
  - inference latency with KV cache, including domain router overhead.

Monolithic mode evaluates B_monolithic on the same domain test, replay and
latency sets.

All accuracies on math arithmetic, Code Mode, theory and biology are scored
with data-gen/verify.ts through eval_router.evaluate.
"""

import argparse
import json
import math
import os
import time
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
    SPECIAL_IDS,
    init_special_rows,
    load_model,
)
from adapter import apply_adapter
from audit_trace import write_jsonl
from domain_router import (
    DOMAIN_IDS,
    DOMAINS,
    domain_logits,
    extract_features,
    load_head,
)
from eval_router import classify, summarize
from hive_h1_data import load_domain_data
from router import action_logits, ece, labels_of, router_metrics
from runtime import VERIFY_CLI, BM25, Router, exec_script, run_bun
from sft_format import decode, encode, load_graph, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
BASELINE_ACTION_CAL = ROOT / "runs" / "router-125m-v2-ext" / "calibration.json"
ANSWER_ID = SPECIAL_IDS[ACTION_TOKENS["answer"]]


def _autocast(device):
    return torch.bfloat16 if device.startswith("cuda") else None


def _load_adapter_model(base_path, adapter_path, device):
    model, _, _ = load_model(base_path, device, extend=True)
    ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
    apply_adapter(model, ck)
    model.eval()
    return model


def _adapter_params(adapter_path):
    ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
    return sum(v.numel() for v in ck["adapter"].values())


def _base_action_temperature(path=None):
    p = Path(path) if path else BASELINE_ACTION_CAL
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8"))["temperature"])
    return 1.0


def _first_call_out(router, prompt, act, probs, ids):
    """First action + call text, the same raw output eval_router scores for non-chain examples.

    Skipping the runtime continuation after a tool result avoids generating the final
    answer (and up to max_calls extra tool calls) when verify.ts only reads the initial
    action and call text.
    """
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
        "calls": [],
    }
    ids = ids + [SPECIAL_IDS[ACTION_TOKENS[act]]]
    if act == "abstain":
        res["raw"] = res["raw_final"] = ACTION_TOKENS[act]
        return res
    budget = {"answer": 96, "search": 48, "execute": 320}[act]
    text = router._call_text(ids, act, budget, prompt, [])
    res["call_text"] = text
    res["raw"] = res["raw_final"] = ACTION_TOKENS[act] + text
    if act == "search":
        scored = router.retriever.search_scored(text, router.k)
        res["retrieved"] = [n["id"] for n, _ in scored]
    elif act == "answer":
        res["final"] = text
    return res


def _batched_generate(model, prompts, acts, device, budget_map, batch_size=32):
    """Greedy text after the action token for a homogeneous batch (all same action)."""
    bs = int(model.block_size)
    out_texts = [None] * len(prompts)
    ac = _autocast(device)
    budget = budget_map[acts[0]]
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            tokens_list = []
            for p in chunk:
                ids = encode(p)[-(bs - budget - 1) :]
                tokens_list.append(ids + [SPECIAL_IDS[ACTION_TOKENS[acts[0]]]])
            lengths = [len(t) for t in tokens_list]
            maxL = max(lengths)
            X = torch.full((len(chunk), maxL), EOT, dtype=torch.long, device=device)
            pos = torch.zeros((len(chunk), maxL), dtype=torch.long, device=device)
            valid = torch.zeros((len(chunk), maxL), dtype=torch.bool, device=device)
            for i, toks in enumerate(tokens_list):
                L = len(toks)
                X[i, :L] = torch.tensor(toks, device=device)
                pos[i, :L] = torch.arange(L, device=device)
                valid[i, :L] = True
            with torch.autocast(device, dtype=ac, enabled=ac is not None):
                logits, past = model.forward_cached(X, position_ids=pos)
            next_logits = logits[
                torch.arange(len(chunk), device=device),
                torch.tensor(lengths, device=device) - 1,
            ]
            ban = torch.zeros(model.wte.weight.size(0), dtype=torch.bool, device=device)
            ban[EOT] = True
            for i in SPECIAL_IDS.values():
                ban[i] = i != END_ID
            ban[MIN_VOCAB:] = True
            generated = [[] for _ in chunk]
            finished = [False] * len(chunk)
            lengths_t = torch.tensor(lengths, device=device)
            for step in range(budget):
                lg = next_logits.float().masked_fill(ban, -float("inf"))
                nxt = lg.argmax(-1)
                toks_cpu = nxt.cpu().tolist()
                for j, t in enumerate(toks_cpu):
                    if finished[j]:
                        continue
                    if t == END_ID:
                        finished[j] = True
                        continue
                    generated[j].append(t)
                    if step + 1 >= budget:
                        finished[j] = True
                if all(finished):
                    break
                active = torch.tensor([not f for f in finished], device=device)
                feed = torch.where(active, nxt, torch.full_like(nxt, END_ID))
                valid = torch.cat(
                    [
                        valid,
                        torch.ones((len(chunk), 1), dtype=torch.bool, device=device),
                    ],
                    dim=1,
                )
                pos_next = (lengths_t + step).unsqueeze(1)
                with torch.autocast(device, dtype=ac, enabled=ac is not None):
                    lg_out, past = model.forward_cached(
                        feed.unsqueeze(1),
                        past=past,
                        position_ids=pos_next,
                        attn_mask=valid[:, None, None, :],
                    )
                next_logits = lg_out[:, 0, :]
            for j, toks in enumerate(generated):
                out_texts[start + j] = decode(toks)
    return out_texts


def _eval_rows(
    model,
    examples,
    graph_path,
    temperature,
    device,
    grammar=True,
    action_model=None,
    audit_out=None,
    audit_lens=False,
    audit_seed=None,
    audit_module=None,
    audit_base_ckpt=None,
    audit_adapter_ckpt=None,
):
    t0 = time.time()
    nodes = load_graph(graph_path)
    gb = {n["id"]: n for n in nodes}
    decision_model = action_model if action_model is not None else model
    router = Router(
        model,
        temperature=temperature,
        graph=nodes,
        device=device,
        autocast=_autocast(device),
        grammar=grammar,
        action_model=action_model,
        audit_trace=bool(audit_out) or bool(audit_lens),
        audit_lens=bool(audit_lens),
        audit_seed=audit_seed,
        audit_module=audit_module,
        audit_base_ckpt=audit_base_ckpt,
        audit_adapter_ckpt=audit_adapter_ckpt,
    )
    outs = [None] * len(examples)
    traces = []
    audit_on = bool(audit_out) or bool(audit_lens)
    if grammar or audit_on:
        for i, ex in enumerate(examples):
            prompt = ex["prompt"]
            world = (
                ex["verify"]["expected"]["world"]
                if ex["verify"]["kind"] == "script_result"
                else None
            )
            if audit_on:
                router.audit_query_id = ex.get("id") or prompt
                router._audit_begin(prompt)
                router._audit_t_gen = time.perf_counter()
            act, probs, ids = router.route(prompt)
            used_run = ex.get("target_action") == "abstain" and act not in (
                "abstain",
                "answer",
            )
            if used_run:
                outs[i] = router.run(prompt, world)
            else:
                if audit_on:
                    router._audit_prompt_ids = list(ids)
                    router._audit_action_id = SPECIAL_IDS[ACTION_TOKENS[act]]
                    router._audit_stage = "answer" if act == "answer" else "call"
                outs[i] = _first_call_out(router, prompt, act, probs, ids)
                if audit_on:
                    if act == "search" and outs[i].get("call_text"):
                        scored_hits = router.retriever.search_scored(
                            outs[i]["call_text"], router.k
                        )
                        outs[i]["retrieved_hits"] = [
                            {
                                "id": n["id"],
                                "label": n.get("label"),
                                "content": n.get("content"),
                                "score": round(sc, 3),
                            }
                            for n, sc in scored_hits
                        ]
                    if act == "execute" and outs[i].get("call_text"):
                        v = exec_script(outs[i]["call_text"], world, "validate")
                        outs[i]["calls"] = [
                            {
                                "action": "execute",
                                "text": outs[i]["call_text"],
                                "result": None,
                                "valid": bool(v.get("ok")),
                            }
                        ]
                        if v.get("ok"):
                            run = exec_script(
                                outs[i]["call_text"], world, "run", router.memory
                            )
                            outs[i]["exec_error"] = not bool(run.get("ok"))
                            outs[i]["error"] = run.get("error")
                            outs[i]["tool_result"] = (
                                json.dumps(run["result"], ensure_ascii=False)
                                if run.get("ok")
                                else f"error: {run.get('error')}"
                            )
                            outs[i]["calls"][0]["result"] = outs[i]["tool_result"]
                        else:
                            outs[i]["invalid_script"] = True
                            outs[i]["error"] = v.get("error")
                    router._audit_finish(prompt, outs[i])
            if audit_on and router.last_trace is not None:
                traces.append(router.last_trace)
    else:
        prompts = [ex["prompt"] for ex in examples]
        ac = _autocast(device)
        raw_logits = action_logits(decision_model, prompts, device, autocast=ac)
        probs_t = F.softmax(raw_logits / temperature, -1)
        acts = [ACTIONS[int(i)] for i in probs_t.argmax(-1).tolist()]
        probs_list = [
            {a: float(probs_t[i, k]) for k, a in enumerate(ACTIONS)}
            for i in range(len(examples))
        ]
        full_idx = [
            i
            for i, ex in enumerate(examples)
            if ex.get("target_action") == "abstain" and acts[i] in ("search", "execute")
        ]
        full_set = set(full_idx)
        for i in full_idx:
            ex = examples[i]
            world = (
                ex["verify"]["expected"]["world"]
                if ex["verify"]["kind"] == "script_result"
                else None
            )
            outs[i] = router.run(ex["prompt"], world)
        gen_idx = [i for i in range(len(examples)) if i not in full_set]
        budget = {"answer": 96, "search": 48, "execute": 320}
        for group_act in ("abstain", "answer", "search", "execute"):
            idx = [i for i in gen_idx if acts[i] == group_act]
            if not idx:
                continue
            if group_act == "abstain":
                texts = [""] * len(idx)
            else:
                gen_model = model if group_act == "answer" else decision_model
                texts = _batched_generate(
                    gen_model,
                    [prompts[i] for i in idx],
                    [group_act] * len(idx),
                    device,
                    budget,
                )
            for i, text in zip(idx, texts):
                act = acts[i]
                res = {
                    "prompt": prompts[i],
                    "action": act,
                    "probs": probs_list[i],
                    "confidence": probs_list[i][act],
                    "call_text": text,
                    "tool_result": None,
                    "retrieved": [],
                    "final": text if act == "answer" else None,
                    "outcome": act,
                    "final_action": act,
                    "not_found": False,
                    "invalid_script": False,
                    "exec_error": False,
                    "error": None,
                    "calls": [],
                    "raw": ACTION_TOKENS[act] + text,
                    "raw_final": ACTION_TOKENS[act] + text,
                }
                if act == "search" and text:
                    scored = router.retriever.search_scored(text, router.k)
                    res["retrieved"] = [n["id"] for n, _ in scored]
                outs[i] = res
    scored = [
        (
            {
                **e,
                "target_action": "answer",
                "verify": {"kind": "answer_exact", "expected": e["target_text"]},
            }
            if e.get("family") == "reglas"
            else e
        )
        for e in examples
    ]
    vrs = run_bun(
        VERIFY_CLI,
        [
            {
                "example": e,
                "output": (
                    o.get("raw_final", o["raw"])
                    if e["family"] == "reglas"
                    else o["raw"]
                ),
            }
            for e, o in zip(scored, outs)
        ],
        timeout=600,
    )
    rows = [classify(e, o, v, gb) for e, o, v in zip(examples, outs, vrs)]
    if traces:
        for rec, vr in zip(traces, vrs):
            rec["verifier"] = {
                "ok": bool(vr.get("ok")),
                "reason": vr.get("reason"),
                "kind": "verify.ts",
            }
        if audit_out:
            write_jsonl(audit_out, traces, append=Path(audit_out).exists())
    print(
        f"[eval] {len(examples)} examples on {Path(graph_path).name} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return rows


def _accuracy(rows):
    return sum(bool(r["ok"]) for r in rows) / len(rows) if rows else None


def _action_accuracy(rows):
    if not rows:
        return None
    return sum(bool(r.get("act_ok", r["pred"] == r["target"])) for r in rows) / len(
        rows
    )


def _hallucination_rate(rows):
    return sum(bool(r["hallucination"]) for r in rows) / len(rows) if rows else None


def _action_metrics(logits, rows, temperature):
    labels = labels_of(rows)
    raw = router_metrics(logits, labels)
    cal = router_metrics(logits, labels, temperature)
    return {
        "n": len(rows),
        "acc_action": raw["acc_action"],
        "ece_raw": raw["ece"],
        "ece_base_T": cal["ece"],
        "base_temperature": temperature,
        "nll_raw": raw["nll"],
        "nll_base_T": cal["nll"],
    }


def _domain_metrics(rows, temperature, labels, logits, calibration):
    m = router_metrics(logits, labels, temperature)
    raw = router_metrics(logits, labels)
    pred = F.softmax(logits / temperature, -1).argmax(-1)
    confusion = {
        "math": {
            "math": int(((pred == 0) & (labels == 0)).sum()),
            "biology": int(((pred == 1) & (labels == 0)).sum()),
        },
        "biology": {
            "math": int(((pred == 0) & (labels == 1)).sum()),
            "biology": int(((pred == 1) & (labels == 1)).sum()),
        },
    }
    return {
        "n": len(labels),
        "acc": m["acc_action"],
        "ece_raw": raw["ece"],
        "ece_calibrated": m["ece"],
        "temperature": temperature,
        "ece_before_fit": calibration.get("ece_before") if calibration else None,
        "ece_after_fit": calibration.get("ece_after") if calibration else None,
        "confusion": confusion,
    }


def _gate_metrics(labels, logits, temperature, calibration):
    """Three-class gate metrics (math, biology, other)."""
    labels_t = torch.tensor(labels)
    raw = router_metrics(logits, labels_t)
    cal = router_metrics(logits, labels_t, temperature)
    pred = F.softmax(logits / temperature, -1).argmax(-1)
    confusion = [
        [int(((pred == i) & (labels_t == j)).sum()) for j in range(3)] for i in range(3)
    ]
    return {
        "n": len(labels),
        "acc": cal["acc_action"],
        "ece_raw": raw["ece"],
        "ece_calibrated": cal["ece"],
        "temperature": temperature,
        "ece_before_fit": calibration.get("ece_before") if calibration else None,
        "ece_after_fit": calibration.get("ece_after") if calibration else None,
        "confusion": confusion,
        "other_rate": float((pred == 2).float().mean().item()) if len(labels) else None,
    }


def _route_names(preds, n_domains):
    return [
        "base" if (n_domains >= 3 and int(p) == 2) else DOMAINS[int(p)] for p in preds
    ]


# Explicit output contracts used as a conservative guard: the learned domain
# head alone misroutes natural OOD prompts (for example external GSM8K/PopQA)
# to the math adapter. Only activate an adapter when both the head and the
# prompt contract agree; otherwise fall back to the frozen base model.
CONTRACT_DOMAINS = {
    "biology": (
        "Respondé solo con el número.",
        "Respondé con una sola palabra.",
    ),
}


def _apply_contract_guard(prompt: str, route: str) -> str:
    patterns = CONTRACT_DOMAINS.get(route)
    if patterns and any(p in prompt for p in patterns):
        return route
    return "base"


def _batched_answer_ids(prompt, model, max_new, device, autocast):
    model.eval()
    bs = int(model.block_size)
    ids = encode(prompt)[-(bs - max_new - 2) :]
    ids = ids + [ANSWER_ID]
    return ids


def generate_answer(model, prompt, device, max_new=24):
    """Greedy answer generation with KV cache; returns (text_ids, n_tokens)."""
    ac = _autocast(device)
    banned = torch.zeros(model.wte.weight.size(0), dtype=torch.bool, device=device)
    banned[EOT] = True
    for i in SPECIAL_IDS.values():
        banned[i] = i != END_ID
    banned[MIN_VOCAB:] = True
    ids = _batched_answer_ids(prompt, model, max_new, device, ac)
    out = []
    with torch.no_grad():
        with torch.autocast(device, dtype=ac, enabled=ac is not None):
            lg, past = model.forward_cached(torch.tensor([ids], device=device), None)
        for _ in range(max_new):
            row = lg[0, -1].float().masked_fill(banned, -float("inf"))
            t = int(row.argmax().item())
            if t == END_ID:
                break
            out.append(t)
            with torch.autocast(device, dtype=ac, enabled=ac is not None):
                lg, past = model.forward_cached(
                    torch.tensor([[t]], device=device), past
                )
    return out, len(out)


def _timed(fn, use_cuda):
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0, out


def _stat(vals):
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    mean = sum(s) / len(s)
    med = s[len(s) // 2]
    p95 = s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]
    return {
        "n": len(s),
        "mean_ms": round(mean, 3),
        "median_ms": round(med, 3),
        "p95_ms": round(p95, 3),
    }


def _latency_prompts(data, limit=None):
    prompts = []
    for ex in data["math"]["test_parts"]["theory"]:
        prompts.append((ex["prompt"], "math"))
    for ex in data["biology"]["test_examples"]:
        prompts.append((ex["prompt"], "biology"))
    if limit:
        prompts = prompts[:limit]
    return prompts


def _measure_latency_model(model, prompts, device):
    use_cuda = device.startswith("cuda")
    for p, _ in prompts[:5]:
        generate_answer(model, p, device)
    times, toks = [], []
    for p, _ in prompts:
        ms, (_, n) = _timed(lambda: generate_answer(model, p, device), use_cuda)
        times.append(ms)
        toks.append(n)
    return {
        "latency_ms": _stat(times),
        "tokens": {"mean": round(sum(toks) / max(len(toks), 1), 2)},
    }


def _measure_latency_modular(base_model, head, T, models, prompts, device):
    use_cuda = device.startswith("cuda")
    ac = _autocast(device)
    head = head.to(device)
    n_domains = int(head.proj.out_features)

    def route(p):
        feat = extract_features(base_model, [p], device, autocast=ac)
        logits = head(feat.to(device)).float().cpu()
        pred = int(logits.argmax())
        if n_domains >= 3 and pred == 2:
            return "base"
        return DOMAINS[pred]

    for p, _ in prompts[:5]:
        route(p)
        generate_answer(models["math"], p, device)
    total_times, router_times, gen_times, toks = [], [], [], []
    for p, _ in prompts:
        rms, chosen = _timed(lambda: route(p), use_cuda)
        gen_model = base_model if chosen == "base" else models[chosen]
        ms, (_, n) = _timed(lambda: generate_answer(gen_model, p, device), use_cuda)
        total_times.append(rms + ms)
        router_times.append(rms)
        gen_times.append(ms)
        toks.append(n)
    return {
        "latency_ms": _stat(total_times),
        "router_overhead_ms": _stat(router_times),
        "adapter_generation_ms": _stat(gen_times),
        "tokens": {"mean": round(sum(toks) / max(len(toks), 1), 2)},
    }


def _measure_latency_oracle(models, prompts, device):
    use_cuda = device.startswith("cuda")
    for p, d in prompts[:5]:
        generate_answer(models[d], p, device)
    times, toks = [], []
    for p, d in prompts:
        ms, (_, n) = _timed(lambda: generate_answer(models[d], p, device), use_cuda)
        times.append(ms)
        toks.append(n)
    return {
        "latency_ms": _stat(times),
        "tokens": {"mean": round(sum(toks) / max(len(toks), 1), 2)},
    }


def _predict_group(base_model, head, T, prompts, device):
    head = head.to(device)
    logits = domain_logits(
        base_model, head, prompts, device, autocast=_autocast(device)
    )
    probs = F.softmax(logits / T, -1)
    return logits, probs.argmax(-1).tolist(), [float(p) for p in probs.max(-1).values]


def _subset(rows, ids):
    want = set(ids)
    return [r for r in rows if r["id"] in want]


def _summarize_rows(rows):
    if not rows:
        return {
            "n": 0,
            "accuracy": None,
            "acc_action": None,
            "hallucination_rate": None,
        }
    out = summarize(rows)
    return {
        k: out.get(k)
        for k in (
            "n",
            "accuracy",
            "acc_action",
            "hallucination_rate",
            "abstain_correct",
            "invalid_scripts",
            "ece_action",
            "ece_outcome",
        )
    }


def evaluate_monolithic(args, device):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_domain_data(Path(args.v2_dir), Path(args.bio_dir), fraction=1.0, seed=0)
    v2_test = read_jsonl(Path(args.v2_dir) / "test.jsonl")
    codemode = [r for r in v2_test if r["family"] == "codemode"]
    if args.limit:
        math_ex = data["math"]["test_examples"][: args.limit]
        bio_ex = data["biology"]["test_examples"][: args.limit]
        codemode = codemode[: args.limit]
    else:
        math_ex = data["math"]["test_examples"]
        bio_ex = data["biology"]["test_examples"]
    if args.limit:
        codemode = v2_test[: args.limit]
        codemode = [r for r in v2_test if r["family"] == "codemode"][: args.limit]

    model, _, _ = load_model(args.monolithic_ckpt, device, extend=True)
    model.eval()
    T_action = _base_action_temperature(args.action_temperature)
    graph = Path(args.v2_dir) / "graph.json"
    all_v2 = math_ex + bio_ex + codemode
    print(
        f"[eval] monolithic v2: math={len(math_ex)} bio={len(bio_ex)} codemode={len(codemode)}",
        flush=True,
    )
    rows_v2 = _eval_rows(
        model,
        all_v2,
        graph,
        T_action,
        device,
        grammar=not args.no_grammar,
        audit_out=getattr(args, "audit_trace", None),
        audit_lens=getattr(args, "audit_lens", False),
        audit_seed=getattr(args, "audit_seed", None),
        audit_module="monolithic",
        audit_base_ckpt=args.monolithic_ckpt,
    )
    math_rows = _subset(rows_v2, [e["id"] for e in math_ex])
    bio_rows = _subset(rows_v2, [e["id"] for e in bio_ex])
    code_rows = _subset(rows_v2, [e["id"] for e in codemode])
    ar_rows = [r for r in math_rows if r["family"] == "aritmetica"]
    theory_rows = [r for r in math_rows if r["family"] == "matematica"]

    ext_ex = read_jsonl(Path(args.external_test))
    if args.limit:
        ext_ex = ext_ex[: args.limit]
    if args.skip_external:
        ext_summary = {"skipped": True}
    else:
        print(f"[eval] external n={len(ext_ex)}", flush=True)
        ext_rows = _eval_rows(
            model,
            ext_ex,
            Path(args.external_graph),
            T_action,
            device,
            grammar=not args.no_grammar,
            audit_out=getattr(args, "audit_trace", None),
            audit_lens=getattr(args, "audit_lens", False),
            audit_seed=getattr(args, "audit_seed", None),
            audit_module="monolithic",
            audit_base_ckpt=args.monolithic_ckpt,
        )
        ext_summary = _summarize_rows(ext_rows)

    val_rows = read_jsonl(Path(args.router_val)) + read_jsonl(
        Path(args.router_augment_val)
    )
    if args.limit:
        val_rows = val_rows[: args.limit]
    logits = action_logits(
        model, [r["prompt"] for r in val_rows], device, autocast=_autocast(device)
    )

    latency = {"skipped": True}
    if not args.skip_latency:
        prompts = _latency_prompts(data, args.limit)
        latency = _measure_latency_model(model, prompts, device)

    summary_path = Path(args.monolithic_summary) if args.monolithic_summary else None
    summary = None
    if summary_path and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    return {
        "mode": "monolithic",
        "run_id": args.run_id,
        "ckpt": str(Path(args.monolithic_ckpt).resolve()),
        "limited": args.limit,
        "trainable_params": {
            "monolithic": summary.get("n_trainable") if summary else None,
            "total_params": summary.get("n_total_params") if summary else None,
        },
        "training_summary": summary,
        "B_monolithic": {
            "domain_accuracy": {
                "math": _accuracy(math_rows),
                "biology": _accuracy(bio_rows),
                "math_theory": _accuracy(theory_rows),
                "math_arithmetic": _accuracy(ar_rows),
            },
            "replay": {
                "arithmetic": _summarize_rows(ar_rows),
                "codemode": _summarize_rows(code_rows),
                "external": ext_summary,
                "router_actions": _action_metrics(logits, val_rows, T_action),
            },
            "latency": latency,
        },
        "baseline_action_temperature": T_action,
    }


def evaluate_modular(args, device):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_domain_data(Path(args.v2_dir), Path(args.bio_dir), fraction=1.0, seed=0)
    math_ex = data["math"]["test_examples"]
    bio_ex = data["biology"]["test_examples"]
    v2_test = read_jsonl(Path(args.v2_dir) / "test.jsonl")
    codemode = [r for r in v2_test if r["family"] == "codemode"]
    ext_ex = read_jsonl(Path(args.external_test))
    val_rows = read_jsonl(Path(args.router_val)) + read_jsonl(
        Path(args.router_augment_val)
    )
    if args.limit:
        math_ex = math_ex[: args.limit]
        bio_ex = bio_ex[: args.limit]
        codemode = codemode[: args.limit]
        ext_ex = ext_ex[: args.limit]
        val_rows = val_rows[: args.limit]

    head, hcfg = load_head(args.router_head, device)
    n_domains = int(hcfg.get("n_domains", 2))
    T_domain = 1.0
    cal_path = Path(args.router_calibration)
    calibration = None
    if cal_path.exists():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        T_domain = float(calibration["temperature"])
    base_model, _, _ = load_model(args.base, device, extend=True)
    base_model.eval()
    T_action = _base_action_temperature(args.action_temperature)

    # Router predictions for every prompt set.
    math_logits, math_pred, _ = _predict_group(
        base_model, head, T_domain, [e["prompt"] for e in math_ex], device
    )
    bio_logits, bio_pred, _ = _predict_group(
        base_model, head, T_domain, [e["prompt"] for e in bio_ex], device
    )
    code_logits, code_pred, _ = _predict_group(
        base_model, head, T_domain, [e["prompt"] for e in codemode], device
    )
    ext_logits, ext_pred, _ = _predict_group(
        base_model, head, T_domain, [e["prompt"] for e in ext_ex], device
    )
    val_logits_head, val_pred, _ = _predict_group(
        base_model, head, T_domain, [e["prompt"] for e in val_rows], device
    )
    theory_idx = [i for i, e in enumerate(math_ex) if e["family"] == "matematica"]
    domain_logits_all = torch.cat([math_logits[theory_idx], bio_logits], 0)
    domain_labels = [0] * len(theory_idx) + [1] * len(bio_ex)
    if n_domains >= 3:
        domain_router = _gate_metrics(
            domain_labels, domain_logits_all, T_domain, calibration
        )
    else:
        domain_router = _domain_metrics(
            [],
            T_domain,
            torch.tensor(domain_labels),
            domain_logits_all,
            calibration,
        )

    models = {
        "math": _load_adapter_model(args.base, args.math_adapter, device),
        "biology": _load_adapter_model(args.base, args.biology_adapter, device),
    }
    all_models = {**models, "base": base_model}
    action_bypass = bool(getattr(args, "action_bypass", False))

    def action_model_for(model_name):
        return base_model if action_bypass else None

    raw_math_routes = _route_names(math_pred, n_domains)
    raw_bio_routes = _route_names(bio_pred, n_domains)
    raw_code_routes = _route_names(code_pred, n_domains)
    raw_ext_routes = _route_names(ext_pred, n_domains)
    raw_val_routes = _route_names(val_pred, n_domains)
    contract_guard = bool(getattr(args, "contract_guard", False))
    if contract_guard:
        math_routes = [
            _apply_contract_guard(e["prompt"], r)
            for e, r in zip(math_ex, raw_math_routes)
        ]
        bio_routes = [
            _apply_contract_guard(e["prompt"], r)
            for e, r in zip(bio_ex, raw_bio_routes)
        ]
        code_routes = [
            _apply_contract_guard(e["prompt"], r)
            for e, r in zip(codemode, raw_code_routes)
        ]
        ext_routes = [
            _apply_contract_guard(e["prompt"], r)
            for e, r in zip(ext_ex, raw_ext_routes)
        ]
        val_routes = [
            _apply_contract_guard(e["prompt"], r)
            for e, r in zip(val_rows, raw_val_routes)
        ]
    else:
        math_routes, bio_routes = raw_math_routes, raw_bio_routes
        code_routes, ext_routes = raw_code_routes, raw_ext_routes
        val_routes = raw_val_routes

    # Collect every (model, dataset) pair needed by A (gate) and C (forced oracle).
    needed: dict[tuple[str, str], dict[str, dict]] = {}

    def need(model_name, dataset, ex):
        needed.setdefault((model_name, dataset), {})[ex["id"]] = ex

    for ex, route in zip(math_ex, math_routes):
        need(route, "v2", ex)
        need("math", "v2", ex)
    for ex, route in zip(bio_ex, bio_routes):
        need(route, "v2", ex)
        need("biology", "v2", ex)
    for ex, route in zip(codemode, code_routes):
        need(route, "v2", ex)
    if not args.skip_external:
        for ex, route in zip(ext_ex, ext_routes):
            need(route, "external", ex)

    rows_map = {}
    for (model_name, dataset), by_id in sorted(needed.items()):
        examples = list(by_id.values())
        graph_path = (
            Path(args.v2_dir) / "graph.json"
            if dataset == "v2"
            else Path(args.external_graph)
        )
        print(
            f"[eval] modular {model_name} on {len(examples)} {dataset} examples",
            flush=True,
        )
        rows = _eval_rows(
            all_models[model_name],
            examples,
            graph_path,
            T_action,
            device,
            grammar=not args.no_grammar,
            action_model=action_model_for(model_name),
            audit_out=getattr(args, "audit_trace", None),
            audit_lens=getattr(args, "audit_lens", False),
            audit_seed=getattr(args, "audit_seed", None),
            audit_module=model_name,
            audit_base_ckpt=args.base,
            audit_adapter_ckpt=(
                args.math_adapter
                if model_name == "math"
                else args.biology_adapter
                if model_name == "biology"
                else None
            ),
        )
        rows_map[(model_name, dataset)] = {r["id"]: r for r in rows}

    def row_for(ex, model_name, dataset="v2"):
        return rows_map[(model_name, dataset)][ex["id"]]

    a_math_rows = [row_for(e, r) for e, r in zip(math_ex, math_routes)]
    a_bio_rows = [row_for(e, r) for e, r in zip(bio_ex, bio_routes)]
    a_code_rows = [row_for(e, r) for e, r in zip(codemode, code_routes)]
    c_math_rows = [row_for(e, "math") for e in math_ex]
    c_bio_rows = [row_for(e, "biology") for e in bio_ex]

    a_math_ar = [r for r in a_math_rows if r["family"] == "aritmetica"]
    a_math_theory = [r for r in a_math_rows if r["family"] == "matematica"]
    c_math_ar = [r for r in c_math_rows if r["family"] == "aritmetica"]
    c_math_theory = [r for r in c_math_rows if r["family"] == "matematica"]

    if args.skip_external:
        ext_summary = {"skipped": True}
        a_ext_rows = []
    else:
        a_ext_rows = [row_for(e, r, "external") for e, r in zip(ext_ex, ext_routes)]
        ext_summary = _summarize_rows(a_ext_rows)

    # Replay router actions under the actual action path.
    if action_bypass:
        val_logits = action_logits(
            base_model,
            [r["prompt"] for r in val_rows],
            device,
            autocast=_autocast(device),
        )
    else:
        val_logits = None
        for model_name in ("math", "biology", "base"):
            idx = [i for i, r in enumerate(val_routes) if r == model_name]
            if not idx:
                continue
            prompts = [val_rows[i]["prompt"] for i in idx]
            lg = action_logits(
                all_models[model_name], prompts, device, autocast=_autocast(device)
            )
            if val_logits is None:
                val_logits = torch.zeros(len(val_rows), lg.size(1))
            for k, i in enumerate(idx):
                val_logits[i] = lg[k]
        if val_logits is None:
            val_logits = torch.zeros(len(val_rows), 4)

    gate_block = None
    if n_domains >= 3:

        def other_rate(routes):
            return (
                sum(1 for r in routes if r == "base") / len(routes) if routes else None
            )

        ar_indices = [i for i, e in enumerate(math_ex) if e["family"] == "aritmetica"]
        ar_routes = [raw_math_routes[i] for i in ar_indices]
        gate_block = {
            "n_domains": 3,
            "domain_test": domain_router,
            "contract_guard": contract_guard,
            "replay_other_rate_raw": {
                "math_arithmetic": {
                    "n": len(ar_routes),
                    "other_rate": other_rate(ar_routes),
                },
                "codemode": {
                    "n": len(raw_code_routes),
                    "other_rate": other_rate(raw_code_routes),
                },
                "external": {
                    "n": len(raw_ext_routes),
                    "other_rate": other_rate(raw_ext_routes),
                },
                "router_actions": {
                    "n": len(raw_val_routes),
                    "other_rate": other_rate(raw_val_routes),
                },
            },
            "adapter_rate_after_guard": {
                "external": 1.0
                - other_rate([r for r in ext_routes if r == "base"]),
                "router_actions": 1.0
                - other_rate([r for r in val_routes if r == "base"]),
            },
        }

    latency_a = {"skipped": True}
    latency_c = {"skipped": True}
    if not args.skip_latency:
        prompts = _latency_prompts(data, args.limit)
        latency_a = _measure_latency_modular(
            base_model, head, T_domain, models, prompts, device
        )
        latency_c = _measure_latency_oracle(models, prompts, device)

    math_adapter_ck = Path(args.math_adapter)
    bio_adapter_ck = Path(args.biology_adapter)
    p_math = _adapter_params(math_adapter_ck)
    p_bio = _adapter_params(bio_adapter_ck)
    p_head = int(hcfg.get("hidden_size", 0)) * n_domains + n_domains

    def modular_domain_block(rows_math, rows_bio, theory_rows, ar_rows):
        return {
            "domain_accuracy": {
                "math": _accuracy(rows_math),
                "biology": _accuracy(rows_bio),
                "math_theory": _accuracy(theory_rows),
                "math_arithmetic": _accuracy(ar_rows),
            },
            "sys_metrics": {
                "domain_router": domain_router,
                "replay": {
                    "arithmetic": _summarize_rows(ar_rows),
                    "codemode": _summarize_rows(a_code_rows),
                    "external": ext_summary,
                    "router_actions": _action_metrics(val_logits, val_rows, T_action),
                },
            },
        }

    a_block = modular_domain_block(a_math_rows, a_bio_rows, a_math_theory, a_math_ar)
    a_block["latency"] = latency_a
    c_block = {
        "domain_accuracy": {
            "math": _accuracy(c_math_rows),
            "biology": _accuracy(c_bio_rows),
            "math_theory": _accuracy(c_math_theory),
            "math_arithmetic": _accuracy(c_math_ar),
        },
        "latency": latency_c,
    }
    gap_math = (
        None
        if c_block["domain_accuracy"]["math"] is None
        or a_block["domain_accuracy"]["math"] is None
        else (c_block["domain_accuracy"]["math"] - a_block["domain_accuracy"]["math"])
        * 100
    )
    gap_bio = (
        None
        if c_block["domain_accuracy"]["biology"] is None
        or a_block["domain_accuracy"]["biology"] is None
        else (
            c_block["domain_accuracy"]["biology"]
            - a_block["domain_accuracy"]["biology"]
        )
        * 100
    )
    math_summary = None
    bio_summary = None
    if args.math_summary and Path(args.math_summary).exists():
        math_summary = json.loads(Path(args.math_summary).read_text(encoding="utf-8"))
    if args.biology_summary and Path(args.biology_summary).exists():
        bio_summary = json.loads(Path(args.biology_summary).read_text(encoding="utf-8"))

    return {
        "mode": "modular",
        "run_id": args.run_id,
        "limited": args.limit,
        "base": str(Path(args.base).resolve()),
        "router_head": {
            "path": str(Path(args.router_head).resolve()),
            "temperature": T_domain,
            "calibration": calibration,
            "n_domains": n_domains,
            "domain_test": domain_router,
            "gate": gate_block,
            "trainable_params": p_head,
        },
        "trainable_params": {
            "math_adapter": p_math,
            "biology_adapter": p_bio,
            "router_head": p_head,
            "total": p_math + p_bio + p_head,
        },
        "training_summary": {"math": math_summary, "biology": bio_summary},
        "A_modular": a_block,
        "C_oracle": c_block,
        "router_gap_pts": {"math": gap_math, "biology": gap_bio},
        "baseline_action_temperature": T_action,
        "architecture": {
            "action_model": "frozen_base" if action_bypass else "gate_selected",
            "adapter_applied": (
                "answer_generation_only"
                if action_bypass
                else "full_router_when_adapter_selected"
            ),
            "gate_classes": n_domains,
            "contract_guard": contract_guard,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["modular", "monolithic"], required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True, help="directory for eval JSON and metrics")
    ap.add_argument(
        "--base", default=str(ROOT / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt")
    )
    ap.add_argument("--math-adapter")
    ap.add_argument("--biology-adapter")
    ap.add_argument("--router-head")
    ap.add_argument("--router-calibration")
    ap.add_argument("--math-summary")
    ap.add_argument("--biology-summary")
    ap.add_argument("--monolithic-ckpt")
    ap.add_argument("--monolithic-summary")
    ap.add_argument("--v2-dir", default=str(ROOT / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(ROOT / "data-gen" / "out-bio"))
    ap.add_argument(
        "--external-test",
        default=str(ROOT / "data-gen" / "external" / "examples.jsonl"),
    )
    ap.add_argument(
        "--external-graph", default=str(ROOT / "data-gen" / "external" / "graph.json")
    )
    ap.add_argument(
        "--router-val", default=str(ROOT / "data-gen" / "out-v2" / "val.jsonl")
    )
    ap.add_argument(
        "--router-augment-val",
        default=str(ROOT / "data-gen" / "out-v2" / "augment-val.jsonl"),
    )
    ap.add_argument("--action-temperature", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument(
        "--no-grammar",
        action="store_true",
        help="disable execute grammar oracle (H1 uses this for all arms)",
    )
    ap.add_argument(
        "--action-bypass",
        action="store_true",
        help="use frozen base for action decisions and non-answer calls (step 1 ablation)",
    )
    ap.add_argument(
        "--contract-guard",
        action="store_true",
        help="activate adapters only when head and explicit output contract agree",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--audit-trace",
        help="write per-query JSONL audit traces (off by default)",
    )
    ap.add_argument("--audit-lens", action="store_true")
    ap.add_argument("--audit-seed", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.mode == "modular":
        for name in (
            "math_adapter",
            "biology_adapter",
            "router_head",
            "router_calibration",
        ):
            if not getattr(a, name):
                raise SystemExit(f"--{name.replace('_', '-')} required for modular")
    else:
        if not a.monolithic_ckpt:
            raise SystemExit("--monolithic-ckpt required for monolithic")
    if not a.action_temperature:
        a.action_temperature = str(BASELINE_ACTION_CAL)
    if a.audit_trace:
        Path(a.audit_trace).unlink(missing_ok=True)
    t0 = time.time()
    out_dir = Path(a.out)
    if a.mode == "modular":
        rep = evaluate_modular(a, a.device)
    else:
        rep = evaluate_monolithic(a, a.device)
    rep["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"-> {out_dir / 'eval.json'} ({rep['seconds']}s)")


if __name__ == "__main__":
    main()
