"""Train and evaluate the P2 hybrid Hive router.

Inference and a cheap linear head only. Fresh test set is loaded after
selection. Does not use the H1 contract-template guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path

import torch

from actions import END_ID, EOT, MIN_VOCAB, SPECIAL_IDS, load_model
from adapter import apply_adapter
from audit_trace import (
    build_lens_positions,
    empty_record,
    logit_lens_dump,
    token_stats,
    validate_jsonl,
    write_jsonl,
)
from domain_router import extract_features, save_head, train_head
from hive_h1_eval import ANSWER_ID, generate_answer
from hive_hybrid_analyze import analyze_dir
from hive_hybrid_data import load_train_val, read_jsonl
from hybrid_router import (
    ROUTE_IDS,
    ROUTES,
    auroc,
    combine_confidence,
    combined_confidence_for,
    ece_bins,
    hybrid_decision,
    learned_decision,
    operand_min_prob,
    rule_route,
    selective_accuracy,
)
from runtime import Router
from sft_format import decode, encode, load_graph

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")
FRESH = ROOT / "data-gen" / "hive-hybrid-route" / "test.jsonl"
FREEZE = ROOT / "data-gen" / "hive-hybrid-route" / "freeze.json"
EXAMPLES = ROOT / "docs" / "hive-hybrid-examples"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def probe_sandbox():
    """Fail fast if the QuickJS sandbox Worker cannot run a known script.

    A worktree without node_modules makes every execute call return
    "The sandbox ended with an error" while validation still passes, which
    silently zeroes arithmetic accuracy. Probe once before scoring.
    """
    from runtime import exec_script

    r = exec_script('return String(BigInt("2") + BigInt("3"));', None, "run", None)
    if not r.get("ok") or str(r.get("result")) != "5":
        raise SystemExit(f"sandbox probe failed: {r!r}. Run bun install in this worktree.")
    return r


def _labels(rows):
    return torch.tensor(
        [ROUTE_IDS[r["route"] if "route" in r else r["target_route"]] for r in rows]
    )


def _fit_temperature(logits, labels):
    best_t, best = 1.0, 1e9
    y = torch.tensor(labels)
    x = torch.tensor(logits)
    for t in [i / 20 for i in range(5, 81)]:
        logp = torch.log_softmax(x / t, dim=-1)
        nll = float(-logp[torch.arange(len(y)), y].mean())
        if nll < best:
            best, best_t = nll, t
    return best_t


def _fit_margin(prompts, logits, labels, temperature):
    best_m, best_acc = 0.15, -1.0
    for m in [i / 20 for i in range(1, 12)]:
        correct = 0
        for p, lg, y in zip(prompts, logits, labels):
            dec = hybrid_decision(p, lg, temperature, m)
            correct += int(dec["route"] == ROUTES[y])
        acc = correct / len(prompts)
        if acc > best_acc:
            best_acc, best_m = acc, m
    return best_m, best_acc


def _route_rows(arm, rows, logits, temperature, margin):
    out = []
    for rec, lg in zip(rows, logits):
        prompt = rec["prompt"]
        gold = rec.get("target_route") or rec.get("route")
        if arm == "rules":
            dec = rule_route(prompt)
            decision = {
                "route": dec["route"],
                "reason": dec["reason"],
                "detail": dec["detail"],
                "rule": dec,
                "learned": None,
                "disagree": False,
                "margin": None,
                "confidence": 1.0,
                "probs": None,
            }
        elif arm == "learned":
            learned = learned_decision(lg, temperature)
            rule = rule_route(prompt)
            decision = {
                "route": learned["route"],
                "reason": learned["reason"],
                "detail": learned["detail"],
                "rule": rule,
                "learned": learned,
                "disagree": rule["route"] != learned["route"],
                "margin": learned["margin"],
                "confidence": learned["confidence"],
                "probs": learned["probs"],
            }
        else:
            decision = hybrid_decision(prompt, lg, temperature, margin)
        out.append(
            {
                "id": rec.get("id"),
                "gold": gold,
                "family": rec.get("family"),
                "prompt": prompt,
                **decision,
            }
        )
    return out


def _family_acc(rows):
    by = {}
    for r in rows:
        fam = r.get("family") or "unknown"
        by.setdefault(fam, [0, 0])
        by[fam][1] += 1
        by[fam][0] += int(r["route"] == r["gold"])
    return {k: {"n": n, "acc": c / n} for k, (c, n) in by.items()}


def _metrics(rows):
    n = len(rows)
    correct = [int(r["route"] == r["gold"]) for r in rows]
    acc = sum(correct) / n if n else None
    adapter_false = [
        r
        for r in rows
        if r["gold"] in ("base", "abstain") and r["route"] in ("math", "biology")
    ]
    ood = [r for r in rows if r["gold"] in ("base", "abstain")]
    conf = [float(r["confidence"] if r["confidence"] is not None else 0.0) for r in rows]
    ece, bins = ece_bins(conf, correct)
    disagree_scores = [1.0 if r.get("disagree") else 0.0 for r in rows]
    misroute = [1 - c for c in correct]
    return {
        "n": n,
        "accuracy": acc,
        "adapter_false_n": len(adapter_false),
        "adapter_false_rate": (len(adapter_false) / len(ood)) if ood else None,
        "ece": ece,
        "ece_bins": bins,
        "disagree_auroc": auroc(disagree_scores, misroute),
        "family": _family_acc(rows),
        "in_domain_accuracy": _indomain_acc(rows),
        "correct": correct,
        "conf": conf,
    }


def _indomain_acc(routed):
    items = [
        r
        for r in routed
        if r.get("family") in ("math", "biology", "arithmetic")
        or r.get("gold") in ("math", "biology")
    ]
    if not items:
        return None
    return sum(int(r["route"] == r["gold"]) for r in items) / len(items)


def _fold(s):
    text = unicodedata.normalize("NFD", str(s).strip().lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _norm(s):
    return " ".join(_fold(s).split())


def _exact(pred, gold, aliases=None):
    if gold is None:
        return False
    p = _norm(pred)
    if p == _norm(gold):
        return True
    for a in aliases or []:
        if p == _norm(a):
            return True
    return False


def _load_adapter_model(base, adapter, device):
    model, _, _ = load_model(str(base), device, extend=True)
    ck = torch.load(adapter, map_location="cpu", weights_only=False)
    apply_adapter(model, ck)
    model.eval()
    return model


def _answer_text(model, prompt, device):
    ids, _n = generate_answer(model, prompt, device, max_new=16)
    return decode(ids)


def _gold_token_ids(gold):
    if gold is None:
        return []
    text = str(gold).strip()
    if not text:
        return []
    ids = encode(text)
    spaced = encode(" " + text)
    out = []
    for seq in (ids, spaced):
        if seq and seq[0] not in out:
            out.append(seq[0])
    return out


def gold_lens_layer(lens, gold, top_k=5):
    """First layer where a gold first-token id enters top-k at answer_0."""
    ids = set(_gold_token_ids(gold))
    if not ids or not lens:
        return {"gold_ids": list(ids), "first_layer": None, "never": True}
    pos = None
    for item in lens.get("positions") or []:
        if item.get("name") == "answer_0":
            pos = item
            break
    if pos is None:
        return {"gold_ids": list(ids), "first_layer": None, "never": True}
    for layer in pos.get("layers") or []:
        top_ids = [t.get("id") for t in (layer.get("top") or [])[:top_k]]
        if any(i in ids for i in top_ids):
            return {
                "gold_ids": list(ids),
                "first_layer": int(layer.get("layer")),
                "never": False,
            }
    return {"gold_ids": list(ids), "first_layer": None, "never": True}


@torch.no_grad()
def generate_traced(model, prompt, device, max_new=16, lens=True):
    """Same greedy path as generate_answer, plus per-token stats and optional lens."""
    ac = torch.bfloat16 if str(device).startswith("cuda") else None
    banned = torch.zeros(model.wte.weight.size(0), dtype=torch.bool, device=device)
    banned[EOT] = True
    for i in SPECIAL_IDS.values():
        banned[i] = i != END_ID
    banned[MIN_VOCAB:] = True
    bs = int(model.block_size)
    prompt_ids = encode(prompt)[-(bs - max_new - 2) :]
    ids = prompt_ids + [ANSWER_ID]
    out = []
    tokens = []
    with torch.autocast(device, dtype=ac, enabled=ac is not None):
        lg, past = model.forward_cached(torch.tensor([ids], device=device), None)
    for _ in range(max_new):
        row = lg[0, -1].float().masked_fill(banned, -float("inf"))
        t = int(row.argmax().item())
        if t == END_ID:
            break
        stats = token_stats(row, t)
        tokens.append(
            {
                "id": t,
                "text": decode([t]),
                "p": stats["p"],
                "entropy": stats["entropy"],
                "stage": "answer",
            }
        )
        out.append(t)
        with torch.autocast(device, dtype=ac, enabled=ac is not None):
            lg, past = model.forward_cached(
                torch.tensor([[t]], device=device), past
            )
    dump = None
    if lens:
        full = prompt_ids + [ANSWER_ID] + out
        positions = build_lens_positions(full, len(prompt_ids), out, max_answer=max_new)
        dump = logit_lens_dump(model, full, positions, top_k=5)
    return decode(out), tokens, dump


@torch.no_grad()
def _first_token_stats(model, prompt, device):
    ids = encode(prompt)[-(model.block_size - 2) :] + [ANSWER_ID]
    logits, _ = model(torch.tensor([ids], device=device))
    stats = token_stats(logits[0, -1].float(), int(logits[0, -1].argmax()))
    return stats["p"], stats["entropy"]


def _paired_ci(a, b, n_boot=1000, seed=0):
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs:
        return None
    boots = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "mean": sum(diffs) / n,
        "lo": boots[int(0.025 * n_boot)],
        "hi": boots[int(0.975 * n_boot)],
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _module_action(route, family):
    if route == "abstain":
        return "abstain"
    if route == "base" and family in ("arithmetic", "aritmetica"):
        return "execute"
    return "answer"


def _chosen_action(route, family):
    return _module_action(route, family)


class ModuleBank:
    def __init__(
        self,
        base_path,
        math_ad,
        bio_ad,
        graph,
        device,
        audit_trace=True,
        audit_lens=True,
        seed=0,
        force_execute=False,
        copy_constraint=False,
    ):
        self.base_path = base_path
        self.math_ad = math_ad
        self.bio_ad = bio_ad
        self.graph = graph
        self.device = device
        self.audit_trace = bool(audit_trace)
        self.audit_lens = bool(audit_lens)
        self.force_execute = bool(force_execute)
        self.copy_constraint = bool(copy_constraint)
        self.seed = seed
        self.math_model = _load_adapter_model(base_path, math_ad, device)
        self.bio_model = _load_adapter_model(base_path, bio_ad, device)
        self.base_model, _, _ = load_model(str(base_path), device, extend=True)
        self.base_model.eval()
        self.router = Router(
            self.base_model,
            graph=graph,
            device=device,
            grammar=True,
            kv_cache=True,
            copy_constraint=self.copy_constraint,
            audit_trace=self.audit_trace,
            audit_lens=self.audit_lens,
            audit_seed=seed,
            audit_module="base",
            audit_base_ckpt=str(base_path),
        )

    def close(self):
        del self.math_model, self.bio_model, self.base_model, self.router
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def _model_for(self, route):
        if route == "math":
            return self.math_model, self.math_ad
        if route == "biology":
            return self.bio_model, self.bio_ad
        return self.base_model, None

    def answer(self, ex, route, route_row=None, arm="hybrid", split="fresh"):
        family = ex.get("family")
        gold = ex.get("target_text")
        aliases = (ex.get("verify") or {}).get("aliases")
        kind = (ex.get("verify") or {}).get("kind")
        pred = ""
        first_p = None
        first_h = None
        op_min = None
        verifier_ok = False
        tokens = []
        lens = None
        action = _module_action(route, family)
        rec = empty_record(ex.get("id") or ex.get("prompt"), ex["prompt"], seed=self.seed)
        if route_row:
            _overlay_router(rec, route_row, route_row.get("temperature"), None)
        rec["module"] = {
            "name": route,
            "adapter": None
            if route in ("base", "abstain")
            else str(self.math_ad if route == "math" else self.bio_ad),
        }
        rec["arm"] = arm
        rec["split"] = split
        rec["family"] = family
        rec["gold_route"] = ex.get("target_route") or (route_row or {}).get("gold")
        if route == "abstain":
            pred = ""
            verifier_ok = ex.get("target_route") == "abstain" or ex.get(
                "target_action"
            ) == "abstain"
            rec["answer"] = ""
            rec["outcome"] = "abstain"
        elif action == "execute":
            world = None
            if kind == "script_result":
                world = (ex.get("verify") or {}).get("expected", {}).get("world")
            self.router.audit_trace = self.audit_trace
            self.router.audit_lens = self.audit_lens
            self.router.audit_query_id = ex.get("id")
            force = "execute" if self.force_execute else None
            out = self.router.run(ex["prompt"], world, force_action=force)
            pred = out.get("final") or ""
            expected = None
            if kind == "script_result":
                expected = ex["verify"]["expected"].get("value")
                gold = expected
            verifier_ok = _exact(pred, expected)
            tr = self.router.last_trace or {}
            tokens = ((tr.get("generation") or {}).get("tokens")) or []
            lens = tr.get("lens")
            if tokens:
                first_p = tokens[0].get("p")
                first_h = tokens[0].get("entropy")
            op_min = operand_min_prob(tokens)
            rec["generation"] = tr.get("generation") or {
                "tokens": tokens,
                "text": pred,
                "stages": [],
            }
            rec["execute"] = tr.get("execute")
            rec["lens"] = lens
            rec["answer"] = pred
            rec["outcome"] = tr.get("outcome") or "execute"
            rec["latency_ms"] = tr.get("latency_ms") or {}
        else:
            mdl, _ad = self._model_for(route)
            if gold is None and isinstance((ex.get("verify") or {}).get("expected"), str):
                gold = ex["verify"]["expected"]
            if self.audit_trace:
                pred, tokens, lens = generate_traced(
                    mdl, ex["prompt"], self.device, max_new=16, lens=self.audit_lens
                )
            else:
                pred = _answer_text(mdl, ex["prompt"], self.device)
            if tokens:
                first_p = tokens[0].get("p")
                first_h = tokens[0].get("entropy")
            elif kind != "route_only":
                first_p, first_h = _first_token_stats(mdl, ex["prompt"], self.device)
            if kind == "route_only":
                verifier_ok = route == ex.get("target_route")
            else:
                verifier_ok = _exact(pred, gold, aliases)
            rec["generation"] = {"tokens": tokens, "text": pred, "stages": ["answer"]}
            rec["lens"] = lens
            rec["answer"] = pred
            rec["outcome"] = "answer"
        rec["verifier"] = {
            "ok": bool(verifier_ok),
            "reason": "exact match after accent fold"
            if kind != "route_only"
            else "route_only",
            "kind": kind or "route",
            "gold": gold,
        }
        rec["confidence"] = combined_confidence_for(
            None if not route_row else route_row.get("confidence"),
            None if not route_row else route_row.get("margin"),
            first_p,
            first_h,
            op_min,
        )
        rec["lens_gold"] = gold_lens_layer(lens, gold)
        rec["route_ok"] = bool(
            (route_row or {}).get("route", route)
            == ((route_row or {}).get("gold") or ex.get("target_route") or route)
        )
        rec["e2e_ok"] = bool(verifier_ok)
        return {
            "id": ex.get("id"),
            "route": route,
            "action": action,
            "pred": pred,
            "ok": bool(verifier_ok),
            "first_token_p": first_p,
            "first_token_entropy": first_h,
            "operand_min_p": op_min,
            "trace": rec,
        }


def _score_set(bank, examples, routes, route_rows=None, arm="hybrid", split="fresh", trace_path=None):
    flags = []
    details = []
    traces = []
    rows = route_rows or [None] * len(examples)
    for ex, route, row in zip(examples, routes, rows):
        det = bank.answer(ex, route, route_row=row, arm=arm, split=split)
        flags.append(int(det["ok"]))
        details.append(det)
        if det.get("trace"):
            traces.append(det["trace"])
    if trace_path is not None:
        write_jsonl(trace_path, traces)
    return flags, details


def _overlay_router(rec, row, temperature, tag):
    rec["router"] = {
        "action_probs": row.get("probs"),
        "chosen_action": _chosen_action(row["route"], row.get("family")),
        "reason": {
            "kind": row["reason"],
            "detail": row["detail"],
            "module_route": row["route"],
            "gold_route": row["gold"],
            "rule": row.get("rule"),
            "learned": {
                "route": (row.get("learned") or {}).get("route"),
                "margin": row.get("margin"),
                "probs": row.get("probs"),
            },
            "disagree": row.get("disagree"),
            "low_margin": row.get("low_margin"),
        },
        "temperature": temperature,
        "raw_logits": None,
    }
    rec["module"] = {
        "name": row["route"],
        "adapter": None
        if row["route"] in ("base", "abstain")
        else f"runs/hive-v3-expand/{'math' if row['route']=='math' else 'bio'}-selective-s0/adapter.pt",
    }
    rec["example_tag"] = tag
    rec["gold_route"] = row["gold"]
    return rec


def _example_trace(bank, ex, row, temperature, tag, seed):
    rec = empty_record(ex.get("id") or row["id"], ex["prompt"], seed=seed)
    _overlay_router(rec, row, temperature, tag)
    if row["route"] == "abstain":
        rec["answer"] = ""
        rec["outcome"] = "abstain"
        rec["verifier"] = {
            "ok": row["route"] == row["gold"],
            "reason": "abstain",
            "kind": "route",
        }
        rec["confidence"] = combine_confidence(row.get("margin"), None, None, None)
        return rec
    if _module_action(row["route"], ex.get("family")) == "execute":
        bank.router.audit_trace = True
        bank.router.audit_query_id = ex.get("id")
        bank.router.audit_seed = seed
        out = bank.router.run(ex["prompt"], None)
        tr = dict(bank.router.last_trace or rec)
        bank.router.audit_trace = False
        _overlay_router(tr, row, temperature, tag)
        expected = None
        if (ex.get("verify") or {}).get("kind") == "script_result":
            expected = ex["verify"]["expected"].get("value")
        ok = _exact(out.get("final") or "", expected)
        tr["verifier"] = {
            "ok": ok,
            "reason": "execute result",
            "kind": "script_result",
            "gold": expected,
        }
        toks = ((tr.get("generation") or {}).get("tokens")) or []
        first_p = toks[0].get("p") if toks else None
        first_h = toks[0].get("entropy") if toks else None
        tr["confidence"] = combine_confidence(
            row.get("margin"), first_p, first_h, operand_min_prob(toks)
        )
        return tr
    det = bank.answer(ex, row["route"])
    rec["generation"] = {"tokens": [], "text": det["pred"], "stages": ["answer"]}
    rec["answer"] = det["pred"]
    rec["outcome"] = "answer"
    rec["verifier"] = {
        "ok": det["ok"],
        "reason": "exact match after accent fold",
        "kind": (ex.get("verify") or {}).get("kind"),
        "gold": ex.get("target_text"),
    }
    rec["confidence"] = combine_confidence(
        row.get("margin"), det.get("first_token_p"), det.get("first_token_entropy"), None
    )
    rec["module"]["name"] = row["route"]
    return rec


def run(args):
    t0 = time.time()
    device = args.device
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    digest = file_sha256(FRESH)
    if digest != freeze["sha256"]["test.jsonl"]:
        raise SystemExit(f"fresh set hash mismatch: {digest}")

    train_rows, val_rows = load_train_val()
    math_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "math-theory" / "test.jsonl")
    bio_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "biology" / "test.jsonl")

    base_path = MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"
    model, _, _ = load_model(str(base_path), device, extend=True)
    model.eval()
    autocast = torch.bfloat16 if str(device).startswith("cuda") else None

    def feats(rows):
        return extract_features(
            model, [r["prompt"] for r in rows], device=device, autocast=autocast
        )

    print("extracting train/val frozen-base features", flush=True)
    tr_x, va_x = feats(train_rows), feats(val_rows)
    math_x, bio_x = feats(math_test), feats(bio_test)
    hidden = tr_x.size(1)
    tr_y, va_y = _labels(train_rows), _labels(val_rows)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_reports = []
    heads = {}

    for seed in range(args.seeds):
        print(f"train head seed {seed}", flush=True)
        trained = train_head(
            tr_x,
            tr_y,
            va_x,
            va_y,
            hidden_size=hidden,
            steps=args.steps,
            batch=64,
            lr=1e-2,
            seed=seed,
            device=device,
            n_domains=4,
        )
        head = trained["head"]
        heads[seed] = head
        save_head(
            out_dir / f"head-s{seed}.pt",
            head.cpu(),
            base=str(base_path),
            hidden_size=hidden,
            n_domains=4,
            seed=seed,
            extra={"routes": list(ROUTES)},
        )
        head = head.to(device)
        with torch.no_grad():
            val_logits = head(va_x.to(device)).float().cpu().tolist()
        temperature = _fit_temperature(val_logits, va_y.tolist())
        margin, val_hyb = _fit_margin(
            [r["prompt"] for r in val_rows], val_logits, va_y.tolist(), temperature
        )
        seed_reports.append(
            {
                "seed": seed,
                "best_val_acc": trained["best_val_acc"],
                "temperature": temperature,
                "margin": margin,
                "val_hybrid_acc": val_hyb,
                "head": head,
            }
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "best_val_acc": trained["best_val_acc"],
                    "temperature": temperature,
                    "margin": margin,
                    "val_hybrid_acc": val_hyb,
                }
            ),
            flush=True,
        )

    # Fresh set is scored only after val selection.
    print("scoring frozen fresh set", flush=True)
    fresh = read_jsonl(FRESH)
    train_prompts = {r["prompt"] for r in train_rows}
    val_prompts = {r["prompt"] for r in val_rows}
    leak = [r["prompt"] for r in fresh if r["prompt"] in train_prompts or r["prompt"] in val_prompts]
    if leak:
        raise SystemExit(f"fresh set overlaps train/val: {leak}")
    fresh_x = feats(fresh)

    for seed, rec in enumerate(seed_reports):
        head = rec["head"].to(device)
        with torch.no_grad():
            fresh_logits = head(fresh_x.to(device)).float().cpu().tolist()
            math_logits = head(math_x.to(device)).float().cpu().tolist()
            bio_logits = head(bio_x.to(device)).float().cpu().tolist()
        rec["fresh_logits"] = fresh_logits
        rec["math_logits"] = math_logits
        rec["bio_logits"] = bio_logits
        arms = {}
        for arm in ("rules", "learned", "hybrid"):
            routed = _route_rows(
                arm, fresh, fresh_logits, rec["temperature"], rec["margin"]
            )
            met = _metrics(routed)
            arms[arm] = {
                "metrics": {
                    k: v
                    for k, v in met.items()
                    if k not in ("correct", "conf", "ece_bins")
                },
                "ece_bins": met["ece_bins"],
                "rows": routed,
            }
        rec["arms"] = arms
        rec["fresh_rows"] = {arm: arms[arm]["rows"] for arm in arms}
        print(
            json.dumps({"seed": seed, "hybrid": arms["hybrid"]["metrics"]}, indent=2),
            flush=True,
        )

    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    graph = load_graph(MAIN / "data-gen" / "out-v2" / "graph.json")
    math_ex = [{**e, "family": "math", "target_route": "math"} for e in math_test]
    bio_ex = [{**e, "family": "biology", "target_route": "biology"} for e in bio_test]

    e2e_seeds = []
    n_e2e = min(args.e2e_seeds, args.seeds)
    for seed in range(n_e2e):
        print(f"end-to-end seed {seed}", flush=True)
        rec = seed_reports[seed]
        hybrid_fresh = rec["fresh_rows"]["hybrid"]
        math_ad = MAIN / "runs" / "hive-v3-expand" / f"math-selective-s{seed}" / "adapter.pt"
        bio_ad = MAIN / "runs" / "hive-v3-expand" / f"bio-selective-s{seed}" / "adapter.pt"
        mono_ckpt = MAIN / "runs" / "hive-v3-expand" / f"mono-s{seed}" / "ckpt" / "best.pt"
        trace_dir = out_dir / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        for row in hybrid_fresh:
            row["temperature"] = rec["temperature"]
        bank = ModuleBank(
            base_path,
            math_ad,
            bio_ad,
            graph,
            device,
            audit_trace=args.audit_trace,
            audit_lens=args.audit_lens,
            seed=seed,
        )
        hy_flags, hy_details = _score_set(
            bank,
            fresh,
            [r["route"] for r in hybrid_fresh],
            route_rows=hybrid_fresh,
            arm="hybrid",
            split="fresh",
            trace_path=trace_dir / f"fresh-hybrid-s{seed}.jsonl",
        )
        ora_rows = [
            {
                "id": ex.get("id"),
                "gold": ex.get("target_route"),
                "family": ex.get("family"),
                "prompt": ex["prompt"],
                "route": ex.get("target_route"),
                "reason": "oracle",
                "detail": "forced oracle module",
                "rule": None,
                "learned": None,
                "disagree": False,
                "margin": None,
                "confidence": 1.0,
                "probs": None,
                "temperature": rec["temperature"],
            }
            for ex in fresh
        ]
        ora_flags, _ora_details = _score_set(
            bank,
            fresh,
            [r["target_route"] for r in fresh],
            route_rows=ora_rows,
            arm="oracle",
            split="fresh",
            trace_path=trace_dir / f"fresh-oracle-s{seed}.jsonl",
        )
        scorable = [i for i, ex in enumerate(fresh) if ex.get("family") != "ood"]

        math_route = _route_rows(
            "hybrid", math_ex, rec["math_logits"], rec["temperature"], rec["margin"]
        )
        bio_route = _route_rows(
            "hybrid", bio_ex, rec["bio_logits"], rec["temperature"], rec["margin"]
        )
        for row in math_route + bio_route:
            row["temperature"] = rec["temperature"]
        v3_hy_m, _ = _score_set(
            bank,
            math_ex,
            [r["route"] for r in math_route],
            route_rows=math_route,
            arm="hybrid",
            split="v3-math",
            trace_path=trace_dir / f"v3-math-hybrid-s{seed}.jsonl",
        )
        v3_or_m, _ = _score_set(
            bank,
            math_ex,
            ["math"] * len(math_ex),
            arm="oracle",
            split="v3-math",
            trace_path=trace_dir / f"v3-math-oracle-s{seed}.jsonl",
        )
        v3_hy_b, _ = _score_set(
            bank,
            bio_ex,
            [r["route"] for r in bio_route],
            route_rows=bio_route,
            arm="hybrid",
            split="v3-bio",
            trace_path=trace_dir / f"v3-bio-hybrid-s{seed}.jsonl",
        )
        v3_or_b, _ = _score_set(
            bank,
            bio_ex,
            ["biology"] * len(bio_ex),
            arm="oracle",
            split="v3-bio",
            trace_path=trace_dir / f"v3-bio-oracle-s{seed}.jsonl",
        )

        traces = []
        if seed == 0:
            EXAMPLES.mkdir(parents=True, exist_ok=True)
            by_id = {ex["id"]: ex for ex in fresh}
            correct_row = next(
                (
                    r
                    for r in hybrid_fresh
                    if r["route"] == r["gold"] and r["gold"] == "biology"
                ),
                None,
            )
            abstain_row = next(
                (
                    r
                    for r in hybrid_fresh
                    if r["route"] == "abstain" and r["gold"] == "abstain"
                ),
                None,
            )
            used = {r["id"] for r in (correct_row, abstain_row) if r}
            mis_row = next(
                (
                    r
                    for r in hybrid_fresh
                    if r["route"] != r["gold"] and r["id"] not in used
                ),
                None,
            )
            for tag, row in (
                ("correct", correct_row),
                ("abstain", abstain_row),
                ("misroute", mis_row),
            ):
                if not row:
                    continue
                traces.append(
                    _example_trace(
                        bank, by_id[row["id"]], row, rec["temperature"], tag, seed
                    )
                )
            write_jsonl(out_dir / "example-traces.jsonl", traces)
            write_jsonl(EXAMPLES / "examples.jsonl", traces)
            for tr in traces:
                tag = tr.get("example_tag") or "example"
                write_jsonl(EXAMPLES / f"{tag}.jsonl", [tr])

        bank.close()

        print("loading monolithic", seed, flush=True)
        mono_model, _, _ = load_model(str(mono_ckpt), device, extend=True)
        mono_model.eval()
        mono_flags = []
        mono_traces = []
        for ex in fresh:
            rec_m = empty_record(ex.get("id"), ex["prompt"], seed=seed)
            rec_m["arm"] = "mono"
            rec_m["split"] = "fresh"
            rec_m["family"] = ex.get("family")
            rec_m["gold_route"] = ex.get("target_route")
            rec_m["module"] = {"name": "mono", "adapter": None}
            gold = None
            aliases = (ex.get("verify") or {}).get("aliases")
            if ex["target_route"] == "abstain":
                mono_flags.append(0)
                rec_m["answer"] = ""
                rec_m["outcome"] = "answer"
                rec_m["verifier"] = {
                    "ok": False,
                    "reason": "monolithic has no abstain route",
                    "kind": "route",
                }
                rec_m["e2e_ok"] = False
                rec_m["route_ok"] = False
                mono_traces.append(rec_m)
                continue
            pred, tokens, lens = generate_traced(
                mono_model,
                ex["prompt"],
                device,
                max_new=16,
                lens=args.audit_lens,
            )
            rec_m["generation"] = {"tokens": tokens, "text": pred, "stages": ["answer"]}
            rec_m["lens"] = lens
            rec_m["answer"] = pred
            rec_m["outcome"] = "answer"
            if ex["family"] == "arithmetic":
                gold = ex["verify"]["expected"]["value"]
                ok = _exact(pred, gold)
            elif ex["verify"]["kind"] == "answer_exact":
                gold = ex["verify"]["expected"]
                ok = _exact(pred, gold, aliases)
            else:
                ok = False
            mono_flags.append(int(ok))
            rec_m["verifier"] = {
                "ok": bool(ok),
                "reason": "exact match after accent fold",
                "kind": ex["verify"]["kind"],
                "gold": gold,
            }
            rec_m["lens_gold"] = gold_lens_layer(lens, gold)
            rec_m["e2e_ok"] = bool(ok)
            rec_m["route_ok"] = None
            if tokens:
                rec_m["confidence"] = combine_confidence(
                    None, tokens[0].get("p"), tokens[0].get("entropy"), None
                )
            mono_traces.append(rec_m)
        write_jsonl(trace_dir / f"fresh-mono-s{seed}.jsonl", mono_traces)
        v3_mono_m = []
        v3_mono_b = []
        v3_mono_m_tr = []
        v3_mono_b_tr = []
        for split, rows, flags, bucket in (
            ("v3-math", math_test, v3_mono_m, v3_mono_m_tr),
            ("v3-bio", bio_test, v3_mono_b, v3_mono_b_tr),
        ):
            for e in rows:
                pred, tokens, lens = generate_traced(
                    mono_model, e["prompt"], device, max_new=16, lens=args.audit_lens
                )
                ok = _exact(pred, e["target_text"], (e.get("verify") or {}).get("aliases"))
                flags.append(int(ok))
                rec_m = empty_record(e.get("id"), e["prompt"], seed=seed)
                rec_m["arm"] = "mono"
                rec_m["split"] = split
                rec_m["family"] = "math" if split == "v3-math" else "biology"
                rec_m["gold_route"] = rec_m["family"]
                rec_m["module"] = {"name": "mono", "adapter": None}
                rec_m["generation"] = {
                    "tokens": tokens,
                    "text": pred,
                    "stages": ["answer"],
                }
                rec_m["lens"] = lens
                rec_m["answer"] = pred
                rec_m["outcome"] = "answer"
                rec_m["verifier"] = {
                    "ok": bool(ok),
                    "reason": "exact match after accent fold",
                    "kind": "answer_exact",
                    "gold": e["target_text"],
                }
                rec_m["lens_gold"] = gold_lens_layer(lens, e["target_text"])
                rec_m["e2e_ok"] = bool(ok)
                bucket.append(rec_m)
        write_jsonl(trace_dir / f"v3-math-mono-s{seed}.jsonl", v3_mono_m_tr)
        write_jsonl(trace_dir / f"v3-bio-mono-s{seed}.jsonl", v3_mono_b_tr)
        del mono_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        conf_scores = []
        fail_labels = []
        e2e_correct = []
        for rec_r, det in zip(hybrid_fresh, hy_details):
            comb = combine_confidence(
                rec_r.get("margin"),
                det.get("first_token_p"),
                det.get("first_token_entropy"),
                det.get("operand_min_p"),
            )
            conf_scores.append(float(comb["score"]))
            fail_labels.append(0 if det["ok"] else 1)
            e2e_correct.append(int(det["ok"]))
        fail_auroc = auroc([1.0 - c for c in conf_scores], fail_labels)
        sel80 = selective_accuracy(conf_scores, e2e_correct, 0.80)
        sel50 = selective_accuracy(conf_scores, e2e_correct, 0.50)
        ece_e2e, bins_e2e = ece_bins(conf_scores, e2e_correct)

        e2e_seeds.append(
            {
                "seed": seed,
                "fresh": {
                    "hybrid_exact": sum(hy_flags) / len(hy_flags),
                    "oracle_exact": sum(ora_flags) / len(ora_flags),
                    "mono_exact": sum(mono_flags) / len(mono_flags),
                    "hybrid_exact_scorable": sum(hy_flags[i] for i in scorable)
                    / len(scorable),
                    "oracle_exact_scorable": sum(ora_flags[i] for i in scorable)
                    / len(scorable),
                    "mono_exact_scorable": sum(mono_flags[i] for i in scorable)
                    / len(scorable),
                    "hybrid_vs_oracle_ci": _paired_ci(hy_flags, ora_flags),
                    "hybrid_vs_mono_ci": _paired_ci(
                        [hy_flags[i] for i in scorable],
                        [mono_flags[i] for i in scorable],
                    ),
                    "ood_n": sum(1 for ex in fresh if ex.get("family") == "ood"),
                    "hybrid_flags": hy_flags,
                    "oracle_flags": ora_flags,
                    "mono_flags": mono_flags,
                },
                "v3": {
                    "math_hybrid": sum(v3_hy_m) / len(v3_hy_m),
                    "math_oracle": sum(v3_or_m) / len(v3_or_m),
                    "math_mono": sum(v3_mono_m) / len(v3_mono_m),
                    "bio_hybrid": sum(v3_hy_b) / len(v3_hy_b),
                    "bio_oracle": sum(v3_or_b) / len(v3_or_b),
                    "bio_mono": sum(v3_mono_b) / len(v3_mono_b),
                    "math_route_acc": sum(int(r["route"] == "math") for r in math_route)
                    / len(math_route),
                    "bio_route_acc": sum(
                        int(r["route"] == "biology") for r in bio_route
                    )
                    / len(bio_route),
                    "math_hybrid_vs_oracle_ci": _paired_ci(v3_hy_m, v3_or_m),
                    "bio_hybrid_vs_oracle_ci": _paired_ci(v3_hy_b, v3_or_b),
                    "math_hybrid_vs_mono_ci": _paired_ci(v3_hy_m, v3_mono_m),
                    "bio_hybrid_vs_mono_ci": _paired_ci(v3_hy_b, v3_mono_b),
                },
                "confidence": {
                    "fail_auroc": fail_auroc,
                    "selective_80": sel80,
                    "selective_50": sel50,
                    "ece": ece_e2e,
                    "ece_bins": bins_e2e,
                },
            }
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "fresh": {
                        k: v
                        for k, v in e2e_seeds[-1]["fresh"].items()
                        if not k.endswith("flags")
                    },
                    "v3": e2e_seeds[-1]["v3"],
                    "confidence": e2e_seeds[-1]["confidence"],
                },
                indent=2,
            ),
            flush=True,
        )

    analysis = analyze_dir(out_dir / "traces")
    (out_dir / "failure-analysis.json").write_text(
        json.dumps(analysis, indent=2), encoding="utf-8"
    )
    elapsed = time.time() - t0
    digest_after = file_sha256(FRESH)
    report = {
        "freeze": freeze,
        "fresh_sha256_before": digest,
        "fresh_sha256_after": digest_after,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_fresh": len(fresh),
        "wall_seconds": elapsed,
        "audit_trace": bool(args.audit_trace),
        "audit_lens": bool(args.audit_lens),
        "failure_analysis": analysis,
        "seeds": [
            {
                "seed": s["seed"],
                "temperature": s["temperature"],
                "margin": s["margin"],
                "val_hybrid_acc": s["val_hybrid_acc"],
                "best_val_acc": s["best_val_acc"],
                "arms": {
                    arm: {
                        "metrics": s["arms"][arm]["metrics"],
                        "ece_bins": s["arms"][arm]["ece_bins"],
                    }
                    for arm in s["arms"]
                },
            }
            for s in seed_reports
        ],
        "mean_hybrid": {
            "accuracy": _mean([s["arms"]["hybrid"]["metrics"]["accuracy"] for s in seed_reports]),
            "adapter_false_rate": _mean(
                [s["arms"]["hybrid"]["metrics"]["adapter_false_rate"] for s in seed_reports]
            ),
            "in_domain_accuracy": _mean(
                [s["arms"]["hybrid"]["metrics"]["in_domain_accuracy"] for s in seed_reports]
            ),
            "ece": _mean([s["arms"]["hybrid"]["metrics"]["ece"] for s in seed_reports]),
            "disagree_auroc": _mean(
                [s["arms"]["hybrid"]["metrics"]["disagree_auroc"] for s in seed_reports]
            ),
        },
        "mean_arms": {
            arm: {
                "accuracy": _mean([s["arms"][arm]["metrics"]["accuracy"] for s in seed_reports]),
                "adapter_false_rate": _mean(
                    [s["arms"][arm]["metrics"]["adapter_false_rate"] for s in seed_reports]
                ),
                "in_domain_accuracy": _mean(
                    [s["arms"][arm]["metrics"]["in_domain_accuracy"] for s in seed_reports]
                ),
                "ece": _mean([s["arms"][arm]["metrics"]["ece"] for s in seed_reports]),
                "disagree_auroc": _mean(
                    [s["arms"][arm]["metrics"]["disagree_auroc"] for s in seed_reports]
                ),
            }
            for arm in ("rules", "learned", "hybrid")
        },
        "e2e_seeds": [
            {
                "seed": e["seed"],
                "fresh": {k: v for k, v in e["fresh"].items() if not k.endswith("flags")},
                "v3": e["v3"],
                "confidence": e["confidence"],
            }
            for e in e2e_seeds
        ],
        "mean_e2e": {
            "fresh_hybrid": _mean([e["fresh"]["hybrid_exact"] for e in e2e_seeds]),
            "fresh_oracle": _mean([e["fresh"]["oracle_exact"] for e in e2e_seeds]),
            "fresh_mono": _mean([e["fresh"]["mono_exact"] for e in e2e_seeds]),
            "v3_math_hybrid": _mean([e["v3"]["math_hybrid"] for e in e2e_seeds]),
            "v3_math_oracle": _mean([e["v3"]["math_oracle"] for e in e2e_seeds]),
            "v3_math_mono": _mean([e["v3"]["math_mono"] for e in e2e_seeds]),
            "v3_bio_hybrid": _mean([e["v3"]["bio_hybrid"] for e in e2e_seeds]),
            "v3_bio_oracle": _mean([e["v3"]["bio_oracle"] for e in e2e_seeds]),
            "v3_bio_mono": _mean([e["v3"]["bio_mono"] for e in e2e_seeds]),
            "fail_auroc": _mean([e["confidence"]["fail_auroc"] for e in e2e_seeds]),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "fresh-hybrid-s0.json").write_text(
        json.dumps(seed_reports[0]["fresh_rows"]["hybrid"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    val = validate_jsonl(out_dir / "example-traces.jsonl")
    print("example traces", val, flush=True)
    print(
        json.dumps(
            {
                "wall_seconds": elapsed,
                "mean_hybrid": report["mean_hybrid"],
                "mean_e2e": report["mean_e2e"],
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--e2e-seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "runs" / "hive-hybrid-router"))
    ap.add_argument("--audit-trace", action="store_true", default=True)
    ap.add_argument("--no-audit-trace", action="store_false", dest="audit_trace")
    ap.add_argument("--audit-lens", action="store_true", default=True)
    ap.add_argument("--no-audit-lens", action="store_false", dest="audit_lens")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
