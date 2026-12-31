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

from actions import load_model
from adapter import apply_adapter
from audit_trace import empty_record, token_stats, validate_jsonl, write_jsonl
from domain_router import extract_features, save_head, train_head
from hive_h1_eval import ANSWER_ID, generate_answer
from hive_hybrid_data import load_train_val, read_jsonl
from hybrid_router import (
    ROUTE_IDS,
    ROUTES,
    auroc,
    combine_confidence,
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
    def __init__(self, base_path, math_ad, bio_ad, graph, device):
        self.base_path = base_path
        self.math_ad = math_ad
        self.bio_ad = bio_ad
        self.graph = graph
        self.device = device
        self.math_model = _load_adapter_model(base_path, math_ad, device)
        self.bio_model = _load_adapter_model(base_path, bio_ad, device)
        self.base_model, _, _ = load_model(str(base_path), device, extend=True)
        self.base_model.eval()
        self.router = Router(
            self.base_model, graph=graph, device=device, grammar=True, kv_cache=True
        )

    def close(self):
        del self.math_model, self.bio_model, self.base_model, self.router
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def answer(self, ex, route, trace=False):
        family = ex.get("family")
        gold = ex.get("target_text")
        aliases = (ex.get("verify") or {}).get("aliases")
        kind = (ex.get("verify") or {}).get("kind")
        pred = ""
        first_p = None
        first_h = None
        op_min = None
        verifier_ok = False
        action = _module_action(route, family)
        if route == "abstain":
            pred = ""
            verifier_ok = ex.get("target_route") == "abstain" or ex.get(
                "target_action"
            ) == "abstain"
        elif action == "execute":
            world = None
            if kind == "script_result":
                world = (ex.get("verify") or {}).get("expected", {}).get("world")
            self.router.audit_trace = True
            self.router.audit_query_id = ex.get("id")
            out = self.router.run(ex["prompt"], world)
            pred = out.get("final") or ""
            expected = None
            if kind == "script_result":
                expected = ex["verify"]["expected"].get("value")
            verifier_ok = _exact(pred, expected)
            tr = self.router.last_trace or {}
            toks = ((tr.get("generation") or {}).get("tokens")) or []
            if toks:
                first_p = toks[0].get("p")
                first_h = toks[0].get("entropy")
            op_min = operand_min_prob(toks)
            self.router.audit_trace = False
        elif kind == "route_only":
            pred = route
            verifier_ok = route == ex.get("target_route")
            mdl = (
                self.math_model
                if route == "math"
                else self.bio_model
                if route == "biology"
                else self.base_model
            )
            first_p, first_h = _first_token_stats(mdl, ex["prompt"], self.device)
        else:
            mdl = (
                self.math_model
                if route == "math"
                else self.bio_model
                if route == "biology"
                else self.base_model
            )
            if gold is None and isinstance((ex.get("verify") or {}).get("expected"), str):
                gold = ex["verify"]["expected"]
            pred = _answer_text(mdl, ex["prompt"], self.device)
            first_p, first_h = _first_token_stats(mdl, ex["prompt"], self.device)
            verifier_ok = _exact(pred, gold, aliases)
        return {
            "id": ex.get("id"),
            "route": route,
            "action": action,
            "pred": pred,
            "ok": bool(verifier_ok),
            "first_token_p": first_p,
            "first_token_entropy": first_h,
            "operand_min_p": op_min,
            "trace": trace,
        }


def _score_set(bank, examples, routes):
    flags = []
    details = []
    for ex, route in zip(examples, routes):
        det = bank.answer(ex, route)
        flags.append(int(det["ok"]))
        details.append(det)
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
        bank = ModuleBank(base_path, math_ad, bio_ad, graph, device)
        hy_flags, hy_details = _score_set(
            bank, fresh, [r["route"] for r in hybrid_fresh]
        )
        ora_flags, _ora_details = _score_set(
            bank, fresh, [r["target_route"] for r in fresh]
        )
        scorable = [i for i, ex in enumerate(fresh) if ex.get("family") != "ood"]

        math_route = _route_rows(
            "hybrid", math_ex, rec["math_logits"], rec["temperature"], rec["margin"]
        )
        bio_route = _route_rows(
            "hybrid", bio_ex, rec["bio_logits"], rec["temperature"], rec["margin"]
        )
        v3_hy_m, _ = _score_set(bank, math_ex, [r["route"] for r in math_route])
        v3_or_m, _ = _score_set(bank, math_ex, ["math"] * len(math_ex))
        v3_hy_b, _ = _score_set(bank, bio_ex, [r["route"] for r in bio_route])
        v3_or_b, _ = _score_set(bank, bio_ex, ["biology"] * len(bio_ex))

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
        for ex in fresh:
            if ex["target_route"] == "abstain":
                mono_flags.append(0)
                continue
            if ex["family"] == "arithmetic":
                pred = _answer_text(mono_model, ex["prompt"], device)
                gold = ex["verify"]["expected"]["value"]
                mono_flags.append(int(_exact(pred, gold)))
            elif ex["verify"]["kind"] == "answer_exact":
                pred = _answer_text(mono_model, ex["prompt"], device)
                mono_flags.append(
                    int(_exact(pred, ex["verify"]["expected"]))
                )
            elif ex["verify"]["kind"] == "route_only":
                _answer_text(mono_model, ex["prompt"], device)
                mono_flags.append(0)
            else:
                pred = _answer_text(mono_model, ex["prompt"], device)
                mono_flags.append(0)
        v3_mono_m = [
            int(_exact(_answer_text(mono_model, e["prompt"], device), e["target_text"]))
            for e in math_test
        ]
        v3_mono_b = [
            int(_exact(_answer_text(mono_model, e["prompt"], device), e["target_text"]))
            for e in bio_test
        ]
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
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
