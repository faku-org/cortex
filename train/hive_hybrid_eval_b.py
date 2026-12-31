"""P2b iteration of the hybrid Hive router.

Arms (each change isolated):
- p2_hybrid: P2 hybrid policy (disagreement drops to base/abstain)
- policy: high-confidence cue rule wins; learned head only tie-breaks
- policy_arith: policy plus arithmetic items forced to execute (QuickJS)
- policy_arith_calib: policy_arith plus temperature-scaled combined
  confidence fit on val (router margin dropped if it adds nothing on val)

Primary set: the new frozen route-b set (hashed, never used for selection).
Secondary: the P2 fresh set, already inspected, reported only.
Final evals run with audit traces and logit lens. Traces stay under runs/.
Does not use the H1 CONTRACT_DOMAINS template guard.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from actions import load_model
from audit_trace import empty_record, validate_jsonl, write_jsonl
from domain_router import extract_features, save_head, train_head
from hive_hybrid_analyze import summarize_records
from hive_hybrid_data import load_train_val, read_jsonl
from hive_hybrid_eval import (
    MAIN,
    ROOT,
    ModuleBank,
    _exact,
    _fit_margin,
    _fit_temperature,
    _indomain_acc,
    _labels,
    _mean,
    _metrics,
    _paired_ci,
    _score_set,
    file_sha256,
    generate_traced,
    gold_lens_layer,
)
from hybrid_router import (
    ROUTES,
    auroc,
    combine_confidence,
    ece_bins,
    hybrid_decision,
    policy_decision,
    rule_route,
    selective_accuracy,
)

ROUTE_B = ROOT / "data-gen" / "hive-hybrid-route-b" / "test.jsonl"
FREEZE_B = ROOT / "data-gen" / "hive-hybrid-route-b" / "freeze.json"
FRESH_P2 = ROOT / "data-gen" / "hive-hybrid-route" / "test.jsonl"
ARMS = ("p2_hybrid", "policy", "policy_arith", "policy_arith_calib")


def _route_rows_b(arm, rows, logits, temperature, margin):
    out = []
    for rec, lg in zip(rows, logits):
        prompt = rec["prompt"]
        if arm == "p2_hybrid":
            decision = hybrid_decision(prompt, lg, temperature, margin)
        else:
            decision = policy_decision(prompt, lg, temperature)
        out.append(
            {
                "id": rec.get("id"),
                "gold": rec.get("target_route") or rec.get("route"),
                "family": rec.get("family"),
                "prompt": prompt,
                **decision,
            }
        )
    return out


def _conf_stats(rows, details, use_margin, temperature):
    scores, correct = [], []
    for row, det in zip(rows, details):
        comb = combine_confidence(
            row.get("margin"),
            det.get("first_token_p"),
            det.get("first_token_entropy"),
            det.get("operand_min_p"),
            use_margin=use_margin,
            temperature=temperature,
        )
        scores.append(float(comb["score"]))
        correct.append(int(det["ok"]))
    fail_auroc = auroc([1.0 - c for c in scores], [1 - c for c in correct])
    ece, bins = ece_bins(scores, correct)
    return {
        "fail_auroc": fail_auroc,
        "ece": ece,
        "ece_bins": bins,
        "selective_80": selective_accuracy(scores, correct, 0.80),
        "selective_50": selective_accuracy(scores, correct, 0.50),
        "use_margin": bool(use_margin),
        "temperature": temperature,
    }


def _fit_confidence(rows, details):
    """Fit temperature and margin use on val E2E details only."""
    fails = [1 - int(d["ok"]) for d in details]

    def fail_au(use_margin):
        scores = []
        for row, det in zip(rows, details):
            comb = combine_confidence(
                row.get("margin"),
                det.get("first_token_p"),
                det.get("first_token_entropy"),
                det.get("operand_min_p"),
                use_margin=use_margin,
                temperature=1.0,
            )
            scores.append(float(comb["score"]))
        return auroc([1.0 - s for s in scores], fails)

    au_with = fail_au(True)
    au_without = fail_au(False)
    use_margin = True
    if au_without is not None and au_with is not None and au_without >= au_with:
        use_margin = False
    best_t, best_ece = 1.0, None
    correct = [int(d["ok"]) for d in details]
    for t in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        scores = []
        for row, det in zip(rows, details):
            comb = combine_confidence(
                row.get("margin"),
                det.get("first_token_p"),
                det.get("first_token_entropy"),
                det.get("operand_min_p"),
                use_margin=use_margin,
                temperature=t,
            )
            scores.append(float(comb["score"]))
        ece, _bins = ece_bins(scores, correct)
        if ece is not None and (best_ece is None or ece < best_ece):
            best_ece, best_t = ece, t
    return {
        "use_margin": use_margin,
        "temperature": best_t,
        "val_fail_auroc_with_margin": au_with,
        "val_fail_auroc_without_margin": au_without,
        "val_ece": best_ece,
    }


def run(args):
    t0 = time.time()
    device = args.device
    freeze_b = json.loads(FREEZE_B.read_text(encoding="utf-8"))
    digest_b = file_sha256(ROUTE_B)
    if digest_b != freeze_b["sha256"]["test.jsonl"]:
        raise SystemExit(f"route-b hash mismatch: {digest_b}")

    train_rows, val_rows = load_train_val()
    math_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "math-theory" / "test.jsonl")
    bio_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "biology" / "test.jsonl")
    math_val = read_jsonl(ROOT / "data-gen" / "hive-v3" / "math-theory" / "val.jsonl")
    bio_val = read_jsonl(ROOT / "data-gen" / "hive-v3" / "biology" / "val.jsonl")[:105]
    calib_ex = [{**e, "family": "math", "target_route": "math"} for e in math_val] + [
        {**e, "family": "biology", "target_route": "biology"} for e in bio_val
    ]

    base_path = MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"
    model, _, _ = load_model(str(base_path), device, extend=True)
    model.eval()
    autocast = torch.bfloat16 if str(device).startswith("cuda") else None

    def feats(rows):
        return extract_features(
            model, [r["prompt"] for r in rows], device=device, autocast=autocast
        )

    print("extracting train/val/set features", flush=True)
    tr_x, va_x = feats(train_rows), feats(val_rows)
    route_b = read_jsonl(ROUTE_B)
    p2_fresh = read_jsonl(FRESH_P2)
    if args.smoke:
        route_b = route_b[:20]
        p2_fresh = p2_fresh[:20]
    pool = {r["prompt"] for r in train_rows + val_rows}
    leak = [r["prompt"] for r in route_b if r["prompt"] in pool]
    if leak:
        raise SystemExit(f"route-b overlaps train/val: {leak}")
    leak_p2 = [
        r["prompt"] for r in route_b if r["prompt"] in {r["prompt"] for r in p2_fresh}
    ]
    if leak_p2:
        raise SystemExit(f"route-b overlaps P2 fresh set: {leak_p2}")
    rb_x, p2_x = feats(route_b), feats(p2_fresh)
    math_x, bio_x = feats(math_test), feats(bio_test)
    calib_x = feats(calib_ex)
    hidden = tr_x.size(1)
    tr_y, va_y = _labels(train_rows), _labels(val_rows)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = ROOT / "docs" / "hive-hybrid-b-examples"
    seed_reports = []
    heads = {}

    seed_list = [args.only_seed] if args.only_seed >= 0 else list(range(args.seeds))
    for seed in seed_list:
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
            json.dumps({"seed": seed, "temperature": temperature, "margin": margin}),
            flush=True,
        )

    for seed, rec in enumerate(seed_reports):
        head = rec["head"].to(device)
        with torch.no_grad():
            rb_logits = head(rb_x.to(device)).float().cpu().tolist()
            p2_logits = head(p2_x.to(device)).float().cpu().tolist()
            math_logits = head(math_x.to(device)).float().cpu().tolist()
            bio_logits = head(bio_x.to(device)).float().cpu().tolist()
            calib_logits = head(calib_x.to(device)).float().cpu().tolist()
        rec.update(
            {
                "rb_logits": rb_logits,
                "p2_logits": p2_logits,
                "math_logits": math_logits,
                "bio_logits": bio_logits,
                "calib_logits": calib_logits,
            }
        )
        for key, rows, logits in (
            ("rb", route_b, rb_logits),
            ("p2", p2_fresh, p2_logits),
        ):
            routed = {}
            for arm in ARMS:
                r = _route_rows_b(arm, rows, logits, rec["temperature"], rec["margin"])
                for row in r:
                    row["temperature"] = rec["temperature"]
                met = _metrics(r)
                routed[arm] = {
                    "metrics": {
                        k: v
                        for k, v in met.items()
                        if k not in ("correct", "conf", "ece_bins")
                    },
                    "ece_bins": met["ece_bins"],
                    "rows": r,
                }
            rec[f"{key}_arms"] = routed
        print(
            json.dumps(
                {
                    "seed": seed,
                    "rb_policy_arith_calib": rec["rb_arms"]["policy_arith_calib"][
                        "metrics"
                    ],
                }
            ),
            flush=True,
        )

    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    graph_path = MAIN / "data-gen" / "out-v2" / "graph.json"
    from sft_format import load_graph

    graph = load_graph(graph_path)
    math_ex = [{**e, "family": "math", "target_route": "math"} for e in math_test]
    bio_ex = [{**e, "family": "biology", "target_route": "biology"} for e in bio_test]
    if args.smoke:
        math_ex, bio_ex, calib_ex = math_ex[:10], bio_ex[:10], calib_ex[:20]

    e2e_seeds = []
    all_records = {arm: [] for arm in (*ARMS, "oracle", "mono")}
    n_e2e = min(args.e2e_seeds, args.seeds)
    for rec in seed_reports[:n_e2e]:
        seed = rec["seed"]
        print(f"end-to-end seed {seed}", flush=True)
        math_ad = (
            MAIN / "runs" / "hive-v3-expand" / f"math-selective-s{seed}" / "adapter.pt"
        )
        bio_ad = (
            MAIN / "runs" / "hive-v3-expand" / f"bio-selective-s{seed}" / "adapter.pt"
        )
        mono_ckpt = (
            MAIN / "runs" / "hive-v3-expand" / f"mono-s{seed}" / "ckpt" / "best.pt"
        )
        bank = ModuleBank(
            base_path,
            math_ad,
            bio_ad,
            graph,
            device,
            audit_trace=args.audit_trace,
            audit_lens=args.audit_lens,
            seed=seed,
            copy_constraint=args.copy_constraint,
        )

        # Confidence calibration fit on val only (no trace, cheap first-token stats).
        calib_rows = _route_rows_b(
            "policy",
            calib_ex,
            rec["calib_logits"][: len(calib_ex)],
            rec["temperature"],
            rec["margin"],
        )
        calib_details = []
        for ex, row in zip(calib_ex, calib_rows):
            det = bank.answer(
                ex, row["route"], route_row=row, arm="calibfit", split="val"
            )
            calib_details.append(det)
        calib = _fit_confidence(calib_rows, calib_details)
        rec["calib"] = calib
        print(json.dumps({"seed": seed, "calib": calib}), flush=True)

        seed_e2e = {}
        details_by_arm = {}
        for arm in ("p2_hybrid", "policy", "policy_arith"):
            bank.force_execute = arm == "policy_arith"
            rows = rec["rb_arms"][arm]["rows"]
            flags, details = _score_set(
                bank,
                route_b,
                [r["route"] for r in rows],
                route_rows=rows,
                arm=arm,
                split="routeb",
                trace_path=trace_dir / f"routeb-{arm}-s{seed}.jsonl",
            )
            details_by_arm[arm] = details
            all_records[arm].extend(d["trace"] for d in details)
            seed_e2e[arm] = {
                "exact": sum(flags) / len(flags),
                "flags": flags,
                "family": _family_flags(route_b, flags),
            }
        # Calibrated confidence is a post-hoc rescoring of policy_arith details.
        rows_full = rec["rb_arms"]["policy_arith"]["rows"]
        conf = _conf_stats(
            rows_full,
            details_by_arm["policy_arith"],
            calib["use_margin"],
            calib["temperature"],
        )
        conf_raw = _conf_stats(rows_full, details_by_arm["policy_arith"], True, 1.0)
        seed_e2e["policy_arith_calib"] = {
            "exact": seed_e2e["policy_arith"]["exact"],
            "confidence": conf,
            "confidence_raw_p2combo": conf_raw,
        }
        all_records["policy_arith_calib"].extend(
            d["trace"] for d in details_by_arm["policy_arith"]
        )

        bank.force_execute = False
        ora_flags, ora_details = _score_set(
            bank,
            route_b,
            [r["target_route"] for r in route_b],
            arm="oracle",
            split="routeb",
            trace_path=trace_dir / f"routeb-oracle-s{seed}.jsonl",
        )
        all_records["oracle"].extend(d["trace"] for d in ora_details)
        seed_e2e["oracle"] = {
            "exact": sum(ora_flags) / len(ora_flags),
            "flags": ora_flags,
        }

        # V3 tests: full arm and oracle end-to-end.
        bank.force_execute = True
        v3 = {}
        for name, exs, logits in (
            ("math", math_ex, rec["math_logits"][: len(math_ex)]),
            ("bio", bio_ex, rec["bio_logits"][: len(bio_ex)]),
        ):
            rows = _route_rows_b(
                "policy", exs, logits, rec["temperature"], rec["margin"]
            )
            for row in rows:
                row["temperature"] = rec["temperature"]
            hy, _ = _score_set(
                bank,
                exs,
                [r["route"] for r in rows],
                route_rows=rows,
                arm="policy_arith",
                split=f"v3-{name}",
                trace_path=trace_dir / f"v3-{name}-policyarith-s{seed}.jsonl",
            )
            ora, _ = _score_set(
                bank,
                exs,
                [r["target_route"] for r in exs],
                arm="oracle",
                split=f"v3-{name}",
                trace_path=trace_dir / f"v3-{name}-oracle-s{seed}.jsonl",
            )
            v3[name] = {
                "full_exact": sum(hy) / len(hy),
                "oracle_exact": sum(ora) / len(ora),
                "route_acc": sum(int(r["route"] == r["gold"]) for r in rows)
                / len(rows),
                "full_vs_oracle_ci": _paired_ci(hy, ora),
            }
        bank.force_execute = False
        bank.close()

        # Monolithic on route-b (text answer only, same scoring as P2).
        print("loading monolithic", seed, flush=True)
        mono_model, _, _ = load_model(str(mono_ckpt), device, extend=True)
        mono_model.eval()
        mono_flags, mono_traces = [], []
        v3_mono = {}
        for ex in route_b:
            rec_m = empty_record(ex.get("id"), ex["prompt"], seed=seed)
            rec_m["arm"], rec_m["split"] = "mono", "routeb"
            rec_m["family"], rec_m["gold_route"] = (
                ex.get("family"),
                ex.get("target_route"),
            )
            rec_m["module"] = {"name": "mono", "adapter": None}
            if ex["target_route"] == "abstain":
                mono_flags.append(0)
                rec_m["answer"], rec_m["outcome"] = "", "answer"
                rec_m["verifier"] = {
                    "ok": False,
                    "reason": "monolithic has no abstain route",
                    "kind": "route",
                }
                rec_m["e2e_ok"] = rec_m["route_ok"] = False
                mono_traces.append(rec_m)
                continue
            pred, tokens, lens = generate_traced(
                mono_model, ex["prompt"], device, max_new=16, lens=args.audit_lens
            )
            rec_m["generation"] = {"tokens": tokens, "text": pred, "stages": ["answer"]}
            rec_m["lens"], rec_m["answer"], rec_m["outcome"] = lens, pred, "answer"
            gold, aliases = None, (ex.get("verify") or {}).get("aliases")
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
        write_jsonl(trace_dir / f"routeb-mono-s{seed}.jsonl", mono_traces)
        all_records["mono"].extend(mono_traces)
        seed_e2e["mono"] = {
            "exact": sum(mono_flags) / len(mono_flags),
            "flags": mono_flags,
        }
        seed_e2e["full_vs_mono_ci"] = _paired_ci(
            seed_e2e["policy_arith"]["flags"], mono_flags
        )
        seed_e2e["full_vs_oracle_ci"] = _paired_ci(
            seed_e2e["policy_arith"]["flags"], ora_flags
        )
        seed_e2e["p2_vs_policy_ci"] = _paired_ci(
            seed_e2e["policy"]["flags"], seed_e2e["p2_hybrid"]["flags"]
        )
        seed_e2e["policy_vs_policyarith_ci"] = _paired_ci(
            seed_e2e["policy_arith"]["flags"], seed_e2e["policy"]["flags"]
        )

        for name, exs in (("math", math_ex), ("bio", bio_ex)):
            flags = []
            for e in exs:
                pred, tokens, lens = generate_traced(
                    mono_model, e["prompt"], device, max_new=16, lens=args.audit_lens
                )
                ok = _exact(
                    pred, e["target_text"], (e.get("verify") or {}).get("aliases")
                )
                flags.append(int(ok))
                rec_m = empty_record(e.get("id"), e["prompt"], seed=seed)
                rec_m["arm"], rec_m["split"] = "mono", f"v3-{name}"
                rec_m["family"] = name
                rec_m["gold_route"] = name
                rec_m["module"] = {"name": "mono", "adapter": None}
                rec_m["generation"] = {
                    "tokens": tokens,
                    "text": pred,
                    "stages": ["answer"],
                }
                rec_m["lens"], rec_m["answer"], rec_m["outcome"] = lens, pred, "answer"
                rec_m["verifier"] = {
                    "ok": bool(ok),
                    "reason": "exact match after accent fold",
                    "kind": "answer_exact",
                    "gold": e["target_text"],
                }
                rec_m["lens_gold"] = gold_lens_layer(lens, e["target_text"])
                rec_m["e2e_ok"] = bool(ok)
                all_records["mono"].append(rec_m)
            v3[name]["mono_exact"] = sum(flags) / len(flags) if flags else None
        del mono_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        # Three example traces for the full arm (seed 0 only).
        if seed == 0 and not args.smoke:
            _write_examples(out_dir, examples_dir, details_by_arm["policy_arith"])

        seed_e2e["v3"] = v3
        e2e_seeds.append(
            {
                "seed": seed,
                "calib": calib,
                "arms": {k: v for k, v in seed_e2e.items() if k != "v3"},
                "v3": v3,
            }
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "e2e": {
                        a: seed_e2e[a]["exact"]
                        for a in (
                            "p2_hybrid",
                            "policy",
                            "policy_arith",
                            "oracle",
                            "mono",
                        )
                    },
                    "v3": v3,
                },
                indent=2,
            ),
            flush=True,
        )

    analysis = {arm: summarize_records(rows) for arm, rows in all_records.items()}
    # Routing vs knowledge split for the full arm vs oracle (route-b only).
    analysis["routing_vs_knowledge"] = _routing_vs_knowledge(all_records)

    digest_after = file_sha256(ROUTE_B)
    report = {
        "freeze_b": freeze_b,
        "route_b_sha256_before": digest_b,
        "route_b_sha256_after": digest_after,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_route_b": len(route_b),
        "n_p2_fresh_secondary": len(p2_fresh),
        "wall_seconds": time.time() - t0,
        "audit_trace": bool(args.audit_trace),
        "audit_lens": bool(args.audit_lens),
        "seeds": [
            {
                "seed": s["seed"],
                "temperature": s["temperature"],
                "margin": s["margin"],
                "val_hybrid_acc": s["val_hybrid_acc"],
                "best_val_acc": s["best_val_acc"],
                "calib": s.get("calib"),
                "route_b": {
                    a: {
                        "metrics": s["rb_arms"][a]["metrics"],
                        "ece_bins": s["rb_arms"][a]["ece_bins"],
                    }
                    for a in ARMS
                },
                "route_b_in_domain": {
                    a: _indomain_acc(s["rb_arms"][a]["rows"]) for a in ARMS
                },
                "p2_secondary": {
                    a: {"metrics": s["p2_arms"][a]["metrics"]} for a in ARMS
                },
            }
            for s in seed_reports
        ],
        "mean_route_b": {
            a: {
                "accuracy": _mean(
                    [s["rb_arms"][a]["metrics"]["accuracy"] for s in seed_reports]
                ),
                "adapter_false_rate": _mean(
                    [
                        s["rb_arms"][a]["metrics"]["adapter_false_rate"]
                        for s in seed_reports
                    ]
                ),
                "in_domain_accuracy": _mean(
                    [_indomain_acc(s["rb_arms"][a]["rows"]) for s in seed_reports]
                ),
                "ece": _mean([s["rb_arms"][a]["metrics"]["ece"] for s in seed_reports]),
                "disagree_auroc": _mean(
                    [s["rb_arms"][a]["metrics"]["disagree_auroc"] for s in seed_reports]
                ),
            }
            for a in ARMS
        },
        "mean_p2_secondary": {
            a: {
                "accuracy": _mean(
                    [s["p2_arms"][a]["metrics"]["accuracy"] for s in seed_reports]
                ),
                "in_domain_accuracy": _mean(
                    [_indomain_acc(s["p2_arms"][a]["rows"]) for s in seed_reports]
                ),
            }
            for a in ARMS
        },
        "e2e_seeds": [
            {
                "seed": e["seed"],
                "calib": e["calib"],
                "arms": {
                    a: {
                        k: v for k, v in e["arms"][a].items() if not k.endswith("flags")
                    }
                    for a in (*ARMS, "oracle", "mono")
                },
                "full_vs_oracle_ci": e["arms"].get("full_vs_oracle_ci"),
                "full_vs_mono_ci": e["arms"].get("full_vs_mono_ci"),
                "v3": e["v3"],
            }
            for e in e2e_seeds
        ],
        "mean_e2e_route_b": {
            a: _mean([e["arms"][a]["exact"] for e in e2e_seeds])
            for a in ("p2_hybrid", "policy", "policy_arith", "oracle", "mono")
        },
        "failure_analysis": analysis,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "failure-analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ex_path = out_dir / "example-traces.jsonl"
    if ex_path.exists():
        print("example traces", validate_jsonl(ex_path), flush=True)
    print(
        json.dumps(
            {
                "wall_seconds": report["wall_seconds"],
                "mean_route_b": report["mean_route_b"],
                "mean_e2e_route_b": report["mean_e2e_route_b"],
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir}")


def _family_flags(rows, flags):
    by = {}
    for r, f in zip(rows, flags):
        fam = r.get("family") or "unknown"
        by.setdefault(fam, [0, 0])
        by[fam][1] += 1
        by[fam][0] += int(f)
    return {k: {"n": n, "acc": c / n} for k, (c, n) in by.items()}


def _routing_vs_knowledge(records_by_arm):
    full = [
        r for r in records_by_arm.get("policy_arith", []) if r.get("split") == "routeb"
    ]
    oracle = [r for r in records_by_arm.get("oracle", []) if r.get("split") == "routeb"]
    route_wrong = [r for r in full if r.get("route_ok") is False]
    oracle_wrong = [r for r in oracle if not r.get("e2e_ok")]
    never = 0
    seen = 0
    for r in oracle_wrong:
        info = r.get("lens_gold") or {}
        if info.get("never") or info.get("first_layer") is None:
            never += 1
        else:
            seen += 1
    correct_route_wrong = [
        r for r in full if r.get("route_ok") is True and not r.get("e2e_ok")
    ]
    return {
        "full_n": len(full),
        "full_route_wrong": len(route_wrong),
        "full_correct_route_wrong_answer": len(correct_route_wrong),
        "oracle_wrong": len(oracle_wrong),
        "oracle_wrong_gold_never_top5": never,
        "oracle_wrong_gold_seen_top5": seen,
    }


def _write_examples(out_dir, examples_dir, details):
    traces_in = [d["trace"] for d in details]
    picks = {
        "correct": next((r for r in traces_in if r.get("e2e_ok") and r.get("gold_route") in ("math", "biology")), None),
        "abstain": next((r for r in traces_in if r.get("outcome") == "abstain" and r.get("gold_route") == "abstain"), None),
        "misroute": next((r for r in traces_in if r.get("route_ok") is False), None),
    }
    traces = []
    for tag, tr in picks.items():
        if not tr:
            continue
        tr = dict(tr)
        tr["example_tag"] = tag
        traces.append(tr)
    write_jsonl(out_dir / "example-traces.jsonl", traces)
    examples_dir.mkdir(parents=True, exist_ok=True)
    for tr in traces:
        write_jsonl(examples_dir / f"{tr['example_tag']}.jsonl", [tr])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only-seed", type=int, default=-1)
    ap.add_argument("--e2e-seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "runs" / "hive-hybrid-router-b"))
    ap.add_argument("--audit-trace", action="store_true", default=True)
    ap.add_argument("--no-audit-trace", action="store_false", dest="audit_trace")
    ap.add_argument("--audit-lens", action="store_true", default=True)
    ap.add_argument("--no-audit-lens", action="store_false", dest="audit_lens")
    ap.add_argument("--copy-constraint", action="store_true")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
