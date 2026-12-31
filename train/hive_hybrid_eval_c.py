"""P2c iteration of the hybrid Hive router.

Arms:
- p2b_full: P2b rule-wins policy, no OOD guard, P2 combined confidence.
- guard: p2b_full plus a calibrated OOD guard for no-rule items and the
  tokenless-confidence fix (abstain items score from the router, not 0).
- guard_arith: guard plus the arithmetic fix on the model path (copy
  constraint wired into the eval Router).

A deterministic arithmetic parser baseline is scored separately and labeled
as such; it never counts as model accuracy. Primary set is the frozen
route-b set; the P2 fresh set is secondary reporting only. Final evals run
with trace and logit lens. Traces stay under runs/. No H1 template guard.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from actions import load_model
from audit_trace import validate_jsonl, write_jsonl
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
    probe_sandbox,
)
from hybrid_router import (
    ROUTES,
    auroc,
    combine_confidence,
    combined_confidence_for,
    ece_bins,
    fit_ood_threshold,
    guard_decision,
    policy_decision,
    rule_route,
    selective_accuracy,
)
from runtime import exec_script
from sft_format import load_graph

ROUTE_B = ROOT / "data-gen" / "hive-hybrid-route-b" / "test.jsonl"
FREEZE_B = ROOT / "data-gen" / "hive-hybrid-route-b" / "freeze.json"
FRESH_P2 = ROOT / "data-gen" / "hive-hybrid-route" / "test.jsonl"
ARMS = ("p2b_full", "guard", "guard_arith")

# Extra OOD negatives for the guard threshold fit only. Independent of both
# test sets; checked against them at runtime.
OOD_VAL = [
    "¿Cual es el rio mas largo de Sudamerica?",
    "¿Quien escribio Don Quijote?",
    "¿Cuantos dias tiene el ano?",
    "¿De que color es el cielo despejado?",
    "¿Cuantos continentes hay en el planeta?",
    "¿Como se dice hola en ingles?",
    "¿Que temperatura hace hoy en Montevideo?",
    "¿Que animal es el simbolo de Australia?",
    "¿Cual es el mes mas corto del ano?",
    "¿Cual es la moneda de Japon?",
    "Recomenda una pelicula para ver esta noche.",
    "¿Como llego al aeropuerto?",
    "¿Que hora es en Tokio ahora?",
    "Conta un chiste corto.",
    "¿Cual es el idioma que se habla en Brasil?",
    "Traduce gracias al frances.",
    "¿Donde queda la Torre Eiffel?",
    "¿Que libro recomendas para un nino?",
    "Hablame del clima de manana.",
    "¿Cual es la velocidad de la luz?",
]


def _route_rows_c(arm, rows, logits, temperature, tau):
    out = []
    for rec, lg in zip(rows, logits):
        prompt = rec["prompt"]
        if arm == "p2b_full":
            decision = policy_decision(prompt, lg, temperature)
        else:
            decision = guard_decision(prompt, lg, temperature, tau)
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


def _conf_stats(rows, details, arm):
    scores, correct = [], []
    for row, det in zip(rows, details):
        if arm == "p2b_full":
            comb = combine_confidence(
                row.get("margin"),
                det.get("first_token_p"),
                det.get("first_token_entropy"),
                det.get("operand_min_p"),
            )
        else:
            comb = combined_confidence_for(
                row.get("confidence"),
                row.get("margin"),
                det.get("first_token_p"),
                det.get("first_token_entropy"),
                det.get("operand_min_p"),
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
    }


ARITH_RE = re.compile(
    r"(\d+)\s*(mas|más|\+|menos|-|por|\*|dividido|/)\s*(\d+)", re.IGNORECASE
)
OPS = {"mas": "+", "más": "+", "+": "+", "menos": "-", "-": "-", "por": "*", "*": "*"}


def deterministic_arith(prompt):
    """Labeled deterministic baseline: parse operands and operator from the
    prompt, build the script in code, run it in the same sandbox. This is
    not model accuracy."""
    m = ARITH_RE.search(prompt)
    if not m:
        return None
    a, op_word, b = m.group(1), m.group(2).lower(), m.group(3)
    op = OPS.get(op_word)
    if op is None:
        return None
    script = f'return String(BigInt("{a}") {op} BigInt("{b}"));'
    r = exec_script(script, None, "run", None)
    return str(r.get("result")) if r.get("ok") else None


def _family_flags(rows, flags):
    by = {}
    for r, f in zip(rows, flags):
        fam = r.get("family") or "unknown"
        by.setdefault(fam, [0, 0])
        by[fam][1] += 1
        by[fam][0] += int(f)
    return {k: {"n": n, "acc": c / n} for k, (c, n) in by.items()}


def run(args):
    t0 = time.time()
    device = args.device
    probe = probe_sandbox()
    print(json.dumps({"sandbox_probe": probe}), flush=True)
    freeze_b = json.loads(FREEZE_B.read_text(encoding="utf-8"))
    digest_b = file_sha256(ROUTE_B)
    if digest_b != freeze_b["sha256"]["test.jsonl"]:
        raise SystemExit(f"route-b hash mismatch: {digest_b}")
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    train_rows, val_rows = load_train_val()
    math_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "math-theory" / "test.jsonl")
    bio_test = read_jsonl(ROOT / "data-gen" / "hive-v3" / "biology" / "test.jsonl")
    route_b = read_jsonl(ROUTE_B)
    p2_fresh = read_jsonl(FRESH_P2)
    if args.smoke:
        route_b, p2_fresh = route_b[:20], p2_fresh[:20]
    test_prompts = {r["prompt"] for r in route_b} | {r["prompt"] for r in p2_fresh}
    for prompt in OOD_VAL:
        if prompt in test_prompts or prompt in {
            r["prompt"] for r in train_rows + val_rows
        }:
            raise SystemExit(f"OOD val overlap: {prompt}")
    ood_val_rows = [
        {"prompt": p, "route": "base", "id": f"oodval-{i}"}
        for i, p in enumerate(OOD_VAL)
    ]
    fit_rows = val_rows + ood_val_rows

    base_path = MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"
    model, _, _ = load_model(str(base_path), device, extend=True)
    model.eval()
    autocast = torch.bfloat16 if str(device).startswith("cuda") else None

    def feats(rows):
        return extract_features(
            model, [r["prompt"] for r in rows], device=device, autocast=autocast
        )

    print("extracting features", flush=True)
    tr_x, va_x = feats(train_rows), feats(val_rows)
    fit_x = feats(fit_rows)
    rb_x, p2_x = feats(route_b), feats(p2_fresh)
    math_x, bio_x = feats(math_test), feats(bio_test)
    hidden = tr_x.size(1)
    tr_y, va_y = _labels(train_rows), _labels(val_rows)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = ROOT / "docs" / "hive-hybrid-c-examples"
    seed_reports = []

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
            fit_logits = head(fit_x.to(device)).float().cpu().tolist()
        temperature = _fit_temperature(val_logits, va_y.tolist())
        margin, val_hyb = _fit_margin(
            [r["prompt"] for r in val_rows], val_logits, va_y.tolist(), temperature
        )
        tau_fit = fit_ood_threshold(
            [r["prompt"] for r in fit_rows],
            fit_logits,
            [r.get("route") or r.get("target_route") for r in fit_rows],
            temperature,
        )
        seed_reports.append(
            {
                "seed": seed,
                "best_val_acc": trained["best_val_acc"],
                "temperature": temperature,
                "margin": margin,
                "tau_fit": tau_fit,
                "head": head,
            }
        )
        print(
            json.dumps({"seed": seed, "temperature": temperature, "tau_fit": tau_fit}),
            flush=True,
        )

    math_ex = [{**e, "family": "math", "target_route": "math"} for e in math_test]
    bio_ex = [{**e, "family": "biology", "target_route": "biology"} for e in bio_test]
    if args.smoke:
        math_ex, bio_ex = math_ex[:10], bio_ex[:10]

    for rec in seed_reports:
        head = rec["head"].to(device)
        with torch.no_grad():
            rb_logits = head(rb_x.to(device)).float().cpu().tolist()
            p2_logits = head(p2_x.to(device)).float().cpu().tolist()
            math_logits = head(math_x.to(device)).float().cpu().tolist()
            bio_logits = head(bio_x.to(device)).float().cpu().tolist()
        seed = rec["seed"]
        for key, rows, logits in (
            ("rb", route_b, rb_logits),
            ("p2", p2_fresh, p2_logits),
        ):
            routed = {}
            for arm in ARMS:
                r = _route_rows_c(
                    arm, rows, logits, rec["temperature"], rec["tau_fit"]["tau"]
                )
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
        v3_route = {}
        for name, exs, logits in (
            ("math", math_ex, math_logits[: len(math_ex)]),
            ("bio", bio_ex, bio_logits[: len(bio_ex)]),
        ):
            v3_route[name] = {}
            for arm in ARMS:
                r = _route_rows_c(
                    arm, exs, logits, rec["temperature"], rec["tau_fit"]["tau"]
                )
                v3_route[name][arm] = (
                    sum(int(x["route"] == x["gold"]) for x in r) / len(r) if r else None
                )
        rec["v3_route_acc"] = v3_route
        print(
            json.dumps(
                {
                    "seed": seed,
                    "rb_guard_arith": rec["rb_arms"]["guard_arith"]["metrics"],
                }
            ),
            flush=True,
        )

    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    graph = load_graph(MAIN / "data-gen" / "out-v2" / "graph.json")
    all_records = {arm: [] for arm in (*ARMS, "oracle", "mono")}
    e2e_seeds = []
    n_e2e = min(args.e2e_seeds, args.seeds) if args.only_seed < 0 else 1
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

        def make_bank(copy_constraint):
            return ModuleBank(
                base_path,
                math_ad,
                bio_ad,
                graph,
                device,
                audit_trace=args.audit_trace,
                audit_lens=args.audit_lens,
                seed=seed,
                copy_constraint=copy_constraint,
            )

        seed_e2e = {}
        bank = make_bank(copy_constraint=False)
        for arm in ("p2b_full", "guard"):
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
            all_records[arm].extend(d["trace"] for d in details)
            seed_e2e[arm] = {
                "exact": sum(flags) / len(flags),
                "flags": flags,
                "family": _family_flags(route_b, flags),
                "confidence": _conf_stats(rows, details, arm),
                "arith_exact": _family_flags(route_b, flags)
                .get("arithmetic", {})
                .get("acc"),
            }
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
            "family": _family_flags(route_b, ora_flags),
        }
        bank.close()

        bank = make_bank(copy_constraint=True)
        bank.force_execute = False
        rows = rec["rb_arms"]["guard_arith"]["rows"]
        flags, details = _score_set(
            bank,
            route_b,
            [r["route"] for r in rows],
            route_rows=rows,
            arm="guard_arith",
            split="routeb",
            trace_path=trace_dir / f"routeb-guard_arith-s{seed}.jsonl",
        )
        all_records["guard_arith"].extend(d["trace"] for d in details)
        seed_e2e["guard_arith"] = {
            "exact": sum(flags) / len(flags),
            "flags": flags,
            "family": _family_flags(route_b, flags),
            "confidence": _conf_stats(rows, details, "guard_arith"),
            "arith_exact": _family_flags(route_b, flags)
            .get("arithmetic", {})
            .get("acc"),
        }
        if seed == 0 and not args.smoke:
            _write_examples(out_dir, examples_dir, details)
        bank.close()

        print("loading monolithic", seed, flush=True)
        mono_model, _, _ = load_model(str(mono_ckpt), device, extend=True)
        mono_model.eval()
        mono_flags = []
        mono_traces = []
        for ex in route_b:
            from audit_trace import empty_record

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
            "family": _family_flags(route_b, mono_flags),
        }
        del mono_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        seed_e2e["full_vs_oracle_ci"] = _paired_ci(
            seed_e2e["guard_arith"]["flags"], ora_flags
        )
        seed_e2e["full_vs_mono_ci"] = _paired_ci(
            seed_e2e["guard_arith"]["flags"], mono_flags
        )
        seed_e2e["guard_vs_p2b_ci"] = _paired_ci(
            seed_e2e["guard"]["flags"], seed_e2e["p2b_full"]["flags"]
        )
        seed_e2e["arith_vs_guard_ci"] = _paired_ci(
            seed_e2e["guard_arith"]["flags"], seed_e2e["guard"]["flags"]
        )
        e2e_seeds.append({"seed": seed, "arms": seed_e2e})
        print(
            json.dumps(
                {
                    "seed": seed,
                    "e2e": {a: seed_e2e[a]["exact"] for a in (*ARMS, "oracle", "mono")},
                }
            ),
            flush=True,
        )

    # Labeled deterministic baseline on arithmetic subsets (no model).
    det_report = {}
    for name, rows in (("route_b", route_b), ("p2_fresh", p2_fresh)):
        arith = [r for r in rows if r.get("family") == "arithmetic"]
        got = []
        for ex in arith:
            pred = deterministic_arith(ex["prompt"])
            expected = ex["verify"]["expected"]["value"]
            got.append(int(pred is not None and _exact(pred, expected)))
        det_report[name] = {
            "n": len(arith),
            "exact": (sum(got) / len(got)) if got else None,
            "label": "deterministic parser baseline, not model accuracy",
        }

    analysis = {arm: summarize_records(rows) for arm, rows in all_records.items()}
    analysis["routing_vs_knowledge"] = _routing_vs_knowledge(
        all_records.get("guard_arith", []), all_records.get("oracle", [])
    )

    peak_vram = None
    if str(device).startswith("cuda"):
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    report = {
        "freeze_b": freeze_b,
        "route_b_sha256_before": digest_b,
        "route_b_sha256_after": file_sha256(ROUTE_B),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_route_b": len(route_b),
        "wall_seconds": time.time() - t0,
        "peak_vram_mib": peak_vram,
        "audit_trace": bool(args.audit_trace),
        "audit_lens": bool(args.audit_lens),
        "seeds": [
            {
                "seed": s["seed"],
                "temperature": s["temperature"],
                "margin": s["margin"],
                "tau_fit": s["tau_fit"],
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
                "v3_route_acc": s["v3_route_acc"],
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
                "arms": {
                    a: {
                        k: v for k, v in e["arms"][a].items() if not k.endswith("flags")
                    }
                    for a in (*ARMS, "oracle", "mono")
                },
                "full_vs_oracle_ci": e["arms"].get("full_vs_oracle_ci"),
                "full_vs_mono_ci": e["arms"].get("full_vs_mono_ci"),
                "guard_vs_p2b_ci": e["arms"].get("guard_vs_p2b_ci"),
                "arith_vs_guard_ci": e["arms"].get("arith_vs_guard_ci"),
            }
            for e in e2e_seeds
        ],
        "mean_e2e_route_b": {
            a: _mean([e["arms"][a]["exact"] for e in e2e_seeds])
            for a in (*ARMS, "oracle", "mono")
        },
        "mean_arith_exact": {
            a: _mean([e["arms"][a].get("arith_exact") for e in e2e_seeds]) for a in ARMS
        },
        "deterministic_baseline": det_report,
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
                "peak_vram_mib": peak_vram,
                "mean_route_b": report["mean_route_b"],
                "mean_e2e_route_b": report["mean_e2e_route_b"],
                "deterministic_baseline": det_report,
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir}")


def _routing_vs_knowledge(full, oracle):
    full_rb = [r for r in full if r.get("split") == "routeb"]
    oracle_rb = [r for r in oracle if r.get("split") == "routeb"]
    route_wrong = [r for r in full_rb if r.get("route_ok") is False]
    correct_route_wrong = [
        r for r in full_rb if r.get("route_ok") is True and not r.get("e2e_ok")
    ]
    oracle_wrong = [r for r in oracle_rb if not r.get("e2e_ok")]
    never = seen = 0
    for r in oracle_wrong:
        info = r.get("lens_gold") or {}
        if info.get("never") or info.get("first_layer") is None:
            never += 1
        else:
            seen += 1
    return {
        "full_n": len(full_rb),
        "full_route_wrong": len(route_wrong),
        "full_correct_route_wrong_answer": len(correct_route_wrong),
        "oracle_wrong": len(oracle_wrong),
        "oracle_wrong_gold_never_top5": never,
        "oracle_wrong_gold_seen_top5": seen,
    }


def _write_examples(out_dir, examples_dir, details):
    traces_in = [d["trace"] for d in details]
    picks = {
        "correct": next(
            (
                r
                for r in traces_in
                if r.get("e2e_ok") and r.get("gold_route") in ("math", "biology")
            ),
            None,
        ),
        "abstain": next(
            (
                r
                for r in traces_in
                if r.get("outcome") == "abstain" and r.get("gold_route") == "abstain"
            ),
            None,
        ),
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
    ap.add_argument("--e2e-seeds", type=int, default=3)
    ap.add_argument("--only-seed", type=int, default=-1)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "runs" / "hive-hybrid-router-c"))
    ap.add_argument("--audit-trace", action="store_true", default=True)
    ap.add_argument("--no-audit-trace", action="store_false", dest="audit_trace")
    ap.add_argument("--audit-lens", action="store_true", default=True)
    ap.add_argument("--no-audit-lens", action="store_false", dest="audit_lens")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
