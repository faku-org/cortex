"""Aggregate Hive H1 eval JSONs over seeds and print markdown tables / summary JSON."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    mu = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": mu, "std": sd, "n": len(vals)}


def _pct(x):
    return None if x is None else round(100 * x, 2)


def _fmt(ms, digits=2, pct=False):
    if ms["mean"] is None:
        return "n/a"
    m = ms["mean"] * (100 if pct else 1)
    s = ms["std"] * (100 if pct else 1)
    return f"{m:.{digits}f} +/- {s:.{digits}f}"


def _get(d, path, default=None):
    cur = d
    for k in path:
        if cur is None or k not in cur:
            return default
        cur = cur[k]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--baseline-run", default=str(ROOT / "runs" / "router-125m-v2-ext"))
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "hive-h1-report.json"))
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args()
    runs = Path(a.runs)
    mods, monos = {}, {}
    for s in SEEDS:
        mp = runs / f"hive-h1-eval-s{s}-modular" / "eval.json"
        bp = runs / f"hive-h1-eval-s{s}-monolithic" / "eval.json"
        if mp.exists():
            mods[s] = json.loads(mp.read_text(encoding="utf-8"))
        if bp.exists():
            monos[s] = json.loads(bp.read_text(encoding="utf-8"))
    if not mods and not monos:
        raise SystemExit("no eval JSONs found")

    base_run = Path(a.baseline_run)
    h1_base_path = runs / "hive-h1-baseline" / "eval.json"
    if h1_base_path.exists():
        h1_base = json.loads(h1_base_path.read_text(encoding="utf-8"))
        rb = h1_base["B_monolithic"]["replay"]
        baseline = {
            "arithmetic": rb["arithmetic"]["accuracy"],
            "codemode": rb["codemode"]["accuracy"],
            "router_actions_acc": rb["router_actions"]["acc_action"],
            "router_actions_ece_raw": rb["router_actions"]["ece_raw"],
            "router_actions_ece_T": rb["router_actions"]["ece_base_T"],
            "external_acc": rb["external"]["accuracy"],
            "external_halluc": rb["external"]["hallucination_rate"],
            "external_acc_action": rb["external"]["acc_action"],
            "domain_accuracy": h1_base["B_monolithic"]["domain_accuracy"],
            "eval_mode": "h1_no_grammar_batched_first_call",
        }
    else:
        base_eval = json.loads((base_run / "eval.json").read_text(encoding="utf-8"))
        base_ext = json.loads(
            (base_run / "external" / "eval-ext.json").read_text(encoding="utf-8")
        )
        base_cal = json.loads(
            (base_run / "calibration.json").read_text(encoding="utf-8")
        )
        baseline = {
            "arithmetic": base_eval["by_family"]["aritmetica"]["accuracy"],
            "codemode": base_eval["by_family"]["codemode"]["accuracy"],
            "router_actions_acc": base_cal["acc_action"],
            "router_actions_ece_raw": base_cal["ece_before"],
            "router_actions_ece_T": base_cal["ece_after"],
            "external_acc": base_ext["overall"]["accuracy"],
            "external_halluc": base_ext["overall"]["hallucination_rate"],
            "external_acc_action": base_ext["overall"]["acc_action"],
            "eval_mode": "existing_grammar_eval",
        }

    def collect_mod(path, block="A_modular"):
        out = {s: [] for s in SEEDS}
        for s, r in mods.items():
            val = _get(r, [block] + path)
            if val is not None:
                out[s].append(val)
        return out

    def collect_mono(path):
        out = {s: [] for s in SEEDS}
        for s, r in monos.items():
            val = _get(r, ["B_monolithic"] + path)
            if val is not None:
                out[s].append(val)
        return out

    def vals(d):
        return [v[0] for s, v in sorted(d.items()) if v]

    def summarize(getter_a, getter_b, getter_c=None):
        def ms(vals_list):
            return _mean_std(vals_list)

        A = ms([getter_a(r) for s, r in sorted(mods.items())])
        B = ms([getter_b(r) for s, r in sorted(monos.items())])
        C = (
            ms([getter_c(r) for s, r in sorted(mods.items())])
            if getter_c
            else {"mean": None, "std": None, "n": 0}
        )
        return {"A": A, "B": B, "C": C}

    rows = []
    metrics = {}

    def add(name, path_a, path_b, path_c=None, pct=True, digits=2, scale=1.0):
        def ga(r):
            v = _get(r, ["A_modular"] + path_a)
            return None if v is None else v * scale

        def gb(r):
            if path_b is None:
                return None
            v = _get(r, ["B_monolithic"] + path_b)
            return None if v is None else v * scale

        def gc(r):
            if path_c is None:
                return None
            v = _get(r, ["C_oracle"] + path_c)
            return None if v is None else v * scale

        res = summarize(ga, gb, gc)
        metrics[name] = res
        rows.append(
            (
                name,
                _fmt(res["A"], digits, pct),
                _fmt(res["B"], digits, pct),
                _fmt(res["C"], digits, pct),
            )
        )

    add(
        "Math domain accuracy %",
        ["domain_accuracy", "math"],
        ["domain_accuracy", "math"],
        ["domain_accuracy", "math"],
        pct=True,
    )
    add(
        "Math theory exact %",
        ["domain_accuracy", "math_theory"],
        ["domain_accuracy", "math_theory"],
        ["domain_accuracy", "math_theory"],
        pct=True,
    )
    add(
        "Math arithmetic exact %",
        ["domain_accuracy", "math_arithmetic"],
        ["domain_accuracy", "math_arithmetic"],
        ["domain_accuracy", "math_arithmetic"],
        pct=True,
    )
    add(
        "Biology domain accuracy %",
        ["domain_accuracy", "biology"],
        ["domain_accuracy", "biology"],
        ["domain_accuracy", "biology"],
        pct=True,
    )
    add(
        "Router domain accuracy %",
        ["sys_metrics", "domain_router", "acc"],
        None,
        None,
        pct=True,
    )
    add(
        "Router ECE calibrated",
        ["sys_metrics", "domain_router", "ece_calibrated"],
        None,
        None,
        pct=False,
        digits=3,
    )
    add(
        "Router ECE raw",
        ["sys_metrics", "domain_router", "ece_raw"],
        None,
        None,
        pct=False,
        digits=3,
    )
    add(
        "Replay arithmetic exact %",
        ["sys_metrics", "replay", "arithmetic", "accuracy"],
        ["replay", "arithmetic", "accuracy"],
        None,
        pct=True,
    )
    add(
        "Replay Code Mode exact %",
        ["sys_metrics", "replay", "codemode", "accuracy"],
        ["replay", "codemode", "accuracy"],
        None,
        pct=True,
    )
    add(
        "Replay router actions acc %",
        ["sys_metrics", "replay", "router_actions", "acc_action"],
        ["replay", "router_actions", "acc_action"],
        None,
        pct=True,
    )
    add(
        "Replay router actions ECE (base T)",
        ["sys_metrics", "replay", "router_actions", "ece_base_T"],
        ["replay", "router_actions", "ece_base_T"],
        None,
        pct=False,
        digits=3,
    )
    add(
        "Replay external accuracy %",
        ["sys_metrics", "replay", "external", "accuracy"],
        ["replay", "external", "accuracy"],
        None,
        pct=True,
    )
    add(
        "Replay external hallucination %",
        ["sys_metrics", "replay", "external", "hallucination_rate"],
        ["replay", "external", "hallucination_rate"],
        None,
        pct=True,
    )
    add(
        "Replay external action acc %",
        ["sys_metrics", "replay", "external", "acc_action"],
        ["replay", "external", "acc_action"],
        None,
        pct=True,
    )

    # Latency and training are not percentage rates.
    add(
        "Latency median ms (KV cache)",
        ["latency", "latency_ms", "median_ms"],
        ["latency", "latency_ms", "median_ms"],
        ["latency", "latency_ms", "median_ms"],
        pct=False,
        digits=1,
    )
    add(
        "Latency p95 ms",
        ["latency", "latency_ms", "p95_ms"],
        ["latency", "latency_ms", "p95_ms"],
        ["latency", "latency_ms", "p95_ms"],
        pct=False,
        digits=1,
    )
    add(
        "Latency mean ms",
        ["latency", "latency_ms", "mean_ms"],
        ["latency", "latency_ms", "mean_ms"],
        ["latency", "latency_ms", "mean_ms"],
        pct=False,
        digits=1,
    )
    add(
        "Router overhead median ms",
        ["latency", "router_overhead_ms", "median_ms"],
        None,
        None,
        pct=False,
        digits=1,
    )

    # Forgetting deltas vs starting checkpoint (points).
    for name, getter, base_key in [
        (
            "Delta arithmetic pts (A)",
            lambda r: _get(
                r, ["A_modular", "sys_metrics", "replay", "arithmetic", "accuracy"]
            ),
            "arithmetic",
        ),
        (
            "Delta arithmetic pts (B)",
            lambda r: _get(r, ["B_monolithic", "replay", "arithmetic", "accuracy"]),
            "arithmetic",
        ),
        (
            "Delta Code Mode pts (A)",
            lambda r: _get(
                r, ["A_modular", "sys_metrics", "replay", "codemode", "accuracy"]
            ),
            "codemode",
        ),
        (
            "Delta Code Mode pts (B)",
            lambda r: _get(r, ["B_monolithic", "replay", "codemode", "accuracy"]),
            "codemode",
        ),
        (
            "Delta router actions pts (A)",
            lambda r: _get(
                r,
                ["A_modular", "sys_metrics", "replay", "router_actions", "acc_action"],
            ),
            "router_actions_acc",
        ),
        (
            "Delta router actions pts (B)",
            lambda r: _get(
                r, ["B_monolithic", "replay", "router_actions", "acc_action"]
            ),
            "router_actions_acc",
        ),
        (
            "Delta external acc pts (A)",
            lambda r: _get(
                r, ["A_modular", "sys_metrics", "replay", "external", "accuracy"]
            ),
            "external_acc",
        ),
        (
            "Delta external acc pts (B)",
            lambda r: _get(r, ["B_monolithic", "replay", "external", "accuracy"]),
            "external_acc",
        ),
        (
            "Delta external halluc pts (A)",
            lambda r: _get(
                r,
                [
                    "A_modular",
                    "sys_metrics",
                    "replay",
                    "external",
                    "hallucination_rate",
                ],
            ),
            "external_halluc",
        ),
        (
            "Delta external halluc pts (B)",
            lambda r: _get(
                r, ["B_monolithic", "replay", "external", "hallucination_rate"]
            ),
            "external_halluc",
        ),
    ]:
        source = mods if "(A)" in name else monos
        vals_list = [
            (getter(r) - baseline[base_key]) * 100
            for r in source.values()
            if getter(r) is not None
        ]
        ms = _mean_std(vals_list)
        metrics[name] = ms

    # Parameter counts and training summaries.
    a_params = [
        r["trainable_params"]["total"]
        for r in mods.values()
        if r.get("trainable_params", {}).get("total")
    ]
    b_params = [
        r["trainable_params"]["monolithic"]
        for r in monos.values()
        if r.get("trainable_params", {}).get("monolithic")
    ]
    metrics["A_trainable_params"] = _mean_std(a_params)
    metrics["B_trainable_params"] = _mean_std(b_params)
    a_mean_params = metrics["A_trainable_params"]["mean"]
    b_mean_params = metrics["B_trainable_params"]["mean"]
    metrics["A_param_ratio_pct"] = _mean_std(
        [100 * a_mean_params / b_mean_params] if a_mean_params and b_mean_params else []
    )
    a_elapsed = []
    b_elapsed = []
    a_vram = []
    b_vram = []
    for r in mods.values():
        ts = r.get("training_summary") or {}
        ms = ts.get("math") or {}
        bs = ts.get("biology") or {}
        if ms and bs:
            a_elapsed.append(ms["elapsed_s"] + bs["elapsed_s"])
            a_vram.append(max(ms["peak_vram_gb"], bs["peak_vram_gb"]))
    for r in monos.values():
        ts = r.get("training_summary") or {}
        if ts:
            b_elapsed.append(ts["elapsed_s"])
            b_vram.append(ts["peak_vram_gb"])
    metrics["A_train_elapsed_s"] = _mean_std(a_elapsed)
    metrics["B_train_elapsed_s"] = _mean_std(b_elapsed)
    metrics["A_peak_vram_gb"] = _mean_std(a_vram)
    metrics["B_peak_vram_gb"] = _mean_std(b_vram)
    metrics["A_tokens_per_s"] = _mean_std(
        [1228800 / x if x else None for x in a_elapsed]
    )
    metrics["B_tokens_per_s"] = _mean_std(
        [1228800 / x if x else None for x in b_elapsed]
    )
    metrics["A_steps_total"] = 600
    metrics["B_steps_total"] = 600
    metrics["tokens_per_arm"] = 1228800
    metrics["A_math_adapter_params"] = _mean_std(
        [
            r["trainable_params"]["math_adapter"]
            for r in mods.values()
            if r.get("trainable_params", {}).get("math_adapter")
        ]
    )
    metrics["A_biology_adapter_params"] = _mean_std(
        [
            r["trainable_params"]["biology_adapter"]
            for r in mods.values()
            if r.get("trainable_params", {}).get("biology_adapter")
        ]
    )
    metrics["A_router_head_params"] = _mean_std(
        [
            r["trainable_params"]["router_head"]
            for r in mods.values()
            if r.get("trainable_params", {}).get("router_head")
        ]
    )

    def get_metric(name):
        v = metrics[name]
        if isinstance(v, dict) and "mean" in v and "std" in v:
            return v["mean"]
        return v

    # Success criteria (domain accuracies recomputed explicitly from per-seed data).
    def dom_mean(runset, block, dom):
        vals = [
            _get(r, [block, "domain_accuracy", dom])
            for r in runset.values()
            if _get(r, [block, "domain_accuracy", dom]) is not None
        ]
        return sum(vals) / len(vals) if vals else None

    a_math = dom_mean(mods, "A_modular", "math")
    b_math = dom_mean(monos, "B_monolithic", "math")
    a_bio = dom_mean(mods, "A_modular", "biology")
    b_bio = dom_mean(monos, "B_monolithic", "biology")
    c_math = dom_mean(mods, "C_oracle", "math")
    c_bio = dom_mean(mods, "C_oracle", "biology")

    deltas_a = {}
    for task, key in [
        ("arithmetic", "arithmetic"),
        ("codemode", "codemode"),
        ("router_actions", "router_actions_acc"),
        ("external", "external_acc"),
    ]:
        attr = {
            "arithmetic": "Delta arithmetic pts (A)",
            "codemode": "Delta Code Mode pts (A)",
            "router_actions": "Delta router actions pts (A)",
            "external": "Delta external acc pts (A)",
        }[task]
        deltas_a[task] = get_metric(attr) or 0.0
    drops_a = [-v for v in deltas_a.values()]
    mean_replay_drop = sum(drops_a) / len(drops_a)
    max_replay_drop = max(drops_a)
    external_halluc_delta_a = get_metric("Delta external halluc pts (A)") or 0.0

    ratio = metrics["A_param_ratio_pct"]["mean"]
    criteria = {
        "modular_wins_or_ties": {
            "passed": (
                a_math is not None
                and b_math is not None
                and a_math >= b_math - 0.01
                and a_bio is not None
                and b_bio is not None
                and a_bio >= b_bio - 0.01
            ),
            "math_A_pts": None if a_math is None else round(100 * a_math, 2),
            "math_B_pts": None if b_math is None else round(100 * b_math, 2),
            "biology_A_pts": None if a_bio is None else round(100 * a_bio, 2),
            "biology_B_pts": None if b_bio is None else round(100 * b_bio, 2),
        },
        "efficiency": {
            "passed": ratio is not None and ratio < 10.0,
            "A_params": metrics["A_trainable_params"]["mean"],
            "B_params": metrics["B_trainable_params"]["mean"],
            "ratio_pct": None if ratio is None else round(ratio, 3),
        },
        "no_forgetting": {
            "passed": max_replay_drop <= 1.0,
            "mean_replay_drop_pts": round(mean_replay_drop, 2),
            "max_replay_drop_pts": round(max_replay_drop, 2),
            "per_task_accuracy_delta_pts": {
                k: round(v, 2) for k, v in deltas_a.items()
            },
            "external_halluc_delta_pts": round(external_halluc_delta_a, 2),
        },
        "router_gap": {
            "passed": (
                c_math is not None
                and a_math is not None
                and (c_math - a_math) * 100 <= 3.0
                and c_bio is not None
                and a_bio is not None
                and (c_bio - a_bio) * 100 <= 3.0
            ),
            "math_gap_pts": None
            if c_math is None or a_math is None
            else round((c_math - a_math) * 100, 2),
            "biology_gap_pts": None
            if c_bio is None or a_bio is None
            else round((c_bio - a_bio) * 100, 2),
        },
    }

    report = {
        "seeds": sorted(set(mods) | set(monos)),
        "baseline": baseline,
        "metrics": metrics,
        "criteria": criteria,
        "rows": [
            {"metric": n, "A_modular": va, "B_monolithic": vb, "C_oracle": vc}
            for n, va, vb, vc in rows
        ],
    }
    Path(a.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = []
    lines.append(
        "| Metric (mean +/- std over seeds) | A_modular | B_monolithic | C_oracle |"
    )
    lines.append("| --- | --- | --- | --- |")
    for n, va, vb, vc in rows:
        lines.append(f"| {n} | {va} | {vb} | {vc} |")
    lines.append("")
    for k, v in criteria.items():
        lines.append(f"- `{k}`: {'PASS' if v['passed'] else 'FAIL'} {json.dumps(v)}")
    text = "\n".join(lines)
    print(text)
    if a.out_md:
        Path(a.out_md).write_text(text + "\n", encoding="utf-8")
    print(f"-> {a.out_json}")


if __name__ == "__main__":
    main()
