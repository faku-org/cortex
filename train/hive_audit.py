"""Run Hive audit traces, overhead checks, and example dumps.

Inference only. Tracing is off unless --audit-trace or --mode overhead/examples.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from actions import ACTION_TOKENS, load_model
from adapter import apply_adapter
from audit_trace import pretty_print, validate_record, write_jsonl
from runtime import Router, VERIFY_CLI, run_bun
from sft_format import load_graph, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")


def _median(xs):
    return float(statistics.median(xs)) if xs else None


def load_hive_model(base, adapter, device):
    model, _, _ = load_model(str(base), device, extend=True)
    if adapter:
        ck = torch.load(adapter, map_location="cpu", weights_only=False)
        apply_adapter(model, ck)
    model.eval()
    return model


def make_router(model, device, graph, args, module, base, adapter):
    temperature = 1.0
    cal = Path(base).resolve().parent.parent / "calibration.json"
    if cal.exists():
        temperature = float(json.loads(cal.read_text(encoding="utf-8"))["temperature"])
    return Router(
        model,
        temperature=temperature,
        graph=graph,
        device=device,
        autocast=torch.bfloat16 if str(device).startswith("cuda") else None,
        grammar=True,
        kv_cache=True,
        audit_trace=args.audit_trace or args.audit_lens,
        audit_lens=args.audit_lens,
        audit_seed=args.seed,
        audit_module=module,
        audit_base_ckpt=str(base),
        audit_adapter_ckpt=str(adapter) if adapter else None,
    )


def run_queries(router, examples, world_from_example=True):
    rows = []
    traces = []
    for ex in examples:
        router.audit_query_id = ex.get("id") or ex["prompt"]
        world = None
        if world_from_example and ex.get("verify", {}).get("kind") == "script_result":
            world = ex["verify"]["expected"].get("world")
        t0 = time.perf_counter()
        out = router.run(ex["prompt"], world)
        ms = (time.perf_counter() - t0) * 1000
        rec = router.last_trace
        rows.append({"id": ex.get("id"), "raw": out.get("raw"), "ms": ms, "action": out.get("action"), "final": out.get("final")})
        if rec is not None:
            traces.append(rec)
    return rows, traces


def _rel_ckpt(path):
    if not path:
        return path
    p = Path(path)
    try:
        return p.resolve().relative_to(MAIN.resolve()).as_posix()
    except ValueError:
        return str(path).replace("\\", "/")


def _rewrite_paths(rec):
    module = rec.get("module") or {}
    if module.get("adapter"):
        module["adapter"] = _rel_ckpt(module["adapter"])
    ckpts = rec.get("checkpoints") or {}
    for key in ("base", "adapter"):
        item = ckpts.get(key)
        if item and item.get("path"):
            item["path"] = _rel_ckpt(item["path"])
    return rec


def _scored_output(rec):
    act = (rec.get("router") or {}).get("chosen_action") or "answer"
    if act == "execute" and rec.get("execute"):
        text = rec["execute"].get("script") or ""
    elif act == "search" and rec.get("search"):
        text = rec["search"].get("query") or ""
    else:
        text = rec.get("answer") or (rec.get("generation") or {}).get("text") or ""
    return ACTION_TOKENS.get(act, "") + text


def _attach_verifiers(traces, examples):
    payload = [
        {"example": ex, "output": _scored_output(rec)}
        for rec, ex in zip(traces, examples)
    ]
    scored = run_bun(VERIFY_CLI, payload, timeout=120)
    for rec, vr, ex in zip(traces, scored, examples):
        rec["verifier"] = {
            "ok": bool(vr.get("ok")),
            "reason": vr.get("reason"),
            "kind": "verify.ts",
            "raw": _scored_output(rec),
            "family": ex.get("family"),
        }


def cmd_examples(args):
    device = args.device
    graph = load_graph(args.graph) if args.graph else []
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    all_traces = []
    all_examples = []
    for job in jobs:
        model = load_hive_model(job["base"], job.get("adapter"), device)
        router = make_router(
            model, device, graph, args, job.get("module"), job["base"], job.get("adapter")
        )
        examples = []
        for spec in job["items"]:
            rows = read_jsonl(spec["path"])
            by_id = {r["id"]: r for r in rows}
            examples.append(by_id[spec["id"]])
        _, traces = run_queries(router, examples)
        for rec, spec in zip(traces, job["items"]):
            rec["example_set"] = spec.get("set")
            rec["gold"] = spec.get("gold")
            _rewrite_paths(rec)
            all_traces.append(rec)
        all_examples.extend(examples)
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    _attach_verifiers(all_traces, all_examples)
    out = Path(args.out)
    write_jsonl(out, all_traces)
    per_dir = out.parent
    for rec in all_traces:
        errs = validate_record(rec)
        if errs:
            raise SystemExit(f"invalid trace {rec.get('query_id')}: {errs}")
        qid = rec.get("query_id")
        if qid:
            write_jsonl(per_dir / f"{qid}.jsonl", [rec])
    print(f"wrote {len(all_traces)} traces to {out}")


def cmd_overhead(args):
    device = args.device
    graph = load_graph(args.graph) if args.graph else []
    examples = read_jsonl(args.test)[: args.limit]
    modes = [
        ("off", False, False),
        ("trace", True, False),
        ("trace_lens", True, True),
    ]
    report = {"n": len(examples), "device": device, "modes": {}}
    identity = {}
    for name, trace, lens in modes:
        model = load_hive_model(args.base, args.adapter, device)
        ns = argparse.Namespace(
            audit_trace=trace, audit_lens=lens, seed=args.seed
        )
        router = make_router(
            model, device, graph, ns, args.module, args.base, args.adapter
        )
        # warmup
        if examples:
            router.audit_trace = False
            router.audit_lens = False
            router.run(examples[0]["prompt"])
            router.audit_trace = trace
            router.audit_lens = lens
        rows, traces = run_queries(router, examples)
        times = [r["ms"] for r in rows]
        report["modes"][name] = {
            "median_ms": _median(times),
            "mean_ms": sum(times) / len(times) if times else None,
            "p95_ms": sorted(times)[max(0, int(0.95 * (len(times) - 1)))] if times else None,
            "n": len(times),
        }
        identity[name] = [r["raw"] for r in rows]
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    base_raw = identity["off"]
    report["identity"] = {
        "trace_matches_off": identity["trace"] == base_raw,
        "trace_lens_matches_off": identity["trace_lens"] == base_raw,
        "n": len(base_raw),
    }
    off = report["modes"]["off"]["median_ms"] or 1.0
    report["overhead_vs_off"] = {
        "trace": None
        if report["modes"]["trace"]["median_ms"] is None
        else round(report["modes"]["trace"]["median_ms"] / off - 1.0, 4),
        "trace_lens": None
        if report["modes"]["trace_lens"]["median_ms"] is None
        else round(report["modes"]["trace_lens"]["median_ms"] / off - 1.0, 4),
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_print(args):
    from audit_trace import read_jsonl as read_traces

    for rec in read_traces(args.trace):
        print(pretty_print(rec))
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["examples", "overhead", "print"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--graph", default=str(MAIN / "data-gen" / "out-v2" / "graph.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", help="JSON job list for --mode examples")
    ap.add_argument("--out", help="output path")
    ap.add_argument("--base", default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"))
    ap.add_argument("--adapter")
    ap.add_argument("--module", default="base")
    ap.add_argument("--test", help="jsonl prompts for overhead")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--trace", help="trace jsonl for --mode print")
    ap.add_argument("--audit-trace", action="store_true", default=True)
    ap.add_argument("--audit-lens", action="store_true", default=True)
    args = ap.parse_args()
    if args.mode == "examples":
        cmd_examples(args)
    elif args.mode == "overhead":
        cmd_overhead(args)
    else:
        cmd_print(args)


if __name__ == "__main__":
    main()
