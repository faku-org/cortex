"""Aggregate P2 traces for developer failure analysis.

Reads JSONL dumps under runs/ and writes a summary JSON. Does not commit traces.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else sum(xs) / len(xs)


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    if len(xs) % 2:
        return xs[mid]
    return 0.5 * (xs[mid - 1] + xs[mid])


def classify_failure(rec: dict) -> str | None:
    if rec.get("e2e_ok"):
        return None
    gold_route = rec.get("gold_route")
    chosen = ((rec.get("router") or {}).get("reason") or {}).get("module_route")
    if chosen is None:
        chosen = (rec.get("module") or {}).get("name")
    family = rec.get("family")
    if rec.get("arm") == "mono":
        return "mono_wrong_answer"
    if gold_route and chosen and chosen != gold_route:
        if gold_route in ("base", "abstain") and chosen in ("math", "biology"):
            return "adapter_false_activation"
        if gold_route in ("math", "biology") and chosen == "base":
            return "in_domain_sent_to_base"
        if gold_route in ("math", "biology") and chosen == "abstain":
            return "in_domain_abstain"
        if gold_route == "abstain" and chosen == "base":
            return "abstain_sent_to_base"
        if gold_route in ("math", "biology") and chosen in ("math", "biology"):
            return "wrong_adapter"
        return "route_mismatch"
    if family in ("arithmetic", "aritmetica"):
        return "execute_wrong"
    if rec.get("outcome") == "abstain":
        return "abstain_other"
    return "correct_route_wrong_answer"


def _margin(rec):
    reason = (rec.get("router") or {}).get("reason") or {}
    learned = reason.get("learned") or {}
    if learned.get("margin") is not None:
        return float(learned["margin"])
    conf = rec.get("confidence") or {}
    if conf.get("router_margin") is not None:
        return float(conf["router_margin"])
    return None


def _first_entropy(rec):
    conf = rec.get("confidence") or {}
    if conf.get("first_token_entropy") is not None:
        return float(conf["first_token_entropy"])
    toks = ((rec.get("generation") or {}).get("tokens")) or []
    if toks and toks[0].get("entropy") is not None:
        return float(toks[0]["entropy"])
    return None


def _first_p(rec):
    conf = rec.get("confidence") or {}
    if conf.get("first_token_p") is not None:
        return float(conf["first_token_p"])
    toks = ((rec.get("generation") or {}).get("tokens")) or []
    if toks and toks[0].get("p") is not None:
        return float(toks[0]["p"])
    return None


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    fails = [r for r in records if not r.get("e2e_ok")]
    tax = Counter(classify_failure(r) for r in fails)
    by_split = defaultdict(Counter)
    for r in fails:
        by_split[r.get("split") or "unknown"][classify_failure(r)] += 1

    def lens_hist(rows):
        hist = Counter()
        never = 0
        seen = 0
        for r in rows:
            info = r.get("lens_gold") or {}
            if not info:
                continue
            if info.get("never") or info.get("first_layer") is None:
                never += 1
            else:
                hist[int(info["first_layer"])] += 1
                seen += 1
        return {
            "n_with_gold": never + seen,
            "never": never,
            "first_layer": {str(k): hist[k] for k in sorted(hist)},
        }

    answer_fails = [
        r
        for r in fails
        if classify_failure(r) in ("correct_route_wrong_answer", "mono_wrong_answer", "execute_wrong")
    ]
    route_ok = [r for r in records if r.get("route_ok") is True]
    route_bad = [r for r in records if r.get("route_ok") is False]
    e2e_ok = [r for r in records if r.get("e2e_ok")]
    e2e_bad = [r for r in records if not r.get("e2e_ok")]

    return {
        "n": n,
        "n_fail": len(fails),
        "fail_rate": None if not n else len(fails) / n,
        "taxonomy": dict(tax),
        "taxonomy_by_split": {k: dict(v) for k, v in by_split.items()},
        "lens_gold_all_answered": lens_hist(
            [r for r in records if (r.get("generation") or {}).get("tokens")]
        ),
        "lens_gold_failures": lens_hist(answer_fails),
        "lens_gold_correct_route_wrong_answer": lens_hist(
            [r for r in fails if classify_failure(r) == "correct_route_wrong_answer"]
        ),
        "router_margin": {
            "route_ok_mean": _mean([_margin(r) for r in route_ok]),
            "route_ok_median": _median([_margin(r) for r in route_ok]),
            "route_fail_mean": _mean([_margin(r) for r in route_bad]),
            "route_fail_median": _median([_margin(r) for r in route_bad]),
        },
        "first_token": {
            "e2e_ok_entropy_mean": _mean([_first_entropy(r) for r in e2e_ok]),
            "e2e_fail_entropy_mean": _mean([_first_entropy(r) for r in e2e_bad]),
            "e2e_ok_p_mean": _mean([_first_p(r) for r in e2e_ok]),
            "e2e_fail_p_mean": _mean([_first_p(r) for r in e2e_bad]),
            "answer_fail_entropy_mean": _mean([_first_entropy(r) for r in answer_fails]),
            "answer_fail_p_mean": _mean([_first_p(r) for r in answer_fails]),
        },
    }


def analyze_dir(trace_dir: Path) -> dict:
    hybrid = []
    oracle = []
    mono = []
    for path in sorted(trace_dir.glob("*.jsonl")):
        rows = read_jsonl(path)
        name = path.name
        if "-hybrid-" in name:
            hybrid.extend(rows)
        elif "-oracle-" in name:
            oracle.extend(rows)
        elif "-mono-" in name:
            mono.extend(rows)
    return {
        "hybrid": summarize_records(hybrid),
        "oracle": summarize_records(oracle),
        "mono": summarize_records(mono),
        "n_hybrid": len(hybrid),
        "n_oracle": len(oracle),
        "n_mono": len(mono),
    }


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--traces",
        default=str(ROOT / "runs" / "hive-hybrid-router" / "traces"),
    )
    ap.add_argument(
        "--out",
        default=str(ROOT / "runs" / "hive-hybrid-router" / "failure-analysis.json"),
    )
    args = ap.parse_args()
    summary = analyze_dir(Path(args.traces))
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
