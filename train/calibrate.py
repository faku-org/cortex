"""Calibracion del router por temperature scaling sobre val.
Uso: python calibrate.py --ckpt runs/<id>/ckpt/best.pt [--val data-gen/out/val.jsonl] [--device cpu]
Escribe runs/<id>/calibration.json (la lee runtime.py / eval_router.py). ECE con 10 bins.
--mode answer_abstain transforma val con `to_no_tools` (usa el graph.json al lado del val).

Domain router head (Hive H1):
  python calibrate.py --domain-head runs/<id>/router_head.pt \
      --val runs/<id>/domain_val.jsonl --out runs/<id>/router_calibration.json
Calibrates the domain router over val rows carrying a `domain` field (`math`,
`biology` or `other` for the base/no-adapter class).
"""

import argparse
import json
from pathlib import Path

import torch

from actions import load_model
from domain_router import DOMAIN_IDS, HEAD_IDS, domain_logits, load_head
from router import action_logits, fit_temperature, labels_of, router_metrics
from sft_format import GEN_OUT, load_graph, read_jsonl, to_no_tools

ROOT = Path(__file__).resolve().parent.parent


def calibrate_logits(logits, labels) -> dict:
    before = router_metrics(logits, labels)
    t = fit_temperature(logits, labels)
    after = router_metrics(logits, labels, t)
    return {
        "temperature": t,
        "n": len(labels),
        "ece_before": before["ece"],
        "ece_after": after["ece"],
        "nll_before": before["nll"],
        "nll_after": after["nll"],
        "acc_action": after["acc_action"],
    }


def domain_label(row: dict) -> int:
    domain = row.get("domain")
    if domain is None:
        domain = "biology" if row.get("family") == "biologia" else "math"
    if domain == "other":
        return HEAD_IDS["other"]
    if domain not in DOMAIN_IDS:
        raise ValueError(f"unknown domain: {domain}")
    return DOMAIN_IDS[domain]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument(
        "--domain-head",
        help="domain router head checkpoint; uses its base model and 2/3-class head",
    )
    ap.add_argument(
        "--val",
        action="append",
        default=None,
        help="jsonl de validacion; repetible para calibrar con mas formatos (default: out/val.jsonl)",
    )
    ap.add_argument("--out", help="default: <dir del run>/calibration.json")
    ap.add_argument("--mode", choices=["router", "answer_abstain"], default="router")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ac = torch.bfloat16 if a.device == "cuda" else None

    if a.domain_head:
        if not a.val:
            raise SystemExit(
                "--domain-head requires --val with rows carrying prompt and domain"
            )
        head, hcfg = load_head(a.domain_head, a.device)
        model, _, _ = load_model(hcfg["base"], a.device)
        ex = []
        for v in [Path(v) for v in a.val]:
            ex.extend(read_jsonl(v))
        labels = torch.tensor([domain_label(e) for e in ex])
        logits = domain_logits(
            model, head, [e["prompt"] for e in ex], a.device, autocast=ac
        )
        res = calibrate_logits(logits, labels)
        out = (
            Path(a.out)
            if a.out
            else Path(a.domain_head).resolve().parent / "router_calibration.json"
        )
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        print(f"-> {out}")
        return

    if not a.ckpt:
        raise SystemExit("--ckpt or --domain-head is required")
    model, _, _ = load_model(a.ckpt, a.device)
    vals = [Path(v) for v in (a.val or [str(GEN_OUT / "val.jsonl")])]
    ex = []
    for v in vals:
        rows = read_jsonl(v)
        if a.mode == "answer_abstain":
            nodes = load_graph(v.parent / "graph.json")
            gb = {n["id"]: n for n in nodes}
            rows = [to_no_tools(e, gb) for e in rows]
        ex.extend(rows)
    res = calibrate_logits(
        action_logits(model, [e["prompt"] for e in ex], a.device, autocast=ac),
        labels_of(ex),
    )
    out = (
        Path(a.out)
        if a.out
        else Path(a.ckpt).resolve().parent.parent / "calibration.json"
    )
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
