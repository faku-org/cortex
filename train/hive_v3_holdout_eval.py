"""Evaluate a Hive adapter or monolithic checkpoint on the frozen hold-out set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hive_h1_eval import _base_action_temperature, _eval_rows
from hive_v3_eval import _is_numeric, _load_model, _subset, _wilson
from selective_wte import BASE_PARAM_COUNT

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"))
    ap.add_argument("--adapter")
    ap.add_argument("--monolithic-ckpt")
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--domain", choices=["math", "biology"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--action-temperature",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "calibration.json"),
    )
    args = ap.parse_args()
    examples = [
        json.loads(line)
        for line in Path(args.holdout).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    model, ck = _load_model(args.base, args.adapter, args.monolithic_ckpt, args.device)
    raw = _eval_rows(
        model,
        examples,
        Path(args.v2_dir) / "graph.json",
        _base_action_temperature(args.action_temperature),
        args.device,
        grammar=False,
    )
    rows = []
    for ex, r in zip(examples, raw):
        rows.append(
            {
                "id": ex["id"],
                "answer_type": "numeric" if _is_numeric(ex) else "word",
                "generated_text": r.get("final") if r["pred"] == "answer" else r.get("call_text", ""),
                "gold_answer": ex["verify"]["expected"],
                "action": r["pred"],
                "verifier_ok": bool(r["ok"]),
            }
        )
    n_ok = sum(1 for r in rows if r["verifier_ok"])
    report = {
        "arm": args.arm,
        "domain": args.domain,
        "seed": args.seed,
        "n": len(rows),
        "n_ok": n_ok,
        "exact": n_ok / max(len(rows), 1),
        "wilson95": _wilson(n_ok, len(rows)),
        "numeric": _subset(rows, lambda r: r["answer_type"] == "numeric"),
        "word": _subset(rows, lambda r: r["answer_type"] == "word"),
        "n_base_params": BASE_PARAM_COUNT,
        "examples": rows,
    }
    if ck:
        adapter_params = sum(v.numel() for v in ck["adapter"].values())
        row_params = int(ck["wte"]["weight"].numel()) if ck.get("wte") else 0
        report["n_trainable"] = adapter_params + row_params
    else:
        report["n_trainable"] = BASE_PARAM_COUNT
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("arm", "domain", "seed", "n_ok", "n", "exact", "numeric", "word")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
