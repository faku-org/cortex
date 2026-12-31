"""Arithmetic exact match on the v2 test split with a forced adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hive_h1_data import load_domain_data
from hive_h1_eval import _base_action_temperature, _eval_rows
from hive_v3_eval import _load_model

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"))
    ap.add_argument("--adapter")
    ap.add_argument("--monolithic-ckpt")
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(ROOT / "data-gen" / "hive-v3" / "biology"))
    ap.add_argument("--theory-dir", default=str(ROOT / "data-gen" / "hive-v3" / "math-theory"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--action-temperature",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "calibration.json"),
    )
    args = ap.parse_args()
    data = load_domain_data(
        Path(args.v2_dir),
        Path(args.bio_dir),
        theory_dir=Path(args.theory_dir),
    )
    examples = data["math"]["test_arithmetic"]
    model, _ = _load_model(args.base, args.adapter, args.monolithic_ckpt, args.device)
    raw = _eval_rows(
        model,
        examples,
        Path(args.v2_dir) / "graph.json",
        _base_action_temperature(args.action_temperature),
        args.device,
        grammar=False,
    )
    n_ok = sum(1 for r in raw if r["ok"])
    report = {
        "arm": args.arm,
        "seed": args.seed,
        "n": len(raw),
        "n_ok": n_ok,
        "exact": n_ok / max(len(raw), 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
