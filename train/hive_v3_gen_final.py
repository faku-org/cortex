"""Final 3-seed Hive v3 generalization comparison."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(__file__).resolve().parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")
PY = sys.executable
INIT = MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"
V2 = MAIN / "data-gen" / "out-v2"
RUNS = MAIN / "runs" / "hive-v3-gen"
FROZEN_BIO = ROOT / "data-gen" / "hive-v3" / "biology"
FROZEN_TH = ROOT / "data-gen" / "hive-v3" / "math-theory"
HOLD_M = ROOT / "data-gen" / "hive-v3-holdout" / "math-theory.jsonl"
HOLD_B = ROOT / "data-gen" / "hive-v3-holdout" / "biology.jsonl"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=TRAIN, env=dict(os.environ, PYTHONPATH=str(TRAIN), CORTEX_RUNS_DIR=str(RUNS)))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _valid_json(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def train(run_id, cfg, seed, extra):
    if (RUNS / run_id / "summary.json").exists():
        print(f"skip existing {run_id}", flush=True)
        return
    cmd = [
        PY, str(TRAIN / "hive_h1_train.py"),
        "--config", str(TRAIN / cfg),
        "--run-id", run_id,
        "--init", str(INIT),
        "--v2-dir", str(V2),
        "--seed", str(seed),
        "--device", "cuda",
        *extra,
    ]
    run(cmd)


def eval_domain(run_id, domain, arm, seed, splits, mono=False):
    out = RUNS / "eval" / f"{run_id}-{domain}-{splits.replace(',', '-')}.json"
    if _valid_json(out):
        print(f"skip existing eval {out.name}", flush=True)
        return
    cmd = [
        PY, str(TRAIN / "hive_v3_eval.py"),
        "--base", str(INIT),
        "--v2-dir", str(V2),
        "--bio-dir", str(FROZEN_BIO),
        "--theory-dir", str(FROZEN_TH),
        "--domain", domain,
        "--arm", arm,
        "--seed", str(seed),
        "--splits", splits,
        "--out", str(out),
    ]
    if mono:
        cmd += ["--monolithic-ckpt", str(RUNS / run_id / "ckpt" / "best.pt")]
    else:
        cmd += ["--adapter", str(RUNS / run_id / "adapter.pt")]
    run(cmd)


def eval_holdout(run_id, domain, arm, seed, mono=False):
    hold = HOLD_M if domain == "math" else HOLD_B
    out = RUNS / "eval" / f"{run_id}-{domain}-holdout.json"
    if _valid_json(out):
        print(f"skip existing eval {out.name}", flush=True)
        return
    cmd = [
        PY, str(TRAIN / "hive_v3_holdout_eval.py"),
        "--base", str(INIT),
        "--v2-dir", str(V2),
        "--holdout", str(hold),
        "--domain", domain,
        "--arm", arm,
        "--seed", str(seed),
        "--out", str(out),
    ]
    if mono:
        cmd += ["--monolithic-ckpt", str(RUNS / run_id / "ckpt" / "best.pt")]
    else:
        cmd += ["--adapter", str(RUNS / run_id / "adapter.pt")]
    run(cmd)


def eval_arith(run_id, arm, seed, mono=False):
    out = RUNS / "eval" / f"{run_id}-arith.json"
    if _valid_json(out):
        print(f"skip existing eval {out.name}", flush=True)
        return
    cmd = [
        PY, str(TRAIN / "hive_v3_arith_eval.py"),
        "--base", str(INIT),
        "--v2-dir", str(V2),
        "--bio-dir", str(FROZEN_BIO),
        "--theory-dir", str(FROZEN_TH),
        "--arm", arm,
        "--seed", str(seed),
        "--out", str(out),
    ]
    if mono:
        cmd += ["--monolithic-ckpt", str(RUNS / run_id / "ckpt" / "best.pt")]
    else:
        cmd += ["--adapter", str(RUNS / run_id / "adapter.pt")]
    run(cmd)


def main():
    t0 = time.time()
    jobs = []
    for seed in (0, 1, 2):
        jobs += [
            (f"orig-math-selective-s{seed}", "configs/hive-h1/modular-math-v3-rows.json", seed, ["--domain", "math"]),
            (f"orig-bio-selective-s{seed}", "configs/hive-h1/modular-biology-v3-rows.json", seed, ["--domain", "biology"]),
            (f"aug-math-all-s{seed}", "configs/hive-h1/modular-math-v3-aug-rows.json", seed, ["--domain", "math", "--row-select", "theory-all"]),
            (f"aug-bio-all-s{seed}", "configs/hive-h1/modular-biology-v3-aug-rows.json", seed, ["--domain", "biology", "--row-select", "bio-all"]),
            (f"orig-mono-s{seed}", "configs/hive-h1/monolithic-v3.json", seed, ["--domain", "union", "--arm", "monolithic"]),
            (f"aug-mono-s{seed}", "configs/hive-h1/monolithic-v3-aug.json", seed, ["--domain", "union", "--arm", "monolithic"]),
        ]
    for run_id, cfg, seed, extra in jobs:
        train(run_id, cfg, seed, extra)

    # Final evaluation once, after all training. Hold-out was frozen earlier.
    for seed in (0, 1, 2):
        eval_domain(f"orig-math-selective-s{seed}", "math", "orig-selective", seed, "train,val,test")
        eval_domain(f"orig-bio-selective-s{seed}", "biology", "orig-selective", seed, "train,val,test")
        eval_domain(f"aug-math-all-s{seed}", "math", "aug-selective", seed, "train,val,test")
        eval_domain(f"aug-bio-all-s{seed}", "biology", "aug-selective", seed, "train,val,test")
        eval_domain(f"orig-mono-s{seed}", "math", "orig-mono", seed, "train,val,test", mono=True)
        eval_domain(f"orig-mono-s{seed}", "biology", "orig-mono", seed, "train,val,test", mono=True)
        eval_domain(f"aug-mono-s{seed}", "math", "aug-mono", seed, "train,val,test", mono=True)
        eval_domain(f"aug-mono-s{seed}", "biology", "aug-mono", seed, "train,val,test", mono=True)
        eval_holdout(f"orig-math-selective-s{seed}", "math", "orig-selective", seed)
        eval_holdout(f"orig-bio-selective-s{seed}", "biology", "orig-selective", seed)
        eval_holdout(f"aug-math-all-s{seed}", "math", "aug-selective", seed)
        eval_holdout(f"aug-bio-all-s{seed}", "biology", "aug-selective", seed)
        eval_holdout(f"orig-mono-s{seed}", "math", "orig-mono", seed, mono=True)
        eval_holdout(f"orig-mono-s{seed}", "biology", "orig-mono", seed, mono=True)
        eval_holdout(f"aug-mono-s{seed}", "math", "aug-mono", seed, mono=True)
        eval_holdout(f"aug-mono-s{seed}", "biology", "aug-mono", seed, mono=True)
        eval_arith(f"orig-math-selective-s{seed}", "orig-selective", seed)
        eval_arith(f"aug-math-all-s{seed}", "aug-selective", seed)
        eval_arith(f"orig-mono-s{seed}", "orig-mono", seed, mono=True)
        eval_arith(f"aug-mono-s{seed}", "aug-mono", seed, mono=True)
    print(f"final elapsed_s {time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
