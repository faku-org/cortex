"""Train and evaluate Hive v3 generalization runs on the local GPU."""

from __future__ import annotations

import argparse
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


def _run(cmd, env):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=TRAIN, env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def train_one(kind, data, seed, extra=None):
    extra = extra or []
    env = dict(os.environ, CORTEX_RUNS_DIR=str(RUNS), PYTHONPATH=str(TRAIN))
    if kind == "math-selective":
        cfg = (
            "configs/hive-h1/modular-math-v3-aug-rows.json"
            if data == "aug"
            else "configs/hive-h1/modular-math-v3-rows.json"
        )
        run_id = f"{data}-math-selective-s{seed}"
        domain_args = ["--domain", "math"]
    elif kind == "bio-selective":
        cfg = (
            "configs/hive-h1/modular-biology-v3-aug-rows.json"
            if data == "aug"
            else "configs/hive-h1/modular-biology-v3-rows.json"
        )
        run_id = f"{data}-bio-selective-s{seed}"
        domain_args = ["--domain", "biology"]
    elif kind == "mono":
        cfg = (
            "configs/hive-h1/monolithic-v3-aug.json"
            if data == "aug"
            else "configs/hive-h1/monolithic-v3.json"
        )
        run_id = f"{data}-mono-s{seed}"
        domain_args = ["--domain", "union", "--arm", "monolithic"]
    else:
        raise SystemExit(kind)
    cmd = [
        PY,
        str(TRAIN / "hive_h1_train.py"),
        "--config",
        str(TRAIN / cfg),
        "--run-id",
        run_id,
        "--init",
        str(INIT),
        "--v2-dir",
        str(V2),
        "--seed",
        str(seed),
        "--device",
        "cuda",
        *domain_args,
        *extra,
    ]
    _run(cmd, env)
    return run_id


def eval_val(kind, data, seed, run_id):
    env = dict(os.environ, PYTHONPATH=str(TRAIN))
    frozen_bio = ROOT / "data-gen" / "hive-v3" / "biology"
    frozen_th = ROOT / "data-gen" / "hive-v3" / "math-theory"
    out_dir = RUNS / "eval"
    if kind == "mono":
        domains = ["math", "biology"]
        ckpt = RUNS / run_id / "ckpt" / "best.pt"
        adapter = None
    else:
        domains = ["math" if kind.startswith("math") else "biology"]
        ckpt = None
        adapter = RUNS / run_id / "adapter.pt"
    for domain in domains:
        out = out_dir / f"{run_id}-{domain}-val.json"
        cmd = [
            PY,
            str(TRAIN / "hive_v3_eval.py"),
            "--base",
            str(INIT),
            "--v2-dir",
            str(V2),
            "--bio-dir",
            str(frozen_bio),
            "--theory-dir",
            str(frozen_th),
            "--domain",
            domain,
            "--arm",
            f"{data}-{kind}",
            "--seed",
            str(seed),
            "--splits",
            "val",
            "--out",
            str(out),
        ]
        if adapter:
            cmd += ["--adapter", str(adapter)]
        else:
            cmd += ["--monolithic-ckpt", str(ckpt)]
        _run(cmd, env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["levers", "final"], required=True)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.phase == "levers":
        jobs = [
            ("math-selective", "orig", 0, []),
            ("bio-selective", "orig", 0, []),
            ("math-selective", "aug", 0, []),
            ("bio-selective", "aug", 0, []),
            ("math-selective", "aug", 0, ["--lr", "5e-4", "--embed-lr", "5e-4"]),
            ("bio-selective", "aug", 0, ["--lr", "5e-4", "--embed-lr", "5e-4"]),
        ]
        results = []
        for kind, data, seed, extra in jobs:
            tag = "lowlr" if extra else "base"
            # train_one uses a fixed run id; encode lowlr in a second call path
            if extra:
                # custom run id via env isn't supported; call trainer directly
                env = dict(os.environ, CORTEX_RUNS_DIR=str(RUNS), PYTHONPATH=str(TRAIN))
                cfg = (
                    "configs/hive-h1/modular-math-v3-aug-rows.json"
                    if kind.startswith("math")
                    else "configs/hive-h1/modular-biology-v3-aug-rows.json"
                )
                run_id = f"aug-{kind}-lowlr-s{seed}"
                cmd = [
                    PY,
                    str(TRAIN / "hive_h1_train.py"),
                    "--config",
                    str(TRAIN / cfg),
                    "--run-id",
                    run_id,
                    "--init",
                    str(INIT),
                    "--v2-dir",
                    str(V2),
                    "--seed",
                    str(seed),
                    "--device",
                    "cuda",
                    "--domain",
                    "math" if kind.startswith("math") else "biology",
                    *extra,
                ]
                _run(cmd, env)
            else:
                run_id = train_one(kind, data, seed)
            eval_val(kind, data, seed, run_id)
            results.append({"kind": kind, "data": data, "tag": tag, "run": run_id})
        (RUNS / "levers.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"phase {args.phase} elapsed_s {time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
