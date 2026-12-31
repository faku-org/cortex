"""Back-to-back Hive trainer benchmark: legacy vs fast path.

Reports optimizer steps/s, padded tokens/s, real unpadded tokens/s, wall time
and peak VRAM for math selective, biology selective and monolithic.
"""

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

ARMS = {
    "math-selective": {
        "config": TRAIN / "configs" / "hive-h1" / "modular-math-v3-rows.json",
        "extra": ["--domain", "math"],
    },
    "bio-selective": {
        "config": TRAIN / "configs" / "hive-h1" / "modular-biology-v3-rows.json",
        "extra": ["--domain", "biology"],
    },
    "monolithic": {
        "config": TRAIN / "configs" / "hive-h1" / "monolithic-v3.json",
        "extra": ["--domain", "union", "--arm", "monolithic"],
    },
}


def _run_arm(name, path, steps, warmup, runs_dir, init, v2_dir):
    spec = ARMS[name]
    run_id = f"bench-{name}-{path}"
    out = Path(runs_dir) / run_id
    if out.exists():
        for p in out.rglob("*"):
            if p.is_file():
                p.unlink()
    cmd = [
        PY,
        str(TRAIN / "hive_h1_train.py"),
        "--config",
        str(spec["config"]),
        "--run-id",
        run_id,
        "--init",
        str(init),
        "--v2-dir",
        str(v2_dir),
        "--bio-dir",
        str(ROOT / "data-gen" / "hive-v3" / "biology"),
        "--theory-dir",
        str(ROOT / "data-gen" / "hive-v3" / "math-theory"),
        "--max-steps",
        str(steps),
        "--eval-interval",
        str(steps + 1),
        "--ckpt-interval",
        str(steps + 1),
        "--device",
        "cuda",
        *spec["extra"],
    ]
    if path == "legacy":
        cmd.append("--legacy-trainer")
        cmd.append("--no-compile")
    env = dict(os.environ, CORTEX_RUNS_DIR=str(runs_dir), PYTHONPATH=str(TRAIN))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=TRAIN, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(
            f"{name} {path} failed\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    metrics = [
        json.loads(line)
        for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    timed = [m for m in metrics if m.get("split") == "train" and m["step"] > warmup]
    warm = [m for m in metrics if m.get("split") == "train" and m["step"] == warmup]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if not timed or not warm:
        raise SystemExit(f"no timed steps for {run_id}")
    elapsed = timed[-1]["elapsed_s"] - warm[0]["elapsed_s"]
    steps_s = len(timed) / max(elapsed, 1e-6)
    pad_tps = sum(m["tokens_per_s"] for m in timed) / len(timed)
    real_tps = sum(m.get("real_tokens_per_s", 0.0) for m in timed) / len(timed)
    return {
        "arm": name,
        "path": path,
        "steps": steps,
        "warmup": warmup,
        "timed_steps": len(timed),
        "steps_per_s": steps_s,
        "padded_tokens_per_s": pad_tps,
        "real_tokens_per_s": real_tps,
        "wall_s": wall,
        "train_elapsed_s": summary["elapsed_s"],
        "peak_vram_gb": summary["peak_vram_gb"],
        "pad_to": summary.get("pad_to"),
        "compile": summary.get("compile"),
        "mean_step_loss_tail": timed[-1]["loss"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument(
        "--runs-dir",
        default=str(MAIN / "runs" / "hive-v3-gen" / "bench"),
    )
    ap.add_argument(
        "--init",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    )
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--out", default=str(MAIN / "runs" / "hive-v3-gen" / "bench.json"))
    args = ap.parse_args()
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("math-selective", "bio-selective", "monolithic"):
        for path in ("legacy", "fast"):
            print(f"=== {name} {path}", flush=True)
            row = _run_arm(
                name, path, args.steps, args.warmup, args.runs_dir, args.init, args.v2_dir
            )
            print(json.dumps(row), flush=True)
            rows.append(row)
    report = {"steps": args.steps, "warmup": args.warmup, "rows": rows}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
