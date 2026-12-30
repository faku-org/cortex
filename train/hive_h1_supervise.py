"""Auto-resume wrapper for Hive H1 training commands.

Runs a training subprocess; if it exits non-zero and a last checkpoint exists,
retries by appending --resume (up to --max-retries). Logs every attempt.

Usage:
  python hive_h1_supervise.py --max-retries 5 -- <python> <script> --run-id <id> ...
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--wait-s", type=float, default=5.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("missing command after --")
    if Path(cmd[0]).exists():
        cmd[0] = str(Path(cmd[0]).resolve())
    run_id = None
    for i, tok in enumerate(cmd):
        if tok == "--run-id" and i + 1 < len(cmd):
            run_id = cmd[i + 1]
    runs_dir = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))
    attempt = 0
    cur = list(cmd)
    while True:
        attempt += 1
        print(f"[supervise] attempt {attempt}: {' '.join(cur)}", flush=True)
        ok = subprocess.run(cur).returncode == 0
        if ok:
            print(f"[supervise] completed on attempt {attempt}", flush=True)
            return
        if attempt > a.max_retries:
            print(f"[supervise] giving up after {attempt} attempts", flush=True)
            sys.exit(1)
        has_ckpt = bool(run_id) and (runs_dir / run_id / "ckpt" / "last.pt").exists()
        if has_ckpt and "--resume" not in cur:
            cur = cur + ["--resume"]
        elif not has_ckpt:
            print(
                "[supervise] no last.pt yet; retrying without --resume",
                flush=True,
            )
        time.sleep(a.wait_s)


if __name__ == "__main__":
    main()
