"""Ajusta la confianza del resultado final sobre dev y escribe result_calibration.json (#32).

Uso (desde train/):
  PYTHONPATH=. .venv/Scripts/python.exe calibrate_result.py --ckpt ../runs/<id>/ckpt/best.pt \
      --val ../data-gen/out-v2/val.jsonl --val ../data-gen/out-v2/augment-val.jsonl

Corre el runtime completo (verify.ts) sobre cada dev y ajusta la logistica de `result_cal.py`.
"""

import argparse
import json
from pathlib import Path

import torch

from eval_router import evaluate
from result_cal import fit_result_calibrator
from runtime import load_router
from sft_format import GEN_OUT, load_graph, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--val",
        action="append",
        default=[],
        help="jsonl de desarrollo; repetible (default: out-v2/val.jsonl)",
    )
    ap.add_argument("--graph", default=str(GEN_OUT / "graph.json"))
    ap.add_argument("--out", help="default: <run>/result_calibration.json")
    ap.add_argument(
        "--save-rows", help="opcional: guarda las filas dev usadas (features + ok)"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()
    nodes = load_graph(a.graph)
    gb = {n["id"]: n for n in nodes}
    router = load_router(ckpt, a.device, graph=nodes)
    vals = [Path(v) for v in (a.val or [str(GEN_OUT / "val.jsonl")])]
    rows = []
    for v in vals:
        ex = read_jsonl(v)
        rep = evaluate(router, ex, "router", gb)
        print(
            f"  dev {v.name}: n={rep['overall']['n']} ok={rep['overall']['accuracy']:.3f}",
            flush=True,
        )
        rows += rep["results"]
    if a.save_rows:
        keep = [
            "id",
            "family",
            "pred",
            "conf",
            "probs",
            "ok",
            "not_found",
            "invalid_script",
            "exec_error",
        ]
        Path(a.save_rows).write_text(
            json.dumps([{k: r.get(k) for k in keep} for r in rows], ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
    cal = fit_result_calibrator(rows)
    out = Path(a.out) if a.out else ckpt.parent.parent / "result_calibration.json"
    out.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(json.dumps(cal, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
