"""Train the Hive H1 domain router head on frozen base features.

Uses the same math/biology train splits as the adapters, writes:
  runs/<run-id>/router_head.pt
  runs/<run-id>/domain_val.jsonl   (prompt, domain; for calibrate.py)
  runs/<run-id>/domain_test.jsonl  (prompt, domain; for eval)
  runs/<run-id>/router_metrics.jsonl, router_summary.json

Calibrate afterwards with:
  python calibrate.py --domain-head runs/<run-id>/router_head.pt \
    --val runs/<run-id>/domain_val.jsonl --out runs/<run-id>/router_calibration.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from actions import load_model
from domain_router import (
    DOMAIN_IDS,
    extract_features,
    save_head,
    train_head,
)
from hive_h1_data import load_domain_data

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))

DEFAULTS = {
    "init": str(ROOT / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    "data": {
        "v2_dir": str(ROOT / "data-gen" / "out-v2"),
        "bio_dir": str(ROOT / "data-gen" / "out-bio"),
        "fraction": 1.0,
    },
    "train": {
        "max_steps": 300,
        "batch_size": 64,
        "lr": 1e-2,
        "weight_decay": 0.01,
        "seed": 0,
    },
}


def deep_update(base: dict, extra: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--init")
    ap.add_argument("--v2-dir")
    ap.add_argument("--bio-dir")
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--dataset-seed", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    if a.config:
        cfg = deep_update(cfg, json.loads(Path(a.config).read_text(encoding="utf-8")))
    for k in ("init",):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    for k in ("v2_dir", "bio_dir", "fraction"):
        v = getattr(a, k)
        if v is not None:
            cfg["data"][k] = v
    for k in ("seed", "max_steps", "batch_size", "lr"):
        v = getattr(a, k)
        if v is not None:
            cfg["train"][k] = v
    if a.dataset_seed is not None:
        cfg["data"]["dataset_seed"] = a.dataset_seed
    if a.device:
        cfg["device"] = a.device
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    tr = cfg["train"]
    seed = int(tr["seed"])
    torch.manual_seed(seed)
    fraction = float(cfg["data"].get("fraction", 1.0))
    data_seed = int(cfg["data"].get("dataset_seed", seed))

    def resolve_path(p):
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    out = RUNS_DIR / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    data = load_domain_data(
        resolve_path(cfg["data"]["v2_dir"]),
        resolve_path(cfg["data"]["bio_dir"]),
        fraction=fraction,
        seed=data_seed,
    )

    def split_prompts(split):
        prompts, domains = [], []
        for d in ("math", "biology"):
            for p in data[d][f"{split}_prompts"]:
                prompts.append(p)
                domains.append(DOMAIN_IDS[d])
        return prompts, domains

    tr_prompts, tr_labels = split_prompts("train")
    va_prompts, va_labels = split_prompts("val")
    te_prompts, te_labels = split_prompts("test")

    model, _, _ = load_model(str(resolve_path(cfg["init"])), device, extend=True)
    dtype = torch.bfloat16 if use_cuda else torch.float32
    t0 = time.time()
    with torch.no_grad():
        ac = dtype if use_cuda else None
        f_tr = extract_features(model, tr_prompts, device, autocast=ac)
        f_va = extract_features(model, va_prompts, device, autocast=ac)
        f_te = extract_features(model, te_prompts, device, autocast=ac)
    hidden = int(f_tr.size(1))
    print(
        f"features: train={len(tr_prompts)} val={len(va_prompts)} test={len(te_prompts)} dim={hidden} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    metric_f = open(out / "router_metrics.jsonl", "w", buffering=1)

    def log(**kw):
        metric_f.write(json.dumps({"run": a.run_id, "t": time.time(), **kw}) + "\n")

    res = train_head(
        f_tr,
        torch.tensor(tr_labels),
        f_va,
        torch.tensor(va_labels),
        hidden_size=hidden,
        steps=int(tr["max_steps"]),
        batch=int(tr["batch_size"]),
        lr=float(tr["lr"]),
        weight_decay=float(tr.get("weight_decay", 0.01)),
        seed=seed,
        device=device,
        log=log,
    )
    head = res["head"]
    with torch.no_grad():
        te_logits = head(f_te.to(device)).float().cpu()
        te_acc = (te_logits.argmax(-1) == torch.tensor(te_labels)).float().mean().item()
    metric_f.close()

    save_head(
        out / "router_head.pt",
        head.cpu(),
        base=str(resolve_path(cfg["init"])),
        hidden_size=hidden,
        seed=seed,
        extra={
            "fraction": fraction,
            "dataset_seed": data_seed,
            "train_steps": int(tr["max_steps"]),
            "n_train": len(tr_prompts),
            "n_val": len(va_prompts),
            "n_test": len(te_prompts),
            "val_acc": res["best_val_acc"],
            "test_acc": te_acc,
            "best_step": res["best_step"],
        },
    )

    def dump_domain_rows(path, prompts, labels):
        lines = [
            json.dumps(
                {"prompt": p, "domain": "math" if y == 0 else "biology"},
                ensure_ascii=False,
            )
            for p, y in zip(prompts, labels)
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dump_domain_rows(out / "domain_val.jsonl", va_prompts, va_labels)
    dump_domain_rows(out / "domain_test.jsonl", te_prompts, te_labels)
    summary = {
        "run": a.run_id,
        "init": str(resolve_path(cfg["init"]).resolve()),
        "seed": seed,
        "fraction": fraction,
        "n_train": len(tr_prompts),
        "n_val": len(va_prompts),
        "n_test": len(te_prompts),
        "hidden_size": hidden,
        "best_step": res["best_step"],
        "best_val_loss": res["best_val_loss"],
        "best_val_acc": res["best_val_acc"],
        "test_acc": te_acc,
        "elapsed_s": round(time.time() - t0, 2),
        "n_trainable": hidden * 2 + 2,
    }
    (out / "router_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"-> {out / 'router_head.pt'}", flush=True)


if __name__ == "__main__":
    main()
