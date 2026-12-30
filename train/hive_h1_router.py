"""Train the Hive H1 domain router head on frozen base features.

Uses the same math/biology train splits as the adapters, writes:
  runs/<run-id>/router_head.pt
  runs/<run-id>/domain_val.jsonl   (prompt, domain; for calibrate.py)
  runs/<run-id>/domain_test.jsonl  (prompt, domain; for eval)
  runs/<run-id>/router_metrics.jsonl, router_summary.json

With `include_other` (or --include-other) the head has three classes:
math, biology and other (base model, no adapter). The other class is trained on
the v2 train + augment-train prompts (arithmetic, codemode, facts, impossible
and augment families) and holds out a deterministic validation slice.

Calibrate afterwards with:
  python calibrate.py --domain-head runs/<run-id>/router_head.pt \
    --val runs/<run-id>/domain_val.jsonl --out runs/<run-id>/router_calibration.json
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch

from actions import load_model
from domain_router import (
    DOMAIN_IDS,
    DOMAINS,
    HEAD_DOMAINS,
    HEAD_IDS,
    extract_features,
    save_head,
    train_head,
)
from hive_h1_data import load_domain_data
from sft_format import read_jsonl

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))

DEFAULTS = {
    "init": str(ROOT / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    "include_other": False,
    "data": {
        "v2_dir": str(ROOT / "data-gen" / "out-v2"),
        "bio_dir": str(ROOT / "data-gen" / "out-bio"),
        "fraction": 1.0,
        "other_val_fraction": 0.2,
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


def _other_eval_sets(v2_dir: Path, external_test: Path) -> dict[str, list[str]]:
    out = {}
    v2_test = read_jsonl(v2_dir / "test.jsonl")
    out["arithmetic_codemode"] = [
        r["prompt"] for r in v2_test if r["family"] in ("aritmetica", "codemode")
    ]
    out["augment_val"] = [r["prompt"] for r in read_jsonl(v2_dir / "augment-val.jsonl")]
    if external_test.exists():
        out["external"] = [r["prompt"] for r in read_jsonl(external_test)]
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
    ap.add_argument("--include-other", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    if a.config:
        cfg = deep_update(cfg, json.loads(Path(a.config).read_text(encoding="utf-8")))
    for k in ("init",):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if a.include_other:
        cfg["include_other"] = True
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
    v2_dir = resolve_path(cfg["data"]["v2_dir"])
    data = load_domain_data(
        v2_dir,
        resolve_path(cfg["data"]["bio_dir"]),
        fraction=fraction,
        seed=data_seed,
    )

    include_other = bool(cfg.get("include_other"))

    def split_prompts(split):
        prompts, domains = [], []
        for d in DOMAINS:
            key = (
                f"{split}_theory_prompts"
                if (include_other and d == "math")
                else f"{split}_prompts"
            )
            for p in data[d][key]:
                prompts.append(p)
                domains.append(DOMAIN_IDS[d])
        return prompts, domains

    tr_prompts, tr_labels = split_prompts("train")
    va_prompts, va_labels = split_prompts("val")
    te_prompts, te_labels = split_prompts("test")

    n_domains = len(HEAD_DOMAINS) if include_other else len(DOMAINS)
    other_eval_sets = {}
    if include_other:
        other_rows = read_jsonl(v2_dir / "train.jsonl") + read_jsonl(
            v2_dir / "augment-train.jsonl"
        )
        other_prompts = [r["prompt"] for r in other_rows]
        rng = random.Random(data_seed)
        if fraction < 1.0:
            n = max(2, round(len(other_prompts) * fraction))
            other_prompts = [
                other_prompts[i]
                for i in sorted(rng.sample(range(len(other_prompts)), n))
            ]
        # Prompts already labeled math/bio in the same split must not also be
        # labeled other; drop them from other and dedupe other itself.
        train_forbidden = set(tr_prompts)
        val_forbidden = set(va_prompts)
        other_prompts = [
            p for p in dict.fromkeys(other_prompts) if p not in train_forbidden
        ]
        rng.shuffle(other_prompts)
        val_frac = float(cfg["data"].get("other_val_fraction", 0.2))
        n_other_val = max(1, round(len(other_prompts) * val_frac))
        other_val = [p for p in other_prompts[:n_other_val] if p not in val_forbidden]
        other_train = [
            p for p in other_prompts[n_other_val:] if p not in train_forbidden
        ]
        for name, prompts in (("train", tr_prompts), ("val", va_prompts)):
            if len(prompts) != len(set(prompts)):
                raise ValueError(f"duplicate prompts in {name} domain labels")
        other_id = HEAD_IDS["other"]
        tr_prompts = tr_prompts + other_train
        tr_labels = tr_labels + [other_id] * len(other_train)
        va_prompts = va_prompts + other_val
        va_labels = va_labels + [other_id] * len(other_val)
        other_eval_sets = _other_eval_sets(
            v2_dir, ROOT / "data-gen" / "external" / "examples.jsonl"
        )

    model, _, _ = load_model(str(resolve_path(cfg["init"])), device, extend=True)
    dtype = torch.bfloat16 if use_cuda else torch.float32
    t0 = time.time()
    with torch.no_grad():
        ac = dtype if use_cuda else None
        f_tr = extract_features(model, tr_prompts, device, autocast=ac)
        f_va = extract_features(model, va_prompts, device, autocast=ac)
        f_te = extract_features(model, te_prompts, device, autocast=ac)
        f_other = {}
        if include_other:
            for name, prompts in other_eval_sets.items():
                f_other[name] = extract_features(model, prompts, device, autocast=ac)
    hidden = int(f_tr.size(1))
    print(
        f"features: train={len(tr_prompts)} val={len(va_prompts)} test={len(te_prompts)} dim={hidden} "
        f"classes={n_domains} ({time.time() - t0:.1f}s)",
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
        n_domains=n_domains,
        log=log,
    )
    head = res["head"]
    with torch.no_grad():
        te_logits = head(f_te.to(device)).float().cpu()
        te_acc = (te_logits.argmax(-1) == torch.tensor(te_labels)).float().mean().item()
        other_metrics = {}
        if include_other:
            for name, feat in f_other.items():
                logits = head(feat.to(device)).float().cpu()
                pred = logits.argmax(-1)
                other_metrics[name] = {
                    "n": int(len(pred)),
                    "other_rate": float((pred == 2).float().mean().item()),
                }
    metric_f.close()

    save_head(
        out / "router_head.pt",
        head.cpu(),
        base=str(resolve_path(cfg["init"])),
        hidden_size=hidden,
        n_domains=n_domains,
        seed=seed,
        extra={
            "fraction": fraction,
            "dataset_seed": data_seed,
            "train_steps": int(tr["max_steps"]),
            "include_other": include_other,
            "n_train": len(tr_prompts),
            "n_val": len(va_prompts),
            "n_test": len(te_prompts),
            "val_acc": res["best_val_acc"],
            "test_acc": te_acc,
            "best_step": res["best_step"],
        },
    )

    names = HEAD_DOMAINS if include_other else DOMAINS

    def dump_domain_rows(path, prompts, labels):
        lines = [
            json.dumps({"prompt": p, "domain": names[y]}, ensure_ascii=False)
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
        "include_other": include_other,
        "n_domains": n_domains,
        "n_train": len(tr_prompts),
        "n_val": len(va_prompts),
        "n_test": len(te_prompts),
        "hidden_size": hidden,
        "best_step": res["best_step"],
        "best_val_loss": res["best_val_loss"],
        "best_val_acc": res["best_val_acc"],
        "test_acc": te_acc,
        "elapsed_s": round(time.time() - t0, 2),
        "n_trainable": hidden * n_domains + n_domains,
    }
    if include_other:
        summary["other_eval"] = {
            name: {"n": m["n"], "other_rate": m["other_rate"]}
            for name, m in other_metrics.items()
        }
    (out / "router_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"-> {out / 'router_head.pt'}", flush=True)


if __name__ == "__main__":
    main()
