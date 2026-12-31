"""Hive H1 trainer: modular LoRA adapters vs monolithic full fine-tune.

Modular arm (per domain):
  frozen shared 124M base + LoRA adapter trained only on that domain data.
  Saves runs/<run-id>/adapter.pt (best val), adapter-last.pt and checkpoints
  every --ckpt-interval steps with resume state in ckpt/last.pt.

Monolithic arm:
  full fine-tune of the same base on the union of math + biology data with the
  same optimizer steps and tokens seen as the two modular adapters combined.

Usage:
  python hive_h1_train.py --config configs/hive-h1/modular-math.json --run-id <id>
  python hive_h1_train.py --config configs/hive-h1/modular-math.json --run-id <id> --resume
  python hive_h1_train.py --config configs/hive-h1/monolithic.json --run-id <id>
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import EOT, init_special_rows, load_model
from adapter import (
    DEFAULT_TARGETS,
    add_lora,
    load_adapter_state,
    lora_state_dict,
    save_adapter,
)
from hive_fast import merged_microbatch_loss, pack_sample, static_pad_len
from hive_h1_data import load_domain_data
from selective_wte import (
    BASE_PARAM_COUNT,
    SELECT_MODES,
    assert_unselected_unchanged,
    attach_selective_rows,
    select_row_ids,
    unfreeze_full_wte,
    wte_payload,
)
from sft import weighted_loss
from sft_format import to_xy
from train import atomic_save, lr_at, truncate_metrics

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))

DEFAULTS = {
    "arm": "modular",
    "domain": "math",
    "init": str(ROOT / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    "data": {
        "v2_dir": str(ROOT / "data-gen" / "out-v2"),
        "bio_dir": str(ROOT / "data-gen" / "out-bio"),
        "theory_dir": None,
        "train_phrasings": None,
        "fraction": 1.0,
        "theory_train_limit": None,
    },
    "lora": {
        "rank": 8,
        "alpha": 16.0,
        "dropout": 0.0,
        "targets": list(DEFAULT_TARGETS),
    },
    "train": {
        "max_steps": 300,
        "batch_size": 8,
        "grad_accum": 2,
        "lr": 5e-4,
        "min_lr": 5e-5,
        "warmup_steps": 20,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "max_len": 128,
        "action_weight": 2.0,
        "copy_weight": 1.0,
        "theory_ratio": 0.5,
        "eval_interval": 50,
        "ckpt_interval": 100,
        "seed": 0,
        "dtype": "bfloat16",
        "compile": False,
    },
    "embed": {
        "mode": "none",
        "select": "theory-targets",
        "lr": 5e-5,
        "min_lr": 5e-6,
    },
    "trainer": {
        "path": "fast",
        "compile": True,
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


def collate_fixed(samples, max_len, action_weight, device, copy_weight=1.0):
    """Collate to a fixed max_len so every optimizer step sees identical token count."""
    rows = [to_xy(s, max_len, action_weight, copy_weight) for s in samples]
    X, Y, W = [], [], []
    for x, y, w in rows:
        pad = max_len - len(x)
        X.append(x + [EOT] * pad)
        Y.append(y + [0] * pad)
        W.append(w + [0.0] * pad)
    return (
        torch.tensor(X, device=device),
        torch.tensor(Y, device=device),
        torch.tensor(W, device=device),
    )


def load_config(args) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if args.config:
        cfg = deep_update(
            cfg, json.loads(Path(args.config).read_text(encoding="utf-8"))
        )
    cli = {
        "arm": args.arm,
        "domain": args.domain,
        "init": args.init,
        "data": {
            k: v
            for k, v in {
                "v2_dir": args.v2_dir,
                "bio_dir": args.bio_dir,
                "theory_dir": args.theory_dir,
                "train_phrasings": args.train_phrasings,
                "fraction": args.fraction,
                "theory_train_limit": args.theory_train_limit,
            }.items()
            if v is not None
        },
        "lora": {
            k: v
            for k, v in {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "targets": args.lora_targets,
            }.items()
            if v is not None
        },
        "embed": {
            k: v
            for k, v in {
                "mode": args.embed_mode,
                "select": args.row_select,
                "lr": args.embed_lr,
                "min_lr": args.embed_min_lr,
            }.items()
            if v is not None
        },
        "train": {
            k: v
            for k, v in {
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "weight_decay": args.weight_decay,
                "grad_clip": args.grad_clip,
                "max_len": args.max_len,
                "action_weight": args.action_weight,
                "copy_weight": args.copy_weight,
                "theory_ratio": args.theory_ratio,
                "eval_interval": args.eval_interval,
                "ckpt_interval": args.ckpt_interval,
                "seed": args.seed,
                "compile": args.compile_override,
            }.items()
            if v is not None
        },
    }
    cli = {
        k: v for k, v in cli.items() if v is not None and (not isinstance(v, dict) or v)
    }
    cfg = deep_update(cfg, cli)
    if args.legacy_trainer:
        cfg["trainer"] = {"path": "legacy", "compile": False}
    if args.device:
        cfg["device"] = args.device
    if args.dataset_seed is not None:
        cfg["data"]["dataset_seed"] = args.dataset_seed
    return cfg


def make_draw(cfg: dict, data: dict, rng: random.Random):
    arm, domain = cfg["arm"], cfg["domain"]
    theory_ratio = cfg["train"]["theory_ratio"]
    if arm == "modular":
        dom = data[domain]

        def draw():
            pools = dom["train_pools"]
            if len(pools) == 1:
                return rng.choice(pools[0][1])
            name = rng.choices(
                ["theory", "arithmetic"], weights=[theory_ratio, 1 - theory_ratio]
            )[0]
            return rng.choice(dict(pools)[name])

        return draw
    if arm == "monolithic":
        if domain not in ("union", "all"):
            raise SystemExit("monolithic arm requires --domain union")

        def draw():
            d = "math" if rng.random() < 0.5 else "biology"
            dom = data[d]
            pools = dom["train_pools"]
            if len(pools) == 1:
                return rng.choice(pools[0][1])
            name = rng.choices(
                ["theory", "arithmetic"], weights=[theory_ratio, 1 - theory_ratio]
            )[0]
            return rng.choice(dict(pools)[name])

        return draw
    raise SystemExit(f"unknown arm: {arm}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--run-id")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm", choices=["modular", "monolithic"])
    ap.add_argument("--domain", choices=["math", "biology", "union"])
    ap.add_argument("--init")
    ap.add_argument("--v2-dir")
    ap.add_argument("--bio-dir")
    ap.add_argument("--theory-dir")
    ap.add_argument("--train-phrasings", type=int)
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--theory-train-limit", type=int)
    ap.add_argument("--dataset-seed", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--min-lr", type=float)
    ap.add_argument("--warmup-steps", type=int)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--grad-clip", type=float)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--action-weight", type=float)
    ap.add_argument("--copy-weight", type=float)
    ap.add_argument("--theory-ratio", type=float)
    ap.add_argument("--eval-interval", type=int)
    ap.add_argument("--ckpt-interval", type=int)
    ap.add_argument("--lora-rank", type=int)
    ap.add_argument("--lora-alpha", type=float)
    ap.add_argument("--lora-dropout", type=float)
    ap.add_argument("--lora-targets", nargs="+")
    ap.add_argument("--embed-mode", choices=["none", "selective", "full"])
    ap.add_argument("--row-select", choices=list(SELECT_MODES))
    ap.add_argument("--embed-lr", type=float)
    ap.add_argument("--embed-min-lr", type=float)
    ap.add_argument("--compile", dest="compile_override", action="store_true")
    ap.add_argument("--no-compile", dest="compile_override", action="store_false")
    ap.set_defaults(compile_override=None)
    ap.add_argument("--legacy-trainer", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    run_id = a.run_id
    if not run_id:
        raise SystemExit("--run-id required")
    out = RUNS_DIR / run_id
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    resume_ck = None
    if a.resume:
        p = out / "ckpt" / "last.pt"
        if not p.exists():
            raise SystemExit(f"--resume requires {p}")
        resume_ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = deep_update(DEFAULTS, resume_ck["config"])
        if a.config:
            cfg = deep_update(
                cfg, json.loads(Path(a.config).read_text(encoding="utf-8"))
            )
        if a.max_steps is not None:
            cfg["train"]["max_steps"] = a.max_steps
        if a.compile_override is False:
            cfg["train"]["compile"] = False
            cfg.setdefault("trainer", {})["compile"] = False
        if a.compile_override is True:
            cfg["train"]["compile"] = True
            cfg.setdefault("trainer", {})["compile"] = True
        if a.legacy_trainer:
            cfg["trainer"] = {"path": "legacy", "compile": False}
        if a.device:
            cfg["device"] = a.device
    else:
        cfg = load_config(a)

    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    tr = cfg["train"]
    trainer_cfg = cfg.get("trainer") or {"path": "fast", "compile": True}
    trainer_path = trainer_cfg.get("path", "fast")
    if trainer_path not in ("fast", "legacy"):
        raise SystemExit(f"unknown trainer path: {trainer_path}")
    arm = cfg["arm"]
    domain = cfg["domain"]
    if arm == "modular" and domain not in ("math", "biology"):
        raise SystemExit("modular arm requires --domain math or --domain biology")
    if arm == "monolithic" and domain not in ("union", "all"):
        raise SystemExit("monolithic arm requires --domain union")

    seed = int(tr["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    def resolve_path(p):
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    fraction = float(cfg["data"].get("fraction", 1.0))
    data_seed = int(cfg["data"].get("dataset_seed", seed))
    theory_train_limit = cfg["data"].get("theory_train_limit")
    theory_dir = cfg["data"].get("theory_dir")
    train_phrasings = cfg["data"].get("train_phrasings")
    data = load_domain_data(
        resolve_path(cfg["data"]["v2_dir"]),
        resolve_path(cfg["data"]["bio_dir"]),
        fraction=fraction,
        seed=data_seed,
        theory_train_limit=theory_train_limit,
        theory_dir=resolve_path(theory_dir) if theory_dir else None,
        train_phrasings=train_phrasings,
    )
    draw = make_draw(cfg, data, rng)

    model, base_cfg, _ = load_model(str(resolve_path(cfg["init"])), device, extend=True)
    if "sft" not in base_cfg:
        init_special_rows(model)
    embed_cfg = cfg.get("embed") or {"mode": "none"}
    embed_mode = embed_cfg.get("mode", "none") if arm == "modular" else "none"
    row_ids = None
    frozen_wte = model.wte.weight.detach().clone()
    if arm == "modular":
        lcfg = cfg["lora"]
        add_lora(
            model,
            rank=int(lcfg["rank"]),
            alpha=float(lcfg["alpha"]),
            dropout=float(lcfg["dropout"]),
            targets=tuple(lcfg["targets"]),
        )
        if embed_mode == "selective":
            row_ids = select_row_ids(data, embed_cfg.get("select", "theory-targets"))
            attach_selective_rows(model, row_ids, efficient=(trainer_path == "fast"))
        elif embed_mode == "full":
            unfreeze_full_wte(model)
        elif embed_mode != "none":
            raise SystemExit(f"unknown embed mode: {embed_mode}")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    n_row_params = 0
    if embed_mode == "selective":
        n_row_params = int(model.selective_rows.rows.numel())
    elif embed_mode == "full":
        n_row_params = int(model.wte.weight.numel())

    T = int(tr["max_len"])
    tokens_per_step = int(tr["batch_size"]) * int(tr["grad_accum"]) * T
    train_part = model if n_trainable else model
    params = [p for p in train_part.parameters() if p.requires_grad]
    lora_params = [
        p
        for n, p in train_part.named_parameters()
        if p.requires_grad and ".lora_" in n
    ]
    embed_params = [
        p
        for n, p in train_part.named_parameters()
        if p.requires_grad and ".lora_" not in n
    ]
    if arm == "modular" and embed_mode != "none":
        decay = [p for p in lora_params if p.dim() >= 2]
        nodecay = [p for p in lora_params if p.dim() < 2]
        groups = []
        if decay:
            groups.append(
                {
                    "params": decay,
                    "weight_decay": float(tr["weight_decay"]),
                    "base_lr": float(tr["lr"]),
                    "base_min_lr": float(tr["min_lr"]),
                }
            )
        if nodecay:
            groups.append(
                {
                    "params": nodecay,
                    "weight_decay": 0.0,
                    "base_lr": float(tr["lr"]),
                    "base_min_lr": float(tr["min_lr"]),
                }
            )
        if embed_params:
            groups.append(
                {
                    "params": embed_params,
                    "weight_decay": float(tr["weight_decay"]),
                    "base_lr": float(embed_cfg.get("lr", 5e-5)),
                    "base_min_lr": float(embed_cfg.get("min_lr", 5e-6)),
                }
            )
        opt = torch.optim.AdamW(
            groups, lr=float(tr["lr"]), betas=(0.9, 0.95), fused=use_cuda
        )
    else:
        decay = [p for p in params if p.dim() >= 2]
        nodecay = [p for p in params if p.dim() < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": float(tr["weight_decay"])},
                {"params": nodecay, "weight_decay": 0.0},
            ],
            lr=float(tr["lr"]),
            betas=(0.9, 0.95),
            fused=use_cuda,
        )

    start, best_val, best_step = 1, float("inf"), 0
    if resume_ck is not None:
        if arm == "modular":
            load_adapter_state(model, resume_ck["model"])
            extra = resume_ck.get("wte")
            if extra is not None:
                if extra["mode"] == "selective":
                    model.selective_rows.rows.data.copy_(
                        extra["weight"].to(
                            device=model.selective_rows.rows.device,
                            dtype=model.selective_rows.rows.dtype,
                        )
                    )
                elif extra["mode"] == "full":
                    model.wte.weight.data.copy_(
                        extra["weight"].to(
                            device=model.wte.weight.device, dtype=model.wte.weight.dtype
                        )
                    )
                else:
                    raise SystemExit(f"unknown resume wte mode: {extra['mode']}")
        else:
            model.load_state_dict(resume_ck["model"])
        opt.load_state_dict(resume_ck["opt"])
        rng.setstate(resume_ck["rng"])
        start = int(resume_ck["step"]) + 1
        best_val = float(resume_ck["best_val"])
        best_step = int(resume_ck.get("best_step", 0))
        truncate_metrics(out / "metrics.jsonl", int(resume_ck["step"]))
        print(f"resume from step {resume_ck['step']} (best {best_val:.4f})", flush=True)

    cfg_out = {
        "run": run_id,
        "arm": arm,
        "domain": domain,
        "init": str(resolve_path(cfg["init"]).resolve()),
        "model": base_cfg["model"],
        "data": {
            **cfg["data"],
            "fraction": fraction,
            "dataset_seed": data_seed,
            "theory_train_limit": theory_train_limit,
        },
        "lora": cfg["lora"] if arm == "modular" else None,
        "embed": embed_cfg if arm == "modular" else None,
        "n_selected_rows": 0 if row_ids is None else len(row_ids),
        "train": tr,
        "trainer": {
            "path": trainer_path,
            "compile": bool(trainer_cfg.get("compile", trainer_path == "fast")),
        },
        "tokens_per_step": tokens_per_step,
        "n_trainable": n_trainable,
        "n_row_params": n_row_params,
        "n_total_params": n_total,
        "n_base_params": BASE_PARAM_COUNT,
        "trainable_share_of_base": n_trainable / BASE_PARAM_COUNT,
        "device": device,
    }
    (out / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
    print(
        f"run={run_id} arm={arm} domain={domain} seed={seed} frac={fraction} "
        f"trainable={n_trainable:,}/{n_total:,} tokens/step={tokens_per_step:,}",
        flush=True,
    )

    raw_model = model
    use_compile = bool(tr.get("compile"))
    if trainer_path == "fast" and use_cuda and trainer_cfg.get("compile", True):
        use_compile = True
    if a.compile_override is False:
        use_compile = False
    if a.compile_override is True:
        use_compile = True
    if use_compile:
        model = torch.compile(model)
    cfg_out["trainer"]["compile"] = bool(use_compile)

    packed_rows = {}
    pad_to = T
    if trainer_path == "fast":
        packed_lists = []
        for dom in data.values():
            for _, samples in dom["train_pools"]:
                for sample in samples:
                    row = pack_sample(
                        sample,
                        T,
                        float(tr["action_weight"]),
                        float(tr["copy_weight"]),
                    )
                    packed_rows[id(sample)] = row
                    packed_lists.append(row)
        for dom in data.values():
            for samples in dom["val_parts"].values():
                for sample in samples:
                    packed_lists.append(
                        pack_sample(
                            sample,
                            T,
                            float(tr["action_weight"]),
                            float(tr["copy_weight"]),
                        )
                    )
        pad_to = static_pad_len(packed_lists, T)
        cfg_out["pad_to"] = pad_to
    (out / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    f = open(out / "metrics.jsonl", "a", buffering=1)

    def log(**kw):
        f.write(json.dumps({"run": run_id, "t": time.time(), **kw}) + "\n")

    def domain_val_loss(dom_name, batch_size):
        dom = data[dom_name]
        parts = {}
        eval_model = raw_model
        eval_len = pad_to if trainer_path == "fast" else T
        for name, samples in dom["val_parts"].items():
            eval_model.eval()
            tot, wsum = 0.0, 0.0
            with torch.no_grad():
                for i in range(0, len(samples), batch_size):
                    x, y, w = collate_fixed(
                        samples[i : i + batch_size], eval_len, 1.0, device
                    )
                    with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                        logits, _ = eval_model(x)
                    ce = F.cross_entropy(
                        logits.float().view(-1, logits.size(-1)),
                        y.view(-1),
                        reduction="none",
                    ).view_as(w)
                    tot += (ce * w).sum().item()
                    wsum += w.sum().item()
            parts[name] = tot / max(wsum, 1.0)
        return parts

    dtype = torch.bfloat16 if use_cuda else torch.float32
    bs_eval = int(tr["batch_size"])

    def evaluate():
        if arm == "modular":
            parts = domain_val_loss(domain, bs_eval)
            metric = sum(parts.values()) / len(parts)
            return metric, parts
        mp = domain_val_loss("math", bs_eval)
        bp = domain_val_loss("biology", bs_eval)
        parts = {f"math/{k}": v for k, v in mp.items()}
        parts.update({f"biology/{k}": v for k, v in bp.items()})
        return 0.5 * (sum(mp.values()) / len(mp) + bp["biology"]), parts

    def adapter_meta(step, metric):
        lcfg = cfg["lora"]
        return {
            "domain": domain,
            "base": str(resolve_path(cfg["init"]).resolve()),
            "rank": int(lcfg["rank"]),
            "alpha": float(lcfg["alpha"]),
            "targets": list(lcfg["targets"]),
            "dropout": float(lcfg["dropout"]),
            "data_dir": str(ROOT / "data-gen"),
            "theory_ratio": float(tr["theory_ratio"]),
            "embed_mode": embed_mode,
            "row_select": embed_cfg.get("select") if embed_mode == "selective" else None,
            "n_selected_rows": 0 if row_ids is None else len(row_ids),
            "steps": step,
            "seed": seed,
            "val": metric,
            "format": "P <|answer|> T <|end|> | P <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>",
        }

    def save_last(step, best_val, best_step):
        state = (
            lora_state_dict(raw_model) if arm == "modular" else raw_model.state_dict()
        )
        atomic_save(
            {
                "model": state,
                "wte": wte_payload(raw_model) if arm == "modular" else None,
                "opt": opt.state_dict(),
                "step": step,
                "best_val": best_val,
                "best_step": best_step,
                "rng": rng.getstate(),
                "config": cfg_out,
            },
            out / "ckpt" / "last.pt",
        )
        if arm == "modular":
            save_adapter(
                raw_model, out / "adapter-last.pt", adapter_meta(step, best_val)
            )

    if resume_ck is None and "metrics.jsonl" in [p.name for p in out.iterdir()]:
        (out / "metrics.jsonl").write_text("", encoding="utf-8")

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    if resume_ck is not None:
        t_start -= float(resume_ck.get("elapsed_s", 0.0))
    last_eval_step = start - 1
    for step in range(start, int(tr["max_steps"]) + 1):
        lr = lr_at(
            step - 1,
            {
                "warmup_steps": int(tr["warmup_steps"]),
                "max_steps": int(tr["max_steps"]),
                "lr": float(tr["lr"]),
                "min_lr": float(tr["min_lr"]),
            },
        )
        for g in opt.param_groups:
            g["lr"] = lr_at(
                step - 1,
                {
                    "warmup_steps": int(tr["warmup_steps"]),
                    "max_steps": int(tr["max_steps"]),
                    "lr": float(g.get("base_lr", tr["lr"])),
                    "min_lr": float(g.get("base_min_lr", tr["min_lr"])),
                },
            )
        model.train()
        t0 = time.perf_counter()
        tot, ntok, nreal = 0.0, 0, 0
        if trainer_path == "legacy":
            for _ in range(int(tr["grad_accum"])):
                samples = [draw() for _ in range(int(tr["batch_size"]))]
                x, y, w = collate_fixed(
                    samples, T, float(tr["action_weight"]), device, float(tr["copy_weight"])
                )
                with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                    logits, _ = model(x)
                loss = weighted_loss(logits, y, w) / int(tr["grad_accum"])
                loss.backward()
                tot += loss.item()
                ntok += x.numel()
                nreal += sum(len(to_xy(s, T, float(tr["action_weight"]), float(tr["copy_weight"]))[0]) for s in samples)
        else:
            micro_rows = []
            for _ in range(int(tr["grad_accum"])):
                samples = [draw() for _ in range(int(tr["batch_size"]))]
                micro_rows.append([packed_rows[id(s)] for s in samples])
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                loss, nreal, ntok = merged_microbatch_loss(model, micro_rows, pad_to, device)
            loss.backward()
            tot = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, float(tr["grad_clip"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        check_rows = embed_mode == "selective" and (
            trainer_path == "legacy"
            or step == 1
            or step % int(tr["ckpt_interval"]) == 0
            or step == int(tr["max_steps"])
        )
        if check_rows:
            assert_unselected_unchanged(raw_model.wte.weight.data, frozen_wte, row_ids)
        if use_cuda and (step % 10 == 0 or step == 1):
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        tps = ntok / dt
        real_tps = nreal / dt
        vram = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
        log(
            step=step,
            split="train",
            loss=tot,
            ppl=math.exp(min(tot, 20)),
            lr=lr,
            tokens_per_s=tps,
            real_tokens_per_s=real_tps,
            pad_to=pad_to if trainer_path == "fast" else T,
            vram_gb=vram,
            elapsed_s=round(time.time() - t_start, 2),
        )
        if step % 10 == 0 or step == 1:
            print(
                f"step {step} loss {tot:.4f} lr {lr:.2e} {tps:,.0f} tok/s", flush=True
            )
        if step % int(tr["eval_interval"]) == 0 or step == int(tr["max_steps"]):
            metric, parts = evaluate()
            log(
                step=step,
                split="val",
                loss=metric,
                parts=parts,
                lr=lr,
                tokens_per_s=tps,
                vram_gb=vram,
                elapsed_s=round(time.time() - t_start, 2),
            )
            print(
                "  val "
                + " ".join(f"{k}={v:.4f}" for k, v in parts.items())
                + f" metric={metric:.4f}",
                flush=True,
            )
            if metric < best_val:
                best_val, best_step = metric, step
                if arm == "modular":
                    save_adapter(
                        raw_model, out / "adapter.pt", adapter_meta(step, metric)
                    )
                else:
                    atomic_save(
                        {
                            "model": raw_model.state_dict(),
                            "step": step,
                            "best_val": best_val,
                            "config": cfg_out,
                        },
                        out / "ckpt" / "best.pt",
                    )
        if step % int(tr["ckpt_interval"]) == 0 or step == int(tr["max_steps"]):
            save_last(step, best_val, best_step)
    elapsed = time.time() - t_start
    summary = {
        "run": run_id,
        "arm": arm,
        "domain": domain,
        "seed": seed,
        "steps": int(tr["max_steps"]),
        "tokens_per_step": tokens_per_step,
        "tokens_seen": int(tr["max_steps"]) * tokens_per_step,
        "n_trainable": n_trainable,
        "n_row_params": n_row_params,
        "n_selected_rows": 0 if row_ids is None else len(row_ids),
        "embed_mode": embed_mode,
        "n_total_params": n_total,
        "n_base_params": BASE_PARAM_COUNT,
        "trainable_share_of_base": n_trainable / BASE_PARAM_COUNT,
        "best_step": best_step,
        "best_val": best_val,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0,
        "trainer_path": trainer_path,
        "pad_to": pad_to if trainer_path == "fast" else T,
        "compile": bool(use_compile),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    f.close()
    print(
        f"-> done {run_id} best step {best_step} val {best_val:.4f} "
        f"elapsed {elapsed:.1f}s peak_vram {summary['peak_vram_gb']:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
