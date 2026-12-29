"""Adapter LoRA del módulo de Matemática (Hive v3) sobre el tronco base compartido.

Uso (desde la raíz):
  train/.venv/Scripts/python.exe train/hive_math.py --run-id hive-math-v0 --max-steps 400

Carga la base (por defecto runs/base-125m-v2/ckpt/best.pt), la congela y entrena
solo matrices LoRA en atención/MLP con datos de math_data.py (teoría + aritmética
con execute). Guarda runs/<run-id>/adapter.pt (mejor val) y adapter-last.pt; ambos
se aplican con train/adapter.py::apply_adapter sobre la MISMAS base (misma config
de modelo y vocab) sin duplicar el tronco.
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

from actions import init_special_rows, load_model
from adapter import add_lora, save_adapter, trainable_params
from math_data import DEFAULT_DATA_DIR, build_datasets
from sft import collate, weighted_loss
from train import lr_at

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CORTEX_RUNS_DIR", ROOT / "runs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init",
        default=str(ROOT / "runs" / "base-125m-v2" / "ckpt" / "best.pt"),
        help="checkpoint base compartido",
    )
    ap.add_argument("--run-id", default="hive-math-v0")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--theory-ratio", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--action-weight", type=float, default=2.0)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    use_cuda = dev.startswith("cuda")
    out = RUNS_DIR / a.run_id
    out.mkdir(parents=True, exist_ok=True)

    model, base_cfg, _ = load_model(a.init, dev)
    if "sft" not in base_cfg:
        init_special_rows(model)
    add_lora(model, rank=a.rank, alpha=a.alpha, dropout=a.dropout)
    n_train = sum(p.numel() for p in trainable_params(model))
    n_base = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    T = a.max_len or model.block_size
    ds = build_datasets(Path(a.data_dir))
    th_tr, ar_tr = ds["train"]["theory"], ds["train"]["arithmetic"]
    print(
        f"run={a.run_id} base={a.init} base_params={n_base:,} lora_params={n_train:,} "
        f"theory_train={len(th_tr)} arith_train={len(ar_tr)} val={len(ds['val']['theory'])}/{len(ds['val']['arithmetic'])}",
        flush=True,
    )

    params = trainable_params(model)
    opt = torch.optim.AdamW(
        params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=use_cuda
    )
    dtype = torch.bfloat16 if use_cuda else None

    def draw() -> object:
        pool = th_tr if rng.random() < a.theory_ratio else ar_tr
        return rng.choice(pool)

    @torch.no_grad()
    def evaluate(split="val"):
        model.eval()
        res = {}
        for kind in ("theory", "arithmetic"):
            samples = ds[split][kind]
            ce_sum, w_sum, ok, toks = 0.0, 0.0, 0, 0
            for i in range(0, len(samples), a.batch_size):
                x, y, w = collate(samples[i : i + a.batch_size], T, 1.0, dev)
                with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                    logits, _ = model(x)
                ce = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    y.view(-1),
                    reduction="none",
                ).view_as(w)
                ce_sum += (ce * w).sum().item()
                w_sum += w.sum().item()
                mask = w > 0
                ok += ((logits.argmax(-1) == y) & mask).sum().item()
                toks += int(mask.sum().item())
            res[kind] = {"loss": ce_sum / max(w_sum, 1.0), "tok_acc": ok / max(toks, 1)}
        model.train()
        return res

    f = open(out / "metrics.jsonl", "a", buffering=1)

    def log(**kw):
        f.write(json.dumps({"run": a.run_id, "t": time.time(), **kw}) + "\n")

    def adapter_cfg(step, ev):
        return {
            "domain": "matematica",
            "base": str(Path(a.init).resolve()),
            "rank": a.rank,
            "alpha": a.alpha,
            "targets": list(getattr(model, "adapter_config", {}).get("targets", [])),
            "dropout": a.dropout,
            "data_dir": str(Path(a.data_dir).resolve()),
            "theory_ratio": a.theory_ratio,
            "steps": step,
            "seed": a.seed,
            "val": ev,
            "format": "P <|answer|> T <|end|> | P <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>",
        }

    best = float("inf")
    best_step = 0
    t_start = time.time()
    for step in range(1, a.max_steps + 1):
        lr = lr_at(
            step - 1,
            {
                "warmup_steps": a.warmup_steps,
                "max_steps": a.max_steps,
                "lr": a.lr,
                "min_lr": a.lr * 0.1,
            },
        )
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        t0 = time.perf_counter()
        tot = 0.0
        ntok = 0
        for _ in range(a.grad_accum):
            x, y, w = collate(
                [draw() for _ in range(a.batch_size)], T, a.action_weight, dev
            )
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                logits, _ = model(x)
            loss = weighted_loss(logits, y, w) / a.grad_accum
            loss.backward()
            tot += loss.item()
            ntok += x.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if use_cuda:
            torch.cuda.synchronize()
        tps = ntok / max(time.perf_counter() - t0, 1e-6)
        log(step=step, split="train", loss=tot, lr=lr, tokens_per_s=tps)
        if step % 10 == 0 or step == 1:
            print(
                f"step {step} loss {tot:.4f} lr {lr:.2e} {tps:,.0f} tok/s",
                flush=True,
            )
        if step % a.eval_interval == 0 or step == a.max_steps:
            ev = evaluate("val")
            vloss = 0.5 * (ev["theory"]["loss"] + ev["arithmetic"]["loss"])
            log(
                step=step,
                split="val",
                loss=vloss,
                theory_loss=ev["theory"]["loss"],
                arithmetic_loss=ev["arithmetic"]["loss"],
                theory_tok_acc=ev["theory"]["tok_acc"],
                arithmetic_tok_acc=ev["arithmetic"]["tok_acc"],
                lr=lr,
            )
            print(
                f"  val loss {vloss:.4f} | teoria {ev['theory']['loss']:.4f} acc {ev['theory']['tok_acc']:.3f} "
                f"| aritmetica {ev['arithmetic']['loss']:.4f} acc {ev['arithmetic']['tok_acc']:.3f}",
                flush=True,
            )
            if vloss < best:
                best, best_step = vloss, step
                save_adapter(model, out / "adapter.pt", adapter_cfg(step, ev))
    save_adapter(
        model, out / "adapter-last.pt", adapter_cfg(a.max_steps, evaluate("val"))
    )
    (out / "adapter.json").write_text(
        json.dumps(
            {
                "run": a.run_id,
                "best_step": best_step,
                "best_val": best,
                "seconds": round(time.time() - t_start, 1),
            },
            indent=2,
        )
    )
    f.close()
    print(
        f"-> {out / 'adapter.pt'} (best step {best_step}, val {best:.4f})", flush=True
    )


if __name__ == "__main__":
    main()
