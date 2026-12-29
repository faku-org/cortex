"""Entrenamiento baseline.

Uso: python train/train.py --config train/configs/base-125m.json [--run-id X] [--max-steps N]
"""

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import data
from model import GPT

ROOT = Path(__file__).resolve().parent.parent


def lr_at(step, t):
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    p = (step - t["warmup_steps"]) / max(1, t["max_steps"] - t["warmup_steps"])
    return t["min_lr"] + 0.5 * (1 + math.cos(math.pi * min(p, 1.0))) * (
        t["lr"] - t["min_lr"]
    )


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    backup = os.environ.get("CORTEX_CKPT_BACKUP")
    if backup:
        try:
            rel = Path(path).resolve().relative_to((ROOT / "runs").resolve())
            dst = Path(backup) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(path, tmp_dst)
            os.replace(tmp_dst, dst)
        except Exception as e:
            print(f"  backup fallo para {path}: {e}", flush=True)


def truncate_metrics(path: Path, last_step: int):
    """Descarta lineas con step > last_step (pasos posteriores al ultimo ckpt) para no duplicar."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        if line.strip() and json.loads(line)["step"] <= last_step:
            keep.append(line)
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(l + chr(10) for l in keep))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(Path(__file__).parent / "configs" / "base-125m.json")
    )
    ap.add_argument("--run-id")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--ckpt-interval", type=int)
    ap.add_argument(
        "--resume", action="store_true", help="retoma desde runs/<id>/ckpt/last.pt"
    )
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    run = a.run_id or time.strftime("run-%Y%m%d-%H%M%S")
    out = ROOT / "runs" / run
    ckpt_dir = out / "ckpt"
    ck = None
    if a.resume:
        if not a.run_id or not (ckpt_dir / "last.pt").exists():
            raise SystemExit(f"--resume requiere --run-id con {ckpt_dir / 'last.pt'}")
        ck = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
        cfg = ck[
            "config"
        ]  # la config del run manda; solo se pisan los overrides de CLI
    m, d, t = cfg["model"], cfg["data"], cfg["train"]
    if a.max_steps:
        t["max_steps"] = a.max_steps
    if a.grad_checkpointing:
        t["grad_checkpointing"] = True
    if a.ckpt_interval:
        t["ckpt_interval"] = a.ckpt_interval
    t.setdefault("ckpt_interval", 1000)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    torch.manual_seed(t["seed"])
    rng = np.random.default_rng(t["seed"])
    dev = "cuda"

    tr = data.load("train", d["train_stories"])
    va = data.load("validation", d["val_stories"])
    B, T = t["micro_batch_size"], m["block_size"]

    def fixed_batch(arr, ix):
        x = torch.from_numpy(np.stack([arr[i : i + T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(
            np.stack([arr[i + 1 : i + 1 + T] for i in ix]).astype(np.int64)
        )
        return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

    def batch(arr):
        return fixed_batch(arr, rng.integers(0, len(arr) - T - 1, B))

    # ventanas de validacion fijas (no dependen del RNG de train ni cambian entre evals)
    val_ix = np.random.default_rng(t["seed"] + 1).integers(
        0, len(va) - T - 1, t["eval_batches"]
    )

    model = GPT(m, t["grad_checkpointing"]).to(dev)
    raw_model = model
    n_params = model.n_params()
    toks = B * T * t["grad_accum"]
    (out / "config.json").write_text(
        json.dumps(
            {
                "run": run,
                "n_params": n_params,
                "model": m,
                "data": d,
                "train": t,
                "tokens_per_step": toks,
            },
            indent=2,
        )
    )
    print(
        f"run={run} params={n_params / 1e6:.1f}M train_tokens={len(tr):,} max_steps={t['max_steps']}"
    )
    if t["compile"]:
        model = torch.compile(model)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": t["weight_decay"]},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=t["lr"],
        betas=(t["beta1"], t["beta2"]),
        fused=True,
    )
    dtype = getattr(torch, t["dtype"])
    start, best_val = 1, float("inf")
    if ck:
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_np"]
        torch.set_rng_state(ck["rng_torch"])
        torch.cuda.set_rng_state(ck["rng_cuda"])
        start, best_val = ck["step"] + 1, ck["best_val"]
        truncate_metrics(out / "metrics.jsonl", ck["step"])
        print(f"resume desde step {ck['step']} (best_val {best_val:.4f})", flush=True)
    f = open(out / "metrics.jsonl", "a", buffering=1)

    def save_ckpt(step, name="last.pt"):
        atomic_save(
            {
                "model": raw_model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best_val": best_val,
                "rng_np": rng.bit_generator.state,
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(),
                "config": cfg,
            },
            ckpt_dir / name,
        )

    def log(**kw):
        f.write(json.dumps({"run": run, "t": time.time(), **kw}) + "\n")
        f.flush()

    torch.cuda.reset_peak_memory_stats()
    for step in range(start, t["max_steps"] + 1):
        lr = lr_at(step - 1, t)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tot = 0.0
        for _ in range(t["grad_accum"]):
            x, y = batch(tr)
            with torch.autocast("cuda", dtype=dtype):
                _, loss = model(x, y)
            (loss / t["grad_accum"]).backward()
            tot += loss.item() / t["grad_accum"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tps = toks / (time.perf_counter() - t0)
        vram = torch.cuda.max_memory_allocated() / 1e9
        log(
            step=step,
            split="train",
            loss=tot,
            ppl=math.exp(min(tot, 20)),
            lr=lr,
            tokens_per_s=tps,
            vram_gb=vram,
        )
        if step % 10 == 0 or step == 1:
            print(
                f"step {step} loss {tot:.4f} lr {lr:.2e} {tps:,.0f} tok/s vram {vram:.2f}GB",
                flush=True,
            )
        if step % t["eval_interval"] == 0 or step == t["max_steps"]:
            model.eval()
            vl = 0.0
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                for _ in range(t["eval_batches"]):
                    x, y = fixed_batch(va, val_ix)
                    vl += model(x, y)[1].item() / t["eval_batches"]
            log(
                step=step,
                split="val",
                loss=vl,
                ppl=math.exp(min(vl, 20)),
                lr=lr,
                tokens_per_s=tps,
                vram_gb=vram,
            )
            print(f"  val loss {vl:.4f} ppl {math.exp(vl):.2f}", flush=True)
            if vl < best_val:
                best_val = vl
                save_ckpt(step, "best.pt")
        if step % t["ckpt_interval"] == 0 or step == t["max_steps"]:
            save_ckpt(step)
    f.close()


if __name__ == "__main__":
    main()
