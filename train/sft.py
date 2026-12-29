"""SFT del router de acciones desde un checkpoint base (fase 5).

Uso (desde train/):
  PYTHONPATH=. .venv/Scripts/python.exe sft.py --init ../runs/base-125m-v1/ckpt/best.pt --run-id router-125m-v1

Mezcla por secuencia (--mix): `sft` (data-gen/out/train.jsonl en formato sft_format), `corpus`
(data-gen/out/corpus.jsonl: los hechos in_weights como LM plano, para que entren a los pesos) y
`stories` (ventanas de TinyStories, para no olvidar). Loss = CE sobre los tokens objetivo (mask),
con --action-weight extra en el token de accion. Log: runs/<id>/metrics.jsonl (mismo contrato que
train.py) + lineas split "router" con acc_action, ece y precision/recall por accion.

--mode answer_only (linea base de la fase 6, default `router`): sin tokens de accion. Cada ejemplo con
respuesta conocida es `P \n T <|end|>` con T = la respuesta final directa; los unknown / imposibles
(sin respuesta) quedan fuera. Los hechos held_out de train entran al corpus LM (conocimiento en pesos).
Misma mezcla, pasos y batch que el router; no loguea lineas "router".

--mode answer_abstain (ablacion): sin tools ni grafo, pero con abstencion. Los hechos held_out pasan
al corpus LM y todo ejemplo con respuesta usa `answer`; unknown / imposibles siguen `abstain` con
tokens de accion. Mismo dataset, mezcla, pasos y batch que el router.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from actions import EOT, init_special_rows, load_model
from calibrate import calibrate_logits
from router import action_logits, labels_of, router_metrics
from sft_format import (
    GEN_OUT,
    RUNS_DIR,
    Sample,
    build_answer_only_sample,
    build_not_found_sample,
    build_sample,
    lm_sample,
    load_graph,
    read_jsonl,
    to_no_tools,
    to_xy,
)
from train import atomic_save, lr_at, truncate_metrics

ROOT = Path(__file__).resolve().parent.parent


def parse_mix(s: str) -> dict:
    mix = {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}
    if not set(mix) <= {"sft", "corpus", "stories"} or sum(mix.values()) <= 0:
        raise SystemExit(f"--mix invalido: {s}")
    tot = sum(mix.values())
    return {k: v / tot for k, v in mix.items() if v > 0}


def collate(
    samples: list[Sample],
    max_len: int,
    action_weight: float,
    device,
    copy_weight: float = 1.0,
):
    rows = [to_xy(s, max_len, action_weight, copy_weight) for s in samples]
    n = max(len(x) for x, _, _ in rows)
    X = torch.tensor([x + [EOT] * (n - len(x)) for x, _, _ in rows])
    Y = torch.tensor([y + [0] * (n - len(y)) for _, y, _ in rows])
    W = torch.tensor([w + [0.0] * (n - len(w)) for _, _, w in rows])
    return X.to(device), Y.to(device), W.to(device)


def weighted_loss(logits, y, w):
    ce = F.cross_entropy(
        logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none"
    ).view_as(w)
    return (ce * w).sum() / w.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="checkpoint base (runs/<id>/ckpt/best.pt)")
    ap.add_argument("--run-id")
    ap.add_argument(
        "--resume", action="store_true", help="retoma desde runs/<id>/ckpt/last.pt"
    )
    ap.add_argument(
        "--mode", choices=["router", "answer_only", "answer_abstain"], default="router"
    )
    ap.add_argument("--data-dir", default=str(GEN_OUT))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--action-weight", type=float, default=5.0)
    ap.add_argument(
        "--copy-weight",
        type=float,
        default=1.0,
        help="peso extra de loss en tokens de literales/consulta copiados del prompt",
    )
    ap.add_argument(
        "--not-found-frac",
        type=float,
        default=0.0,
        help="fraccion de draws SFT con traza search->not_found->abstain (ejemplos unknown)",
    )
    ap.add_argument(
        "--extra-data",
        action="append",
        default=[],
        help="jsonl extra en formato data-gen (se suma a train.jsonl); repetible",
    )
    ap.add_argument("--mix", default="sft=0.6,corpus=0.25,stories=0.15")
    ap.add_argument("--stories-n", type=int, default=40000, help="0 = sin TinyStories")
    ap.add_argument("--stories-len", type=int, default=256)
    ap.add_argument("--max-len", type=int, help="default: block_size del modelo")
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--ckpt-interval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument(
        "--compile",
        action="store_true",
        help="envuelve el modelo con torch.compile (Inductor/Triton)",
    )
    ap.add_argument(
        "--no-compile",
        action="store_true",
        help="desactiva compile (tambien al resumir)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    resume_ck, resume_path = None, None
    if a.resume:
        if not a.run_id:
            raise SystemExit("--resume requiere --run-id")
        resume_path = RUNS_DIR / a.run_id / "ckpt" / "last.pt"
        if not resume_path.exists():
            raise SystemExit(f"--resume requiere {resume_path}")
        resume_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        sc, st = resume_ck["config"]["sft"], resume_ck["config"]["train"]
        a.mode, a.data_dir, a.action_weight = (
            sc["mode"],
            sc["data_dir"],
            sc["action_weight"],
        )
        a.copy_weight = sc.get("copy_weight", 1.0)
        a.not_found_frac = sc.get("not_found_frac", 0.0)
        a.extra_data = sc.get("extra_data", [])
        a.max_len, a.stories_n = sc["max_len"], sc["stories_n"]
        a.stories_len = sc.get("stories_len", a.stories_len)
        a.mix = ",".join(f"{k}={v}" for k, v in sc["mix"].items())
        a.batch_size, a.grad_accum = st["micro_batch_size"], st["grad_accum"]
        a.lr, a.min_lr, a.warmup_steps = st["lr"], st["min_lr"], st["warmup_steps"]
        a.weight_decay, a.grad_clip, a.dtype = (
            st["weight_decay"],
            st["grad_clip"],
            st["dtype"],
        )
        a.eval_interval, a.seed = st["eval_interval"], st["seed"]
        a.ckpt_interval = st["ckpt_interval"]
        a.compile = st.get("compile", False)
        a.max_steps = a.max_steps or st["max_steps"]
        a.init = sc["init"]
    elif not a.init:
        raise SystemExit("--init requerido (o --resume con --run-id)")
    if a.max_steps is None:
        a.max_steps = 1500
    if a.no_compile:
        a.compile = False

    dev = a.device
    use_cuda = dev.startswith("cuda")
    run = a.run_id or time.strftime("sft-%Y%m%d-%H%M%S")
    out = RUNS_DIR / run
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    nprng = np.random.default_rng(a.seed)
    start, best_val = 1, float("inf")
    if resume_ck is not None:
        rng.setstate(resume_ck["rng"])
        nprng.bit_generator.state = resume_ck["rng_np"]
        start, best_val = resume_ck["step"] + 1, resume_ck["best_val"]
        truncate_metrics(out / "metrics.jsonl", resume_ck["step"])
        print(
            f"resume desde step {resume_ck['step']} (best_val {best_val:.4f})",
            flush=True,
        )

    model, cfg, ck = load_model(resume_path or a.init, dev, extend=True)
    if "sft" not in cfg:  # checkpoint base: filas especiales = media de los embeddings
        init_special_rows(model)
    T = a.max_len or model.block_size
    mix = parse_mix(a.mix)

    dd = Path(a.data_dir)
    graph = load_graph(dd / "graph.json")
    gb = {n["id"]: n for n in graph}
    train_ex, val_ex = read_jsonl(dd / "train.jsonl"), read_jsonl(dd / "val.jsonl")
    for extra in a.extra_data:
        train_ex += read_jsonl(extra)
    corpus = [r["text"] for r in read_jsonl(dd / "corpus.jsonl")]
    answer_only = a.mode == "answer_only"
    no_tools = a.mode == "answer_abstain"
    if answer_only or no_tools:
        # sin grafo: los hechos held_out pasan a ser conocimiento en pesos
        corpus += sorted(
            {
                gb[e["verify"]["expected"]["node"]]["content"]
                for e in train_ex
                if e["subtype"] == "held_out"
            }
        )
    if answer_only:
        # sin abstencion: solo ejemplos con respuesta
        train_ex = [e for e in train_ex if e["target_action"] != "abstain"]
        val_ex = [e for e in val_ex if e["target_action"] != "abstain"]
    elif no_tools:
        train_ex = [to_no_tools(e, gb) for e in train_ex]
        val_ex = [to_no_tools(e, gb) for e in val_ex]
    nf_ex = (
        [
            e
            for e in train_ex
            if e["subtype"] == "unknown" and e["target_action"] == "abstain"
        ]
        if a.not_found_frac > 0 and a.mode == "router"
        else []
    )
    stories = None
    if a.stories_n > 0 and "stories" in mix:
        import data

        stories = data.load("train", a.stories_n)
    elif "stories" in mix:
        mix.pop("stories")
    names, probs = zip(*mix.items())

    def draw() -> Sample:
        src = rng.choices(names, probs)[0]
        if src == "sft":
            if answer_only:
                return build_answer_only_sample(rng.choice(train_ex), gb)
            if nf_ex and rng.random() < a.not_found_frac:
                return build_not_found_sample(rng.choice(nf_ex))
            return build_sample(rng.choice(train_ex), gb, graph, rng)
        if src == "corpus":
            return lm_sample(rng.choice(corpus))
        i = int(nprng.integers(0, len(stories) - a.stories_len - 2))
        ids = stories[i : i + a.stories_len + 1].astype(np.int64).tolist()
        return Sample(ids, [0] + [1] * (len(ids) - 1), -1, None, [0] * len(ids))

    val_samples = (
        [build_answer_only_sample(e, gb) for e in val_ex]
        if answer_only
        else [build_sample(e, gb, graph, random.Random(0)) for e in val_ex]
    )
    val_prompts = [e["prompt"] for e in val_ex]
    val_labels = labels_of(val_ex)

    t = {
        "max_steps": a.max_steps,
        "micro_batch_size": a.batch_size,
        "grad_accum": a.grad_accum,
        "lr": a.lr,
        "min_lr": a.min_lr,
        "warmup_steps": a.warmup_steps,
        "weight_decay": a.weight_decay,
        "grad_clip": a.grad_clip,
        "dtype": a.dtype,
        "eval_interval": a.eval_interval,
        "ckpt_interval": a.ckpt_interval,
        "seed": a.seed,
        "compile": a.compile,
    }
    sft_cfg = {
        "mode": a.mode,
        "init": str(a.init),
        "mix": mix,
        "action_weight": a.action_weight,
        "copy_weight": a.copy_weight,
        "not_found_frac": a.not_found_frac,
        "n_not_found": len(nf_ex),
        "max_len": T,
        "stories_n": a.stories_n,
        "stories_len": a.stories_len,
        "data_dir": str(dd),
        "extra_data": a.extra_data,
        "n_train": len(train_ex),
        "n_corpus": len(corpus),
    }
    cfg_out = {
        "model": cfg["model"],
        "data": {"dataset": "cortex-sft", **sft_cfg},
        "train": t,
        "sft": sft_cfg,
    }
    n_params = model.n_params()
    (out / "config.json").write_text(
        json.dumps(
            {
                "run": run,
                "n_params": n_params,
                **cfg_out,
                "tokens_per_step": a.batch_size * a.grad_accum * T,
            },
            indent=2,
        )
    )
    print(
        f"run={run} mode={a.mode} params={n_params / 1e6:.1f}M device={dev} mix={mix} train={len(train_ex)} corpus={len(corpus)}",
        flush=True,
    )

    raw_model = model
    if a.compile:
        model = torch.compile(model)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": a.weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=use_cuda,
    )
    dtype = getattr(torch, a.dtype)
    if resume_ck is not None:
        opt.load_state_dict(resume_ck["opt"])
    f = open(out / "metrics.jsonl", "a", buffering=1)

    def log(**kw):
        f.write(json.dumps({"run": run, "t": time.time(), **kw}) + "\n")
        f.flush()

    def save(step, best_val, name):
        atomic_save(
            {
                "model": raw_model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best_val": best_val,
                "rng": rng.getstate(),
                "rng_np": nprng.bit_generator.state,
                "config": cfg_out,
            },
            out / "ckpt" / name,
        )

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, wsum = 0.0, 0.0
        for i in range(0, len(val_samples), a.batch_size):
            x, y, w = collate(val_samples[i : i + a.batch_size], T, 1.0, dev)
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                logits, _ = model(x)
            ce = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none"
            ).view_as(w)
            tot += (ce * w).sum().item()
            wsum += w.sum().item()
        if answer_only:
            return tot / max(wsum, 1.0), None
        lg = action_logits(
            model, val_prompts, dev, autocast=dtype if use_cuda else None
        )
        return tot / max(wsum, 1.0), lg

    if resume_ck is None:
        best_val = float("inf")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    tps = 0.0
    for step in range(start, a.max_steps + 1):
        lr = lr_at(
            step - 1,
            {
                "warmup_steps": a.warmup_steps,
                "max_steps": a.max_steps,
                "lr": a.lr,
                "min_lr": a.min_lr,
            },
        )
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        t0 = time.perf_counter()
        tot, ntok = 0.0, 0
        for _ in range(a.grad_accum):
            x, y, w = collate(
                [draw() for _ in range(a.batch_size)],
                T,
                a.action_weight,
                dev,
                a.copy_weight,
            )
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                logits, _ = model(x)
            loss = weighted_loss(logits, y, w)
            (loss / a.grad_accum).backward()
            tot += loss.item() / a.grad_accum
            ntok += x.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if use_cuda:
            torch.cuda.synchronize()
        tps = ntok / (time.perf_counter() - t0)
        vram = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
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
                f"step {step} loss {tot:.4f} lr {lr:.2e} {tps:,.0f} tok/s", flush=True
            )
        if step % a.eval_interval == 0 or step == a.max_steps:
            vl, lg = evaluate()
            log(
                step=step,
                split="val",
                loss=vl,
                ppl=math.exp(min(vl, 20)),
                lr=lr,
                tokens_per_s=tps,
                vram_gb=vram,
            )
            if answer_only:
                print(f"  val loss {vl:.4f}", flush=True)
            else:
                m = router_metrics(lg, val_labels)
                cal = calibrate_logits(lg, val_labels)
                log(
                    step=step,
                    split="router",
                    acc_action=m["acc_action"],
                    ece=m["ece"],
                    per_action=m["per_action"],
                    temperature=cal["temperature"],
                    ece_calibrated=cal["ece_after"],
                    loss=vl,
                )
                print(
                    f"  val loss {vl:.4f} acc_action {m['acc_action']:.3f} ece {m['ece']:.3f} "
                    f"(T={cal['temperature']:.2f} -> ece {cal['ece_after']:.3f})",
                    flush=True,
                )
            if vl < best_val:
                best_val = vl
                save(step, best_val, "best.pt")
        if step % a.ckpt_interval == 0 or step == a.max_steps:
            save(step, best_val, "last.pt")
            # copia liviana (sin optimizador) con nombre distinguible: sirve para evaluar la trayectoria (ej. 500 / 1000 / 1500)
            atomic_save(
                {
                    "model": raw_model.state_dict(),
                    "step": step,
                    "best_val": best_val,
                    "config": cfg_out,
                },
                out / "ckpt" / f"step-{step}.pt",
            )
    f.close()


if __name__ == "__main__":
    main()
