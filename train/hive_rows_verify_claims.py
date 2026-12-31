"""Verify the local Hive theory diagnosis claims used by the selective-row experiment.

Checks:
- LoRA-only teacher-forced token errors on 96 theory train examples;
- whether those gold tokens have many near-clone embedding rows;
- the 24-example probe: LoRA only stays at 0/24, LoRA plus full wte can fit.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import load_model
from adapter import add_lora, apply_adapter
from hive_h1_data import load_domain_data
from hive_h1_eval import _batched_generate
from hive_h1_train import collate_fixed
from math_data import theory_sample
from sft import weighted_loss
from train import lr_at

MAIN = Path(r"E:\Proyectos\faku-org\cortex")


@torch.no_grad()
def tf_error_stats(model, examples, device):
    samples = [theory_sample(e["prompt"], e["verify"]["expected"]) for e in examples]
    bad_per = []
    fail_gold = Counter()
    tok_ok = tok_n = 0
    wte = model.wte.weight.detach().float()
    wn = F.normalize(wte[:50257], dim=1)
    clone_counts = []
    for i in range(0, len(samples), 8):
        batch_ex = examples[i : i + 8]
        batch_s = samples[i : i + 8]
        x, y, w = collate_fixed(batch_s, 128, 1.0, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            logits, _ = model(x)
        pred = logits.argmax(-1)
        for bi in range(x.size(0)):
            mask = w[bi] > 0
            n = int(mask.sum())
            match = (pred[bi] == y[bi]) & mask
            ok = int(match.sum())
            tok_ok += ok
            tok_n += n
            bad = n - ok
            bad_per.append(bad)
            for t in range(y.size(1)):
                if w[bi, t] <= 0 or int(pred[bi, t]) == int(y[bi, t]):
                    continue
                gold = int(y[bi, t])
                fail_gold[gold] += 1
                if gold < 50257:
                    sims = wn @ wn[gold]
                    sims[gold] = -1
                    clone_counts.append(int((sims >= 0.999).sum()))
    return {
        "n": len(examples),
        "tf_tok_acc": tok_ok / max(tok_n, 1),
        "mean_bad_per_seq": sum(bad_per) / max(len(bad_per), 1),
        "min_bad": min(bad_per) if bad_per else None,
        "max_bad": max(bad_per) if bad_per else None,
        "seqs_with_1_to_4_bad": sum(1 for b in bad_per if 1 <= b <= 4),
        "n_fail_tokens": sum(fail_gold.values()),
        "fail_gold_mean_n_cos_ge_0.999": (
            sum(clone_counts) / len(clone_counts) if clone_counts else None
        ),
        "top_fail_gold_ids": fail_gold.most_common(12),
    }


def theory24(data):
    rows = data["math"]["train_theory_examples"][:24]
    samples = [theory_sample(e["prompt"], e["verify"]["expected"]) for e in rows]
    return rows, samples


@torch.no_grad()
def greedy_exact(model, rows, device):
    texts = _batched_generate(
        model, [e["prompt"] for e in rows], ["answer"] * len(rows), device, {"answer": 96}
    )
    n_ok = sum(t == e["verify"]["expected"] for t, e in zip(texts, rows))
    return n_ok, texts[0]


def train_probe(name, data, device, steps, unfreeze_embed):
    torch.manual_seed(0)
    random.seed(0)
    rng = random.Random(0)
    rows, samples = theory24(data)
    model, _, _ = load_model(
        str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
        device,
        extend=True,
    )
    add_lora(model, rank=32, alpha=64.0, dropout=0.0)
    if unfreeze_embed:
        model.wte.weight.requires_grad_(True)
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
        embed_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 1e-3, "weight_decay": 0.01},
                {"params": embed_params, "lr": 5e-5, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
            fused=True,
        )
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    hist = []
    for step in range(1, steps + 1):
        cur = lr_at(step - 1, {"warmup_steps": 20, "max_steps": steps, "lr": 1e-3, "min_lr": 1e-4})
        opt.param_groups[0]["lr"] = cur
        if unfreeze_embed:
            opt.param_groups[1]["lr"] = lr_at(
                step - 1, {"warmup_steps": 20, "max_steps": steps, "lr": 5e-5, "min_lr": 5e-6}
            )
        model.train()
        tot = 0.0
        for _ in range(2):
            batch = [rng.choice(samples) for _ in range(8)]
            x, y, w = collate_fixed(batch, 128, 2.0, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            loss = weighted_loss(logits, y, w) / 2
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step in (200, steps) or step == steps:
            model.eval()
            n_ok, sample = greedy_exact(model, rows, device)
            rec = {"step": step, "train_loss": tot, "greedy_n_ok": n_ok, "sample_gen": sample}
            hist.append(rec)
            print(f"[probe] {name} step {step} greedy {n_ok}/24 gen={sample[:70]!r}", flush=True)
    del model
    torch.cuda.empty_cache()
    return {"name": name, "hist": hist, "final": hist[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--probe-steps", type=int, default=200)
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()
    data = load_domain_data(
        MAIN / "data-gen" / "out-v2", MAIN / "data-gen" / "out-bio", fraction=1.0, seed=0
    )
    report = {}
    model, _, _ = load_model(
        str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
        args.device,
        extend=True,
    )
    ck = torch.load(
        MAIN / "runs" / "hive-h1-data2-modular-s0-math" / "adapter.pt",
        map_location="cpu",
        weights_only=False,
    )
    apply_adapter(model, ck)
    model.eval()
    report["lora_s0_train_tf"] = tf_error_stats(
        model, data["math"]["train_theory_examples"], args.device
    )
    print("lora tf", json.dumps(report["lora_s0_train_tf"]), flush=True)
    del model
    torch.cuda.empty_cache()
    if not args.skip_probe:
        report["probe"] = [
            train_probe("lora_only_24", data, args.device, args.probe_steps, False),
            train_probe("lora_plus_full_wte_24", data, args.device, args.probe_steps, True),
        ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
