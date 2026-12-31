"""Evaluate Hive biology adapters with optional trained embedding rows.

Adapter is forced on. Reports exact match split into numeric and word answers,
teacher-forced token accuracy, action counts, and target tokens outside the
selected row set.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import load_model
from adapter import apply_adapter
from hive_h1_data import load_domain_data
from hive_h1_eval import _base_action_temperature, _eval_rows
from hive_h1_train import collate_fixed
from selective_wte import BASE_PARAM_COUNT, target_token_ids
from sft_format import build_sample, read_jsonl

MAIN = Path(r"E:\Proyectos\faku-org\cortex")
NUMERIC_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _load_model(base_path, adapter_path, mono_ckpt, device):
    if mono_ckpt:
        model, _, _ = load_model(str(mono_ckpt), device, extend=True)
        model.eval()
        return model, None
    model, _, _ = load_model(str(base_path), device, extend=True)
    ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
    apply_adapter(model, ck)
    model.eval()
    return model, ck


def _is_numeric(example) -> bool:
    expected = str(example["verify"]["expected"]).strip()
    return bool(NUMERIC_RE.fullmatch(expected))


def _samples_for(examples):
    return [build_sample(ex, {}, [], random.Random(0)) for ex in examples]


@torch.no_grad()
def _tf_metrics(model, samples, device, max_len=128):
    tok_ok = tok_n = seq_ok = 0
    tot = wsum = 0.0
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    use_cuda = str(device).startswith("cuda")
    for i in range(0, len(samples), 8):
        x, y, w = collate_fixed(samples[i : i + 8], max_len, 1.0, device)
        with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
            logits, _ = model(x)
        pred = logits.argmax(-1)
        ce = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none"
        ).view_as(w)
        tot += (ce * w).sum().item()
        wsum += w.sum().item()
        for bi in range(x.size(0)):
            mask = w[bi] > 0
            n = int(mask.sum())
            ok = int(((pred[bi] == y[bi]) & mask).sum())
            tok_ok += ok
            tok_n += n
            seq_ok += int(ok == n)
    return {
        "tf_loss": tot / max(wsum, 1.0),
        "tf_tok_acc": tok_ok / max(tok_n, 1),
        "tf_seq_acc": seq_ok / max(len(samples), 1),
        "tf_tok_ok": tok_ok,
        "tf_tok_n": tok_n,
    }


def _subset_exact(rows, examples, numeric: bool):
    picked = [
        row
        for row, ex in zip(rows, examples)
        if _is_numeric(ex) is numeric
    ]
    n = len(picked)
    n_ok = sum(1 for r in picked if r["verifier_ok"])
    return {"n": n, "n_ok": n_ok, "exact": n_ok / max(n, 1)}


def _eval_split(model, examples, samples, graph_path, temperature, device, selected):
    raw = _eval_rows(
        model, examples, graph_path, temperature, device, grammar=False
    )
    rows = []
    for ex, r in zip(examples, raw):
        rows.append(
            {
                "id": ex["id"],
                "split": ex.get("split"),
                "prompt": ex["prompt"],
                "gold_answer": ex["verify"]["expected"],
                "answer_type": "numeric" if _is_numeric(ex) else "word",
                "action": r["pred"],
                "generated_text": r.get("final")
                if r["pred"] == "answer"
                else r.get("call_text", ""),
                "verifier_ok": bool(r["ok"]),
                "verifier_reason": r.get("reason"),
            }
        )
    actions = {}
    for r in rows:
        actions[r["action"]] = actions.get(r["action"], 0) + 1
    n_ok = sum(1 for r in rows if r["verifier_ok"])
    targets = target_token_ids(samples)
    if selected is None:
        oov = {
            "n_target_tokens": len(targets),
            "n_outside_selected": 0,
            "outside_ids": [],
            "coverage": "full-table",
        }
    else:
        outside = sorted(targets - selected)
        oov = {
            "n_target_tokens": len(targets),
            "n_outside_selected": len(outside),
            "outside_ids": outside,
            "coverage": "selected-rows",
        }
    fails = [r for r in rows if not r["verifier_ok"]]
    return {
        "n": len(rows),
        "n_ok": n_ok,
        "exact": n_ok / max(len(rows), 1),
        "numeric": _subset_exact(rows, examples, True),
        "word": _subset_exact(rows, examples, False),
        "action_counts": actions,
        **_tf_metrics(model, samples, device),
        "oov": oov,
        "fail_head": [
            {
                "id": r["id"],
                "answer_type": r["answer_type"],
                "action": r["action"],
                "generated_text": (r["generated_text"] or "")[:160],
                "gold_answer": r["gold_answer"],
                "reason": r["verifier_reason"],
            }
            for r in fails[:12]
        ],
        "examples": rows,
    }


def _selected_ids(ck):
    if not ck:
        return None
    wte = ck.get("wte")
    if not wte:
        return set()
    if wte.get("mode") == "full":
        return None
    return {int(i) for i in wte["row_ids"].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"))
    ap.add_argument("--adapter")
    ap.add_argument("--monolithic-ckpt")
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(MAIN / "data-gen" / "out-bio"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--action-temperature",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "calibration.json"),
    )
    args = ap.parse_args()
    if not args.adapter and not args.monolithic_ckpt:
        raise SystemExit("need --adapter or --monolithic-ckpt")

    bio_dir = Path(args.bio_dir)
    data = load_domain_data(Path(args.v2_dir), bio_dir, fraction=1.0, seed=0)
    splits = {
        "train": read_jsonl(bio_dir / "train.jsonl"),
        "val": data["biology"]["val_examples"],
        "test": data["biology"]["test_examples"],
    }
    samples = {
        "train": data["biology"]["train_pools"][0][1],
        "val": data["biology"]["val"],
        "test": _samples_for(splits["test"]),
    }
    model, ck = _load_model(args.base, args.adapter, args.monolithic_ckpt, args.device)
    selected = _selected_ids(ck)
    if selected is None and ck is None:
        selected = None
    graph_path = Path(args.v2_dir) / "graph.json"
    temperature = _base_action_temperature(args.action_temperature)

    report = {
        "arm": args.arm,
        "seed": args.seed,
        "adapter": args.adapter,
        "monolithic_ckpt": args.monolithic_ckpt,
        "n_selected_rows": None if selected is None else len(selected),
        "wte_mode": None if not ck else (ck.get("wte") or {}).get("mode", "none"),
        "n_base_params": BASE_PARAM_COUNT,
        "splits": {},
    }
    if ck:
        adapter_params = sum(v.numel() for v in ck["adapter"].values())
        row_params = int(ck["wte"]["weight"].numel()) if ck.get("wte") else 0
        report["n_lora_params"] = adapter_params
        report["n_row_params"] = row_params
        report["n_trainable"] = adapter_params + row_params
        report["trainable_share_of_base"] = report["n_trainable"] / BASE_PARAM_COUNT
    else:
        report["n_trainable"] = BASE_PARAM_COUNT
        report["trainable_share_of_base"] = 1.0

    selected_for_oov = selected if selected is not None else set()
    if selected is None:
        selected_for_oov = None
    for split in ("train", "val", "test"):
        report["splits"][split] = _eval_split(
            model,
            splits[split],
            samples[split],
            graph_path,
            temperature,
            args.device,
            selected_for_oov,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    compact = json.loads(json.dumps(report))
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "n_selected_rows": report["n_selected_rows"],
        "n_trainable": report["n_trainable"],
    }
    for split in ("train", "val", "test"):
        d = report["splits"][split]
        summary[split] = {
            "exact": d["exact"],
            "n_ok": d["n_ok"],
            "n": d["n"],
            "numeric": d["numeric"],
            "word": d["word"],
            "tf_tok_acc": d["tf_tok_acc"],
            "actions": d["action_counts"],
            "oov": d["oov"]["n_outside_selected"],
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out}", flush=True)
    del compact


if __name__ == "__main__":
    main()
