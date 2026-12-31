"""Evaluate Hive v3 math-theory and biology adapters.

Adapter is forced on. Reports exact match split by numeric/word and old/new
concepts, teacher-forced token accuracy, and action counts.
"""

from __future__ import annotations

import argparse
import json
import math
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
from math_data import theory_sample
from selective_wte import BASE_PARAM_COUNT, target_token_ids
from sft_format import build_sample

ROOT = Path(__file__).resolve().parent.parent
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
    if example.get("answer_type") in ("numeric", "word"):
        return example["answer_type"] == "numeric"
    expected = str(example["verify"]["expected"]).strip()
    return bool(NUMERIC_RE.fullmatch(expected))


def _samples_for(examples, theory: bool):
    if theory:
        return [
            theory_sample(ex["prompt"], ex["verify"]["expected"]) for ex in examples
        ]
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


def _subset(rows, pred):
    picked = [row for row in rows if pred(row)]
    n = len(picked)
    n_ok = sum(1 for r in picked if r["verifier_ok"])
    return {"n": n, "n_ok": n_ok, "exact": n_ok / max(n, 1)}


def _wilson(n_ok, n, z=1.96):
    if n <= 0:
        return {"low": 0.0, "high": 0.0}
    p = n_ok / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return {"low": max(0.0, center - half), "high": min(1.0, center + half)}


def _eval_split(
    model,
    examples,
    samples,
    graph_path,
    temperature,
    device,
    selected,
    theory,
    audit_out=None,
    audit_lens=False,
    audit_seed=None,
    audit_module=None,
    audit_base_ckpt=None,
    audit_adapter_ckpt=None,
):
    raw = _eval_rows(
        model,
        examples,
        graph_path,
        temperature,
        device,
        grammar=False,
        audit_out=audit_out,
        audit_lens=audit_lens,
        audit_seed=audit_seed,
        audit_module=audit_module,
        audit_base_ckpt=audit_base_ckpt,
        audit_adapter_ckpt=audit_adapter_ckpt,
    )
    rows = []
    for ex, r in zip(examples, raw):
        rows.append(
            {
                "id": ex["id"],
                "concept_id": ex.get("concept_id"),
                "origin": ex.get("origin", "old"),
                "answer_type": "numeric" if _is_numeric(ex) else "word",
                "prompt": ex["prompt"],
                "gold_answer": ex["verify"]["expected"],
                "aliases": ex["verify"].get("aliases") or [],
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
    action_errors = sum(1 for r in rows if r["action"] != "answer")
    targets = target_token_ids(samples)
    if selected is None:
        oov = {
            "n_target_tokens": len(targets),
            "n_outside_selected": 0,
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
        "wilson95": _wilson(n_ok, len(rows)),
        "numeric": _subset(rows, lambda r: r["answer_type"] == "numeric"),
        "word": _subset(rows, lambda r: r["answer_type"] == "word"),
        "old": _subset(rows, lambda r: r["origin"] == "old"),
        "new": _subset(rows, lambda r: r["origin"] == "new"),
        "action_counts": actions,
        "action_errors": action_errors,
        **_tf_metrics(model, samples, device),
        "oov": oov,
        "fail_head": [
            {
                "id": r["id"],
                "origin": r["origin"],
                "answer_type": r["answer_type"],
                "action": r["action"],
                "generated_text": (r["generated_text"] or "")[:160],
                "gold_answer": r["gold_answer"],
            }
            for r in fails[:16]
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


def paired_diff(a_rows, b_rows, n_boot=2000, seed=0):
    by_id_a = {r["id"]: r for r in a_rows}
    by_id_b = {r["id"]: r for r in b_rows}
    ids = sorted(set(by_id_a) & set(by_id_b))
    diffs = [
        int(by_id_a[i]["verifier_ok"]) - int(by_id_b[i]["verifier_ok"]) for i in ids
    ]
    if not diffs:
        return {"n": 0, "mean": 0.0, "low": 0.0, "high": 0.0}
    rng = random.Random(seed)
    boots = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "n": n,
        "mean": sum(diffs) / n,
        "low": boots[int(0.025 * (n_boot - 1))],
        "high": boots[int(0.975 * (n_boot - 1))],
        "a_only": sum(1 for d in diffs if d == 1),
        "b_only": sum(1 for d in diffs if d == -1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"))
    ap.add_argument("--adapter")
    ap.add_argument("--monolithic-ckpt")
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(ROOT / "data-gen" / "hive-v3" / "biology"))
    ap.add_argument("--theory-dir", default=str(ROOT / "data-gen" / "hive-v3" / "math-theory"))
    ap.add_argument("--train-phrasings", type=int)
    ap.add_argument("--domain", choices=["math", "biology"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument(
        "--action-temperature",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "calibration.json"),
    )
    ap.add_argument(
        "--audit-trace",
        help="write per-query JSONL audit traces (off by default)",
    )
    ap.add_argument("--audit-lens", action="store_true")
    args = ap.parse_args()
    if not args.adapter and not args.monolithic_ckpt:
        raise SystemExit("need --adapter or --monolithic-ckpt")
    if args.audit_trace:
        Path(args.audit_trace).unlink(missing_ok=True)

    data = load_domain_data(
        Path(args.v2_dir),
        Path(args.bio_dir),
        fraction=1.0,
        seed=0,
        theory_dir=Path(args.theory_dir),
        train_phrasings=args.train_phrasings,
    )
    if args.domain == "math":
        splits = {
            "train": data["math"]["train_theory_examples"],
            "val": [e for e in data["math"]["val_examples"] if e.get("family") == "matematica"],
            "test": data["math"]["test_parts"]["theory"],
        }
        theory = True
        train_samples = data["math"]["train_pools"][0][1]
    else:
        splits = {
            "train": None,
            "val": data["biology"]["val_examples"],
            "test": data["biology"]["test_examples"],
        }
        theory = False
        train_samples = data["biology"]["train_pools"][0][1]
        # train examples are not stored as a dedicated list; rebuild from jsonl via loader fields
        splits["train"] = [
            json.loads(line)
            for line in (Path(args.bio_dir) / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.train_phrasings is not None:
            splits["train"] = [
                row
                for row in splits["train"]
                if int(row.get("phrasing", 0)) < args.train_phrasings
            ]
            train_samples = data["biology"]["train_pools"][0][1]

    samples = {
        "train": train_samples if args.domain == "biology" else _samples_for(splits["train"], True),
        "val": _samples_for(splits["val"], theory),
        "test": _samples_for(splits["test"], theory),
    }
    if args.domain == "math":
        samples["train"] = data["math"]["train_pools"][0][1]

    model, ck = _load_model(args.base, args.adapter, args.monolithic_ckpt, args.device)
    selected = _selected_ids(ck)
    graph_path = Path(args.v2_dir) / "graph.json"
    temperature = _base_action_temperature(args.action_temperature)

    report = {
        "arm": args.arm,
        "domain": args.domain,
        "seed": args.seed,
        "adapter": args.adapter,
        "monolithic_ckpt": args.monolithic_ckpt,
        "n_selected_rows": None if selected is None else len(selected),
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

    selected_for_oov = None if selected is None else selected
    requested = [s.strip() for s in args.splits.split(",") if s.strip()]
    for split in requested:
        if split not in splits:
            raise SystemExit(f"unknown split: {split}")
        report["splits"][split] = _eval_split(
            model,
            splits[split],
            samples[split],
            graph_path,
            temperature,
            args.device,
            selected_for_oov,
            theory,
            audit_out=args.audit_trace,
            audit_lens=args.audit_lens,
            audit_seed=args.seed,
            audit_module=args.domain if args.adapter else "monolithic",
            audit_base_ckpt=args.monolithic_ckpt or args.base,
            audit_adapter_ckpt=args.adapter,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "arm": args.arm,
        "domain": args.domain,
        "seed": args.seed,
        "n_selected_rows": report["n_selected_rows"],
        "n_trainable": report["n_trainable"],
    }
    for split in requested:
        d = report["splits"][split]
        summary[split] = {
            "exact": d["exact"],
            "n_ok": d["n_ok"],
            "n": d["n"],
            "numeric": d["numeric"],
            "word": d["word"],
            "old": d["old"],
            "new": d["new"],
            "tf_tok_acc": d["tf_tok_acc"],
            "actions": d["action_counts"],
            "action_errors": d["action_errors"],
            "oov": d["oov"]["n_outside_selected"],
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
