"""Evaluate Hive math adapters with optional trained embedding rows.

Reports theory exact match, teacher-forced token accuracy, arithmetic exact
match, and how many val/test theory target tokens sit outside the selected
row set. Adapter is forced on for every prompt.
"""

from __future__ import annotations

import argparse
import json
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

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")


def _load_math_model(base_path, adapter_path, mono_ckpt, device):
    if mono_ckpt:
        model, _, _ = load_model(str(mono_ckpt), device, extend=True)
        model.eval()
        return model, None
    model, _, _ = load_model(str(base_path), device, extend=True)
    ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
    apply_adapter(model, ck)
    model.eval()
    return model, ck


@torch.no_grad()
def _theory_tf(model, examples, device, max_len=128):
    samples = [theory_sample(e["prompt"], e["verify"]["expected"]) for e in examples]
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
        "n": len(examples),
        "tf_loss": tot / max(wsum, 1.0),
        "tf_tok_acc": tok_ok / max(tok_n, 1),
        "tf_seq_acc": seq_ok / max(len(examples), 1),
        "tf_tok_ok": tok_ok,
        "tf_tok_n": tok_n,
    }


def _exact_summary(rows):
    n = len(rows)
    n_ok = sum(1 for r in rows if r["verifier_ok"])
    actions = {}
    for r in rows:
        actions[r["action"]] = actions.get(r["action"], 0) + 1
    return {
        "n": n,
        "exact": n_ok / max(n, 1),
        "n_ok": n_ok,
        "action_counts": actions,
    }


def _eval_examples(model, examples, graph_path, temperature, device):
    raw = _eval_rows(
        model,
        examples,
        graph_path,
        temperature,
        device,
        grammar=False,
    )
    rows = []
    for ex, r in zip(examples, raw):
        rows.append(
            {
                "id": ex["id"],
                "split": ex.get("split"),
                "prompt": ex["prompt"],
                "gold_answer": ex["verify"]["expected"]
                if isinstance(ex["verify"]["expected"], str)
                else ex.get("target_text"),
                "action": r["pred"],
                "generated_text": r.get("final")
                if r["pred"] == "answer"
                else r.get("call_text", ""),
                "verifier_ok": bool(r["ok"]),
                "verifier_reason": r.get("reason"),
            }
        )
    return rows


def _selected_ids(ck) -> set[int] | None:
    if not ck:
        return None
    wte = ck.get("wte")
    if not wte:
        return set()
    if wte.get("mode") == "full":
        return None
    return {int(i) for i in wte["row_ids"].tolist()}


def _oov(samples, selected):
    targets = target_token_ids(samples)
    if selected is None:
        return {
            "n_target_tokens": len(targets),
            "n_outside_selected": 0,
            "outside_ids": [],
            "coverage": "full-table",
        }
    outside = sorted(targets - selected)
    return {
        "n_target_tokens": len(targets),
        "n_outside_selected": len(outside),
        "outside_ids": outside,
        "coverage": "selected-rows",
    }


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

    data = load_domain_data(Path(args.v2_dir), Path(args.bio_dir), fraction=1.0, seed=0)
    math = data["math"]
    theory = {
        "train": math["train_theory_examples"],
        "val": [e for e in math["val_examples"] if e["subtype"] == "theory"],
        "test": math["test_parts"]["theory"],
    }
    arithmetic = math["test_parts"]["arithmetic"]
    model, ck = _load_math_model(
        args.base, args.adapter, args.monolithic_ckpt, args.device
    )
    selected = _selected_ids(ck)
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
        row_params = 0
        if ck.get("wte"):
            row_params = int(ck["wte"]["weight"].numel())
        report["n_lora_params"] = adapter_params
        report["n_row_params"] = row_params
        report["n_trainable"] = adapter_params + row_params
        report["trainable_share_of_base"] = (adapter_params + row_params) / BASE_PARAM_COUNT
    else:
        report["n_trainable"] = BASE_PARAM_COUNT
        report["trainable_share_of_base"] = 1.0

    for split, examples in theory.items():
        rows = _eval_examples(model, examples, graph_path, temperature, args.device)
        tf = _theory_tf(model, examples, args.device)
        samples = [theory_sample(e["prompt"], e["verify"]["expected"]) for e in examples]
        report["splits"][f"theory_{split}"] = {
            **_exact_summary(rows),
            **tf,
            "oov": _oov(samples, selected if selected is not None else set()),
            "examples": rows,
        }
        # Full-table and monolithic train every row, so OOV is zero by definition.
        if selected is None:
            report["splits"][f"theory_{split}"]["oov"] = _oov(samples, None)

    arith_rows = _eval_examples(
        model, arithmetic, graph_path, temperature, args.device
    )
    report["splits"]["arithmetic_test"] = {
        **_exact_summary(arith_rows),
        "examples": arith_rows,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "theory_train_exact": report["splits"]["theory_train"]["exact"],
        "theory_val_exact": report["splits"]["theory_val"]["exact"],
        "theory_test_exact": report["splits"]["theory_test"]["exact"],
        "theory_train_tf_tok": report["splits"]["theory_train"]["tf_tok_acc"],
        "arithmetic_test_exact": report["splits"]["arithmetic_test"]["exact"],
        "n_selected_rows": report["n_selected_rows"],
        "val_oov": report["splits"]["theory_val"]["oov"]["n_outside_selected"],
        "test_oov": report["splits"]["theory_test"]["oov"]["n_outside_selected"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
