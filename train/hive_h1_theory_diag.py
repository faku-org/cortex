"""Hive H1 theory diagnosis (D1-D4 helpers).

D1: dump per-example theory predictions on train/val/test for the expanded
    math adapter forced (same as C oracle for math) and expanded monolothic B,
    for seeds 0, 1, 2.
D2: exact match on the 96 theory train examples for A and B.
D3: verify max_len truncation, loss coverage, sampled theory share, selected
    checkpoint and action counts on theory prompts.
D4 evaluation helper: exact match and masked token loss for a theory-only
    adapter on train and val.

Run the full D1-D3 diagnosis:
  python train/hive_h1_theory_diag.py --mode d1 \
    --out-dir docs/hive-h1-results/theory-diagnosis --device cuda
"""

import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import load_model
from hive_h1_data import load_domain_data
from hive_h1_eval import (
    _base_action_temperature,
    _eval_rows,
    _load_adapter_model,
)
from hive_h1_train import collate_fixed
from math_data import theory_sample
from sft_format import encode, to_xy

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)


def _theory_examples(data: dict) -> dict[str, list[dict]]:
    val = [e for e in data["math"]["val_examples"] if e["subtype"] == "theory"]
    test = [e for e in data["math"]["test_examples"] if e["subtype"] == "theory"]
    return {
        "train": data["math"]["train_theory_examples"],
        "val": val,
        "test": test,
    }


def _theory_samples(examples: list[dict]) -> list:
    return [theory_sample(e["prompt"], e["verify"]["expected"]) for e in examples]


def _row_example(ex: dict, r: dict) -> dict:
    return {
        "id": ex["id"],
        "split": ex["split"],
        "prompt": ex["prompt"],
        "gold_answer": ex["verify"]["expected"],
        "gold_action": ex["target_action"],
        "action": r["pred"],
        "generated_text": r.get("final")
        if r["pred"] == "answer"
        else r.get("call_text", ""),
        "call_text": r.get("call_text", ""),
        "verifier_ok": bool(r["ok"]),
        "verifier_reason": r.get("reason"),
        "confidence": r.get("conf"),
        "probs": r.get("probs"),
    }


def _eval_examples(model, examples, graph_path, t_action, device):
    rows = _eval_rows(
        model,
        examples,
        graph_path,
        t_action,
        device,
        grammar=False,
    )
    return rows


def _evaluate_to_files(
    arm: str,
    seed: int,
    model,
    examples: list[dict],
    graph_path: Path,
    t_action: float,
    device,
    out_dir: Path,
    file_prefix: str | None = None,
) -> dict:
    rows = _eval_examples(model, examples, graph_path, t_action, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_summary = {}
    by_split = {}
    for ex, row in zip(examples, rows):
        by_split.setdefault(ex["split"], []).append((ex, row))
    for split, pairs in by_split.items():
        dumped = [_row_example(ex, row) for ex, row in pairs]
        n = len(dumped)
        exact = sum(1 for d in dumped if d["verifier_ok"]) / n if n else None
        actions = Counter(d["action"] for d in dumped)
        payload = {
            "arm": arm,
            "seed": seed,
            "split": split,
            "n": n,
            "exact": exact,
            "action_counts": dict(sorted(actions.items())),
            "examples": dumped,
        }
        name = f"{file_prefix or f'seed{seed}-{arm}'}-{split}.json"
        (out_dir / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        split_summary[split] = {
            "file": name,
            "n": n,
            "exact": exact,
            "action_counts": dict(sorted(actions.items())),
        }
    return split_summary


def token_loss(model, samples, max_len, device, batch_size=8):
    use_cuda = device.startswith("cuda")
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model.eval()
    tot, wsum = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            x, y, w = collate_fixed(samples[i : i + batch_size], max_len, 1.0, device)
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                logits, _ = model(x)
            ce = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                y.view(-1),
                reduction="none",
            ).view_as(w)
            tot += (ce * w).sum().item()
            wsum += w.sum().item()
    return tot / max(wsum, 1.0)


def _last_train_loss(metrics_path: Path):
    if not metrics_path.exists():
        return None
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train = [r for r in rows if r.get("split") == "train"]
    return train[-1]["loss"] if train else None


def _metrics_val_at_best(metrics_path: Path, best_step: int):
    if not metrics_path.exists():
        return None
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "val" and row.get("step") == best_step:
            return {
                "step": best_step,
                "loss": row.get("loss"),
                "parts": row.get("parts"),
            }
    return None


def run_d1_d3(args) -> None:
    from hive_h1_data import load_domain_data as _load

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    data = _load(Path(args.v2_dir), Path(args.bio_dir), fraction=1.0, seed=0)
    examples_by_split = _theory_examples(data)
    combined = (
        examples_by_split["train"]
        + examples_by_split["val"]
        + examples_by_split["test"]
    )
    graph_path = Path(args.v2_dir) / "graph.json"
    t_action = _base_action_temperature()

    d1_summary = {"A_math_adapter_forced": {}, "B_monolithic": {}}
    d2_summary = {"A_math_adapter_forced": {}, "B_monolithic": {}}
    models = {}
    for seed in SEEDS:
        adapter = ROOT / "runs" / f"hive-h1-data2-modular-s{seed}-math" / "adapter.pt"
        mono = ROOT / "runs" / f"hive-h1-data2-monolithic-s{seed}" / "ckpt" / "best.pt"
        a_model = _load_adapter_model(str(ROOT / args.base), str(adapter), device)
        b_model, _, _ = load_model(str(mono), device, extend=True)
        b_model.eval()
        for arm, model in (
            ("A_math_adapter_forced", a_model),
            ("B_monolithic", b_model),
        ):
            split_summary = _evaluate_to_files(
                arm,
                seed,
                model,
                combined,
                graph_path,
                t_action,
                device,
                out_dir,
            )
            d1_summary[arm][str(seed)] = split_summary
            d2_summary[arm][str(seed)] = split_summary["train"]["exact"]
            print(
                f"[diag] {arm} seed {seed}: "
                + " ".join(
                    f"{split}={split_summary[split]['exact']:.4f}"
                    for split in ("train", "val", "test")
                ),
                flush=True,
            )
        models[seed] = (a_model, b_model)

    # D3 static checks: lengths, truncation, loss coverage of theory samples.
    max_len = int(args.max_len)
    lengths = {}
    for split in ("train", "val", "test"):
        samples = _theory_samples(examples_by_split[split])
        prompt_lens, response_lens, total_lens = [], [], []
        answer_lens = []
        truncated = 0
        uncovered_response = 0
        prompt_in_loss = 0
        action_weight_ok = 0
        full_coverage = 0
        for ex, sample in zip(examples_by_split[split], samples):
            ids = sample.ids
            total = len(ids)
            prompt_len = sample.action_pos
            response_len = total - prompt_len
            answer_len = len(encode(ex["verify"]["expected"]))
            prompt_lens.append(prompt_len)
            response_lens.append(response_len)
            total_lens.append(total)
            answer_lens.append(answer_len)
            if total > max_len + 1:
                truncated += 1
            x, y, w = to_xy(sample, max_len, args.action_weight)
            # Target positions: 0..action_pos-2 are prompt tokens, action is
            # action_pos-1, answer+end follow.
            prompt_targets = w[: max(0, prompt_len - 1)]
            response_targets = w[prompt_len - 1 :]
            action_target = w[prompt_len - 1] if prompt_len - 1 < len(w) else 0.0
            all_prompt_masked = all(v == 0.0 for v in prompt_targets)
            all_response_mask_nonzero = len(response_targets) == response_len and all(
                v > 0.0 for v in response_targets
            )
            if all_prompt_masked:
                prompt_in_loss += 1
            if not all_response_mask_nonzero:
                uncovered_response += 1
            if abs(action_target - args.action_weight) < 1e-9:
                action_weight_ok += 1
            if (
                all_prompt_masked
                and all_response_mask_nonzero
                and action_target == args.action_weight
            ):
                full_coverage += 1
        n = len(samples)
        lengths[split] = {
            "n": n,
            "prompt_tokens": {
                "min": min(prompt_lens),
                "max": max(prompt_lens),
                "mean": round(sum(prompt_lens) / n, 2),
            },
            "response_tokens_action_answer_end": {
                "min": min(response_lens),
                "max": max(response_lens),
                "mean": round(sum(response_lens) / n, 2),
            },
            "answer_tokens": {
                "min": min(answer_lens),
                "max": max(answer_lens),
                "mean": round(sum(answer_lens) / n, 2),
            },
            "total_ids": {
                "min": min(total_lens),
                "max": max(total_lens),
                "mean": round(sum(total_lens) / n, 2),
            },
            "max_len": max_len,
            "truncation_threshold_ids": max_len + 1,
            "truncated_count": truncated,
            "prompt_all_masked_count": prompt_in_loss,
            "response_covered_count": n - uncovered_response,
            "action_weight_ok_count": action_weight_ok,
            "full_coverage_count": full_coverage,
        }

    # D3 actual theory share of sampled batches, replaying trainer draw order.
    def simulate_sampling(
        arm_name, seed, theory_ratio, theory_pool, steps, batch, accum
    ):
        rng = random.Random(int(seed))
        theory = 0
        math_draws = 0
        total = 0
        per_step_theory = []
        for _ in range(int(steps)):
            step_theory = 0
            for _ in range(int(batch) * int(accum)):
                if arm_name == "modular":
                    name = rng.choices(
                        ["theory", "arithmetic"],
                        weights=[theory_ratio, 1.0 - theory_ratio],
                    )[0]
                    rng.choice(range(theory_pool if name == "theory" else 1000))
                    math_draws += 1
                    if name == "theory":
                        theory += 1
                        step_theory += 1
                else:
                    domain = "math" if rng.random() < 0.5 else "biology"
                    if domain == "math":
                        name = rng.choices(
                            ["theory", "arithmetic"],
                            weights=[theory_ratio, 1.0 - theory_ratio],
                        )[0]
                        rng.choice(range(theory_pool if name == "theory" else 1000))
                        math_draws += 1
                        if name == "theory":
                            theory += 1
                            step_theory += 1
                    else:
                        rng.choice(range(344))
                total += 1
            per_step_theory.append(step_theory)
        return {
            "seed": int(seed),
            "steps": int(steps),
            "batch_size": int(batch),
            "grad_accum": int(accum),
            "total_draws": total,
            "theory_draws": theory,
            "theory_share": theory / total if total else None,
            "math_draws": math_draws,
            "theory_share_within_math": theory / math_draws if math_draws else None,
            "steps_with_zero_theory": sum(1 for v in per_step_theory if v == 0),
        }

    sampling = {"A_math_adapter": {}, "B_monolithic": {}}
    for seed in SEEDS:
        sampling["A_math_adapter"][str(seed)] = simulate_sampling(
            "modular", seed, 0.5, len(data["math"]["train_pools"][0][1]), 300, 8, 2
        )
        sampling["B_monolithic"][str(seed)] = simulate_sampling(
            "monolithic", seed, 0.5, len(data["math"]["train_pools"][0][1]), 600, 8, 2
        )

    # D3 selected checkpoint step and criterion.
    checkpoints = {"A_math_adapter": {}, "B_monolithic": {}}
    for seed in SEEDS:
        for name, run_id in (
            ("A_math_adapter", f"hive-h1-data2-modular-s{seed}-math"),
            ("B_monolithic", f"hive-h1-data2-monolithic-s{seed}"),
        ):
            run_dir = ROOT / "runs" / run_id
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            best_step = int(summary["best_step"])
            checkpoints[name][str(seed)] = {
                "run": run_id,
                "best_step": best_step,
                "max_steps": int(summary["steps"]),
                "best_val": summary["best_val"],
                "eval_interval": int(config["train"]["eval_interval"]),
                "max_len": int(config["train"]["max_len"]),
                "theory_ratio": float(config["train"]["theory_ratio"]),
                "selected_at_last_eval": best_step == int(config["train"]["max_steps"]),
                "best_val_parts": _metrics_val_at_best(
                    run_dir / "metrics.jsonl", best_step
                ),
                "criterion": (
                    "lowest validation masked token CE, step 1..300 evaluated every "
                    "50 steps and at final step; modular metric is the mean of the "
                    "math theory and math arithmetic validation parts (eval "
                    "action_weight=1.0)"
                    if name == "A_math_adapter"
                    else "lowest validation masked token CE, step 1..600 evaluated "
                    "every 100 steps and at final step; metric is 0.5*(mean(math "
                    "theory, math arithmetic) + biology) (eval action_weight=1.0)"
                ),
            }

    # D3 base actions on theory prompts (final guarded A uses base on math).
    base_model, _, _ = load_model(str(ROOT / args.base), device, extend=True)
    base_model.eval()
    base_actions = {}
    for split in ("train", "val", "test"):
        split_rows = _eval_examples(
            base_model,
            examples_by_split[split],
            graph_path,
            t_action,
            device,
        )
        counts = Counter(r["pred"] for r in split_rows)
        base_actions[split] = {
            "n": len(split_rows),
            "exact": sum(bool(r["ok"]) for r in split_rows) / len(split_rows),
            "action_counts": dict(sorted(counts.items())),
        }

    # Action counts on theory prompts from D1 dumps.
    theory_action_counts = {"A_math_adapter_forced": {}, "B_monolithic": {}}
    for arm in ("A_math_adapter_forced", "B_monolithic"):
        for split in ("train", "val", "test"):
            counts = Counter()
            total = 0
            for seed in SEEDS:
                info = d1_summary[arm][str(seed)][split]
                total += info["n"]
                counts.update(info["action_counts"])
            theory_action_counts[arm][split] = {
                "n": total,
                "action_counts": dict(sorted(counts.items())),
                "execute_count": counts.get("execute", 0),
            }

    payload = {
        "generated_at": datetime.now().isoformat(),
        "device": device,
        "d1_d2": d1_summary,
        "d2_train_exact": d2_summary,
        "d3": {
            "theory_lengths_and_mask": lengths,
            "sampled_theory_share": sampling,
            "checkpoints": checkpoints,
            "theory_action_counts": theory_action_counts,
            "base_actions_on_theory": base_actions,
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[diag] wrote {out_dir / 'summary.json'}", flush=True)
    del models
    torch.cuda.empty_cache()


def run_eval_theory_adapter(args) -> None:
    device = args.device
    data = load_domain_data(
        Path(args.v2_dir),
        Path(args.bio_dir),
        fraction=1.0,
        seed=0,
        theory_train_limit=args.theory_train_limit,
    )
    examples_by_split = _theory_examples(data)
    graph_path = Path(args.v2_dir) / "graph.json"
    t_action = _base_action_temperature()
    model = _load_adapter_model(str(ROOT / args.base), str(Path(args.adapter)), device)
    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "adapter": str(Path(args.adapter)),
        "theory_train_limit": args.theory_train_limit,
        "max_len": int(args.max_len),
        "metrics": {},
    }
    for split in ("train", "val"):
        examples = examples_by_split[split]
        samples = _theory_samples(examples)
        rows = _eval_examples(model, examples, graph_path, t_action, device)
        dumped = [_row_example(ex, row) for ex, row in zip(examples, rows)]
        result["metrics"][split] = {
            "n": len(examples),
            "exact": sum(bool(d["verifier_ok"]) for d in dumped) / len(dumped),
            "action_counts": dict(sorted(Counter(d["action"] for d in dumped).items())),
            "loss": token_loss(model, samples, args.max_len, device),
            "per_example": dumped,
        }
    if args.run_dir:
        run_dir = Path(args.run_dir)
        summary_path = run_dir / "summary.json"
        config_path = run_dir / "config.json"
        metrics_path = run_dir / "metrics.jsonl"
        if summary_path.exists():
            result["run_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            result["run_config"] = {
                "data": cfg.get("data"),
                "lora": cfg.get("lora"),
                "train": cfg.get("train"),
            }
        result["last_logged_train_loss"] = _last_train_loss(metrics_path)
        result["val_logged_at_best"] = _metrics_val_at_best(
            metrics_path,
            int(result.get("run_summary", {}).get("best_step", 0)),
        )
    out_dir.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[eval-theory] {args.adapter}: "
        + " ".join(
            f"{split} exact={result['metrics'][split]['exact']:.4f} "
            f"loss={result['metrics'][split]['loss']:.4f}"
            for split in ("train", "val")
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["d1", "eval-theory"], default="d1")
    ap.add_argument(
        "--base",
        default=str(ROOT / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    )
    ap.add_argument("--v2-dir", default=str(ROOT / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(ROOT / "data-gen" / "out-bio"))
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "docs" / "hive-h1-results" / "theory-diagnosis"),
    )
    ap.add_argument("--adapter")
    ap.add_argument("--run-dir")
    ap.add_argument("--out")
    ap.add_argument("--theory-train-limit", type=int)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--action-weight", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.mode == "d1":
        run_d1_d3(args)
    else:
        if not args.adapter or not args.out:
            raise SystemExit("eval-theory requires --adapter and --out")
        run_eval_theory_adapter(args)


if __name__ == "__main__":
    main()
