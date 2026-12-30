"""Summarize Hive v3 eval dumps into a compact JSON report."""

from __future__ import annotations

import json
from pathlib import Path

from hive_v3_eval import paired_diff

EVAL = Path(r"E:\Proyectos\faku-org\cortex\runs\hive-v3-expand\eval")
RUNS = Path(r"E:\Proyectos\faku-org\cortex\runs\hive-v3-expand")
OUT = Path(__file__).resolve().parent.parent / "docs" / "hive-v3-results"


def load(name: str) -> dict:
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def split_brief(split: dict) -> dict:
    return {
        "n_ok": split["n_ok"],
        "n": split["n"],
        "exact": split["exact"],
        "numeric": split["numeric"],
        "word": split["word"],
        "old": split["old"],
        "new": split["new"],
        "tf_tok_acc": split["tf_tok_acc"],
        "action_errors": split["action_errors"],
        "actions": split["action_counts"],
        "oov": split["oov"]["n_outside_selected"],
    }


def arm_brief(report: dict, run_id: str | None) -> dict:
    summary = None
    if run_id:
        p = RUNS / run_id / "summary.json"
        if p.exists():
            summary = json.loads(p.read_text(encoding="utf-8"))
    return {
        "arm": report["arm"],
        "domain": report["domain"],
        "seed": report["seed"],
        "n_selected_rows": report["n_selected_rows"],
        "n_trainable": report["n_trainable"],
        "trainable_share_of_base": report["trainable_share_of_base"],
        "train": split_brief(report["splits"]["train"]),
        "val": split_brief(report["splits"]["val"]),
        "test": split_brief(report["splits"]["test"]),
        "best_step": None if not summary else summary.get("best_step"),
        "elapsed_s": None if not summary else summary.get("elapsed_s"),
        "peak_vram_gb": None if not summary else summary.get("peak_vram_gb"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    pairs = []
    jobs = []
    for seed in (0, 1, 2):
        jobs.append(("math", "selective", seed, f"math-selective-s{seed}.json", f"math-selective-s{seed}"))
        jobs.append(("biology", "selective", seed, f"bio-selective-s{seed}.json", f"bio-selective-s{seed}"))
        jobs.append(("math", "monolithic", seed, f"math-mono-s{seed}.json", f"mono-s{seed}"))
        jobs.append(("biology", "monolithic", seed, f"bio-mono-s{seed}.json", f"mono-s{seed}"))
    jobs.append(("math", "lora", 0, "math-lora-s0.json", "math-lora-s0"))
    jobs.append(("biology", "lora", 0, "bio-lora-s0.json", "bio-lora-s0"))
    for phr in (2, 4):
        jobs.append(("math", f"selective-p{phr}", 0, f"math-selective-s0-p{phr}.json", f"math-selective-s0-p{phr}"))
        jobs.append(("biology", f"selective-p{phr}", 0, f"bio-selective-s0-p{phr}.json", f"bio-selective-s0-p{phr}"))

    loaded = {}
    for domain, arm, seed, fname, run_id in jobs:
        path = EVAL / fname
        if not path.exists():
            continue
        report = load(fname)
        loaded[(domain, arm, seed)] = report
        brief = arm_brief(report, run_id)
        rows.append(brief)
        (OUT / fname).write_text(json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for seed in (0, 1, 2):
        for domain in ("math", "biology"):
            sel = loaded.get((domain, "selective", seed))
            mono = loaded.get((domain, "monolithic", seed))
            if not sel or not mono:
                continue
            pairs.append(
                {
                    "domain": domain,
                    "seed": seed,
                    "split": "test",
                    "selective_minus_monolithic": paired_diff(
                        sel["splits"]["test"]["examples"],
                        mono["splits"]["test"]["examples"],
                    ),
                }
            )

    math_sel = [loaded[("math", "selective", s)]["n_trainable"] for s in (0, 1, 2) if ("math", "selective", s) in loaded]
    bio_sel = [loaded[("biology", "selective", s)]["n_trainable"] for s in (0, 1, 2) if ("biology", "selective", s) in loaded]
    summary = {
        "arms": rows,
        "paired_test": pairs,
        "combined_trainable": None,
    }
    if math_sel and bio_sel:
        total = math_sel[0] + bio_sel[0]
        summary["combined_trainable"] = {
            "math": math_sel[0],
            "biology": bio_sel[0],
            "sum": total,
            "share": total / 123_999_744,
            "excludes_routing": True,
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"n_arms": len(rows), "n_pairs": len(pairs), "combined": summary["combined_trainable"]}, indent=2))


if __name__ == "__main__":
    main()
