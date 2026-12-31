"""Summarize Hive v3 generalization eval dumps."""

from __future__ import annotations

import json
import re
from pathlib import Path

from hive_v3_eval import paired_diff

EVAL = Path(r"E:\Proyectos\faku-org\cortex\runs\hive-v3-gen\eval")
RUNS = Path(r"E:\Proyectos\faku-org\cortex\runs\hive-v3-gen")
OUT = Path(__file__).resolve().parent.parent / "docs" / "hive-v3-gen-results"
NUMERIC_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _emitted_type(text: str) -> str:
    s = (text or "").strip()
    if NUMERIC_RE.fullmatch(s):
        return "numeric"
    if s:
        return "word"
    return "empty"


def confusion(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        gold = row["answer_type"]
        pred = _emitted_type(row.get("generated_text") or "")
        key = f"{gold}->{pred}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def error_kinds(rows: list[dict]) -> dict:
    kinds: dict[str, int] = {}
    for row in rows:
        if row["verifier_ok"]:
            kinds["correct"] = kinds.get("correct", 0) + 1
            continue
        gold = row["answer_type"]
        pred = _emitted_type(row.get("generated_text") or "")
        if pred != gold and pred != "empty":
            key = "answer_type"
        else:
            key = "wrong_same_type"
        kinds[key] = kinds.get(key, 0) + 1
    return kinds


def split_brief(split: dict) -> dict:
    rows = split["examples"]
    return {
        "n_ok": split["n_ok"],
        "n": split["n"],
        "exact": split["exact"],
        "numeric": split["numeric"],
        "word": split["word"],
        "confusion": confusion(rows),
        "error_kinds": error_kinds(rows),
        "action_errors": split.get("action_errors"),
    }


def holdout_brief(report: dict) -> dict:
    rows = report["examples"]
    return {
        "n_ok": report["n_ok"],
        "n": report["n"],
        "exact": report["exact"],
        "numeric": report["numeric"],
        "word": report["word"],
        "confusion": confusion(rows),
        "error_kinds": error_kinds(rows),
    }


def run_meta(run_id: str) -> dict:
    path = RUNS / run_id / "summary.json"
    if not path.exists():
        return {}
    summary = load(path)
    return {
        "best_step": summary.get("best_step"),
        "elapsed_s": summary.get("elapsed_s"),
        "peak_vram_gb": summary.get("peak_vram_gb"),
        "n_trainable": summary.get("n_trainable"),
        "n_selected_rows": summary.get("n_selected_rows"),
        "trainable_share_of_base": summary.get("trainable_share_of_base"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arms = {
        "orig-selective": {
            "math": "orig-math-selective-s{seed}",
            "biology": "orig-bio-selective-s{seed}",
            "math_eval": "orig-math-selective-s{seed}-math-train-val-test.json",
            "bio_eval": "orig-bio-selective-s{seed}-biology-train-val-test.json",
            "math_hold": "orig-math-selective-s{seed}-math-holdout.json",
            "bio_hold": "orig-bio-selective-s{seed}-biology-holdout.json",
            "arith": "orig-math-selective-s{seed}-arith.json",
        },
        "aug-selective": {
            "math": "aug-math-all-s{seed}",
            "biology": "aug-bio-all-s{seed}",
            "math_eval": "aug-math-all-s{seed}-math-train-val-test.json",
            "bio_eval": "aug-bio-all-s{seed}-biology-train-val-test.json",
            "math_hold": "aug-math-all-s{seed}-math-holdout.json",
            "bio_hold": "aug-bio-all-s{seed}-biology-holdout.json",
            "arith": "aug-math-all-s{seed}-arith.json",
        },
        "orig-mono": {
            "math": "orig-mono-s{seed}",
            "biology": "orig-mono-s{seed}",
            "math_eval": "orig-mono-s{seed}-math-train-val-test.json",
            "bio_eval": "orig-mono-s{seed}-biology-train-val-test.json",
            "math_hold": "orig-mono-s{seed}-math-holdout.json",
            "bio_hold": "orig-mono-s{seed}-biology-holdout.json",
            "arith": "orig-mono-s{seed}-arith.json",
        },
        "aug-mono": {
            "math": "aug-mono-s{seed}",
            "biology": "aug-mono-s{seed}",
            "math_eval": "aug-mono-s{seed}-math-train-val-test.json",
            "bio_eval": "aug-mono-s{seed}-biology-train-val-test.json",
            "math_hold": "aug-mono-s{seed}-math-holdout.json",
            "bio_hold": "aug-mono-s{seed}-biology-holdout.json",
            "arith": "aug-mono-s{seed}-arith.json",
        },
    }
    loaded: dict[tuple, dict] = {}
    rows = []
    missing = []
    for arm, spec in arms.items():
        for seed in (0, 1, 2):
            math_path = EVAL / spec["math_eval"].format(seed=seed)
            bio_path = EVAL / spec["bio_eval"].format(seed=seed)
            math_hold = EVAL / spec["math_hold"].format(seed=seed)
            bio_hold = EVAL / spec["bio_hold"].format(seed=seed)
            arith_path = EVAL / spec["arith"].format(seed=seed)
            needed = [math_path, bio_path, math_hold, bio_hold, arith_path]
            if not all(p.exists() for p in needed):
                missing.extend(str(p) for p in needed if not p.exists())
                continue
            math_rep = load(math_path)
            bio_rep = load(bio_path)
            math_h = load(math_hold)
            bio_h = load(bio_hold)
            arith = load(arith_path)
            loaded[(arm, "math", seed)] = math_rep
            loaded[(arm, "biology", seed)] = bio_rep
            loaded[(arm, "math-holdout", seed)] = math_h
            loaded[(arm, "biology-holdout", seed)] = bio_h
            brief = {
                "arm": arm,
                "seed": seed,
                "math": {
                    "train": split_brief(math_rep["splits"]["train"]),
                    "val": split_brief(math_rep["splits"]["val"]),
                    "test": split_brief(math_rep["splits"]["test"]),
                    "holdout": holdout_brief(math_h),
                    "run": run_meta(spec["math"].format(seed=seed)),
                    "n_trainable": math_rep.get("n_trainable"),
                    "n_selected_rows": math_rep.get("n_selected_rows"),
                },
                "biology": {
                    "train": split_brief(bio_rep["splits"]["train"]),
                    "val": split_brief(bio_rep["splits"]["val"]),
                    "test": split_brief(bio_rep["splits"]["test"]),
                    "holdout": holdout_brief(bio_h),
                    "run": run_meta(spec["biology"].format(seed=seed)),
                    "n_trainable": bio_rep.get("n_trainable"),
                    "n_selected_rows": bio_rep.get("n_selected_rows"),
                },
                "arith": arith,
            }
            rows.append(brief)

    pairs = []
    comparisons = [
        ("aug-selective", "orig-selective"),
        ("aug-selective", "aug-mono"),
        ("aug-mono", "orig-mono"),
        ("orig-selective", "orig-mono"),
        ("aug-selective", "orig-mono"),
    ]
    for left, right in comparisons:
        for seed in (0, 1, 2):
            for domain, key in (("math", "test"), ("biology", "test")):
                a = loaded.get((left, domain, seed))
                b = loaded.get((right, domain, seed))
                if not a or not b:
                    continue
                pairs.append(
                    {
                        "left": left,
                        "right": right,
                        "domain": domain,
                        "seed": seed,
                        "split": "test",
                        "diff": paired_diff(
                            a["splits"]["test"]["examples"],
                            b["splits"]["test"]["examples"],
                        ),
                    }
                )
            for domain in ("math", "biology"):
                a = loaded.get((left, f"{domain}-holdout", seed))
                b = loaded.get((right, f"{domain}-holdout", seed))
                if not a or not b:
                    continue
                pairs.append(
                    {
                        "left": left,
                        "right": right,
                        "domain": domain,
                        "seed": seed,
                        "split": "holdout",
                        "diff": paired_diff(a["examples"], b["examples"]),
                    }
                )

    combined = {}
    for arm in ("orig-selective", "aug-selective"):
        math_n = next(
            (r["math"]["n_trainable"] for r in rows if r["arm"] == arm and r["seed"] == 0),
            None,
        )
        bio_n = next(
            (r["biology"]["n_trainable"] for r in rows if r["arm"] == arm and r["seed"] == 0),
            None,
        )
        if math_n and bio_n:
            total = math_n + bio_n
            combined[arm] = {
                "math": math_n,
                "biology": bio_n,
                "sum": total,
                "share": total / 123_999_744,
            }

    summary = {"arms": rows, "paired": pairs, "combined_trainable": combined, "missing": missing}
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"n_arms": len(rows), "n_pairs": len(pairs), "missing": len(missing)}, indent=2))


if __name__ == "__main__":
    main()
