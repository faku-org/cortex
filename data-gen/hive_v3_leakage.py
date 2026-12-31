"""Automated overlap check between an augmented train set and held-out splits."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STOP = {
    "el", "la", "los", "las", "un", "una", "de", "del", "en", "y", "o",
    "que", "cual", "como", "se", "es", "son", "al", "por", "para", "con",
    "su", "sus", "lo", "a",
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9ñ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    return {tok for tok in _norm(text).split() if tok not in STOP and len(tok) > 2}


def _jaccard_sets(ta: set[str], tb: set[str]) -> float:
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _check(train_rows, held_rows, label):
    held_norm = {_norm(r["prompt"]) for r in held_rows}
    held_toks = [_tokens(r["prompt"]) for r in held_rows]
    exact = [r["id"] for r in train_rows if _norm(r["prompt"]) in held_norm]
    max_j = []
    high = []
    for row in train_rows:
        toks = _tokens(row["prompt"])
        best = max((_jaccard_sets(toks, ht) for ht in held_toks), default=0.0)
        max_j.append(best)
        if best >= 0.78:
            high.append({"id": row["id"], "jaccard": round(best, 3)})
    return {
        "split": label,
        "n_train": len(train_rows),
        "n_held": len(held_rows),
        "exact_prompt_overlap": len(exact),
        "exact_ids": exact[:12],
        "n_jaccard_ge_0.78": len(high),
        "high_examples": high[:8],
        "mean_max_jaccard": sum(max_j) / max(len(max_j), 1),
        "max_jaccard": max(max_j) if max_j else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default=str(ROOT / "hive-v3-aug"))
    ap.add_argument("--frozen", default=str(ROOT / "hive-v3"))
    ap.add_argument("--holdout", default=str(ROOT / "hive-v3-holdout"))
    ap.add_argument("--out", default=str(ROOT / "hive-v3-aug" / "leakage.json"))
    args = ap.parse_args()
    report = {}
    for domain, folder in (("math", "math-theory"), ("biology", "biology")):
        train = _read(Path(args.aug) / folder / "train.jsonl")
        added = [r for r in train if r.get("augmented")]
        report[domain] = {
            "all_train_vs_val": _check(
                train, _read(Path(args.frozen) / folder / "val.jsonl"), "val"
            ),
            "added_vs_val": _check(
                added, _read(Path(args.frozen) / folder / "val.jsonl"), "val"
            ),
            "all_train_vs_test": _check(
                train, _read(Path(args.frozen) / folder / "test.jsonl"), "test"
            ),
            "added_vs_test": _check(
                added, _read(Path(args.frozen) / folder / "test.jsonl"), "test"
            ),
        }
        hold = Path(args.holdout) / f"{folder}.jsonl"
        if hold.exists():
            report[domain]["added_vs_holdout"] = _check(added, _read(hold), "holdout")
            report[domain]["all_train_vs_holdout"] = _check(train, _read(hold), "holdout")
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {}
    for domain, parts in report.items():
        summary[domain] = {
            k: {
                "exact": v["exact_prompt_overlap"],
                "jaccard_ge_0.78": v["n_jaccard_ge_0.78"],
                "max_jaccard": round(v["max_jaccard"], 3),
                "mean_max_jaccard": round(v["mean_max_jaccard"], 3),
            }
            for k, v in parts.items()
        }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
