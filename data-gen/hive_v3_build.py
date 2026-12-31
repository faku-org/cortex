"""Build and audit the Hive v3 expanded math/biology exact-match sets.

Old generators and data-gen/out-bio stay untouched. This writes a new frozen
tree under data-gen/hive-v3/.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from hive_v3_biology import BIOLOGY_FACTS
from hive_v3_math import MATH_FACTS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hive-v3"
TRAIN_N = 7
VAL_N = 1
TEST_N = 2
NEAR_JACCARD = 0.78


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9ñ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    stop = {
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "de",
        "del",
        "en",
        "y",
        "o",
        "que",
        "cual",
        "como",
        "se",
        "es",
        "son",
        "al",
        "por",
        "para",
        "con",
        "su",
        "sus",
        "lo",
        "a",
        "me",
        "te",
        "le",
        "responde",
        "respondeme",
        "solo",
        "numero",
        "palabra",
    }
    return {tok for tok in _norm(text).split() if tok not in stop and len(tok) > 2}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _example(domain: str, fact: dict, split: str, phrasing: int, prompt: str) -> dict:
    family = "matematica" if domain == "math" else "biologia"
    aliases = list(fact.get("aliases") or [])
    verify = {"kind": "answer_exact", "expected": fact["answer"]}
    if aliases:
        verify["aliases"] = aliases
    return {
        "id": f"{domain}-{split}-{fact['id']}-{phrasing}",
        "family": family,
        "subtype": fact["category"],
        "split": split,
        "prompt": prompt,
        "target_action": "answer",
        "target_text": fact["answer"],
        "verify": verify,
        "entities": [],
        "concept_id": fact["id"],
        "origin": fact["origin"],
        "answer_type": fact["answer_type"],
        "phrasing": phrasing,
    }


def _validate_fact(domain: str, fact: dict) -> None:
    if fact["origin"] not in ("old", "new"):
        raise ValueError(f"{fact['id']}: bad origin")
    if fact["answer_type"] not in ("numeric", "word"):
        raise ValueError(f"{fact['id']}: bad answer_type")
    if not str(fact["answer"]).strip():
        raise ValueError(f"{fact['id']}: empty answer")
    if len(fact["train"]) != TRAIN_N:
        raise ValueError(f"{fact['id']}: need {TRAIN_N} train phrasings")
    if len(fact["test"]) != TEST_N:
        raise ValueError(f"{fact['id']}: need {TEST_N} test phrasings")
    prompts = list(fact["train"]) + [fact["val"]] + list(fact["test"])
    if any(not p.strip() for p in prompts):
        raise ValueError(f"{fact['id']}: empty prompt")
    if len(set(prompts)) != len(prompts):
        raise ValueError(f"{fact['id']}: duplicate prompt inside fact")
    held = [fact["val"], *fact["test"]]
    for train_q in fact["train"]:
        for held_q in held:
            score = _jaccard(train_q, held_q)
            if score >= NEAR_JACCARD:
                raise ValueError(
                    f"{domain}/{fact['id']}: near duplicate train/held "
                    f"jaccard={score:.2f}\n  {train_q}\n  {held_q}"
                )
    if _jaccard(fact["test"][0], fact["test"][1]) >= NEAR_JACCARD:
        raise ValueError(f"{domain}/{fact['id']}: near duplicate test pair")
    if _jaccard(fact["val"], fact["test"][0]) >= NEAR_JACCARD:
        raise ValueError(f"{domain}/{fact['id']}: near duplicate val/test")


def build_domain(domain: str, facts: list[dict]) -> dict[str, list[dict]]:
    ids = [f["id"] for f in facts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{domain}: duplicate fact ids")
    splits = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    for fact in facts:
        _validate_fact(domain, fact)
        rows = (
            [("train", i, q) for i, q in enumerate(fact["train"])]
            + [("val", 0, fact["val"])]
            + [("test", i, q) for i, q in enumerate(fact["test"])]
        )
        for split, phrasing, prompt in rows:
            key = _norm(prompt)
            if key in seen:
                raise ValueError(f"{domain}: repeated prompt: {prompt}")
            seen.add(key)
            splits[split].append(_example(domain, fact, split, phrasing, prompt))
    return splits


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _stats(facts: list[dict], splits: dict[str, list[dict]]) -> dict:
    return {
        "n_concepts": len(facts),
        "n_old": sum(1 for f in facts if f["origin"] == "old"),
        "n_new": sum(1 for f in facts if f["origin"] == "new"),
        "n_numeric": sum(1 for f in facts if f["answer_type"] == "numeric"),
        "n_word": sum(1 for f in facts if f["answer_type"] == "word"),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "train_phrasings": TRAIN_N,
        "val_phrasings": VAL_N,
        "test_phrasings": TEST_N,
    }


def main() -> None:
    math = build_domain("math", MATH_FACTS)
    bio = build_domain("biology", BIOLOGY_FACTS)
    math_dir = OUT / "math-theory"
    bio_dir = OUT / "biology"
    math_dir.mkdir(parents=True, exist_ok=True)
    bio_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in math.items():
        _write_jsonl(math_dir / f"{split}.jsonl", rows)
    for split, rows in bio.items():
        _write_jsonl(bio_dir / f"{split}.jsonl", rows)
    freeze = {
        "math": _stats(MATH_FACTS, math),
        "biology": _stats(BIOLOGY_FACTS, bio),
        "sha256": {
            f"math-theory/{split}.jsonl": _sha256(math_dir / f"{split}.jsonl")
            for split in ("train", "val", "test")
        }
        | {
            f"biology/{split}.jsonl": _sha256(bio_dir / f"{split}.jsonl")
            for split in ("train", "val", "test")
        },
        "near_duplicate_jaccard_threshold": NEAR_JACCARD,
        "notes": [
            "Test set frozen before training.",
            "Old data-gen/out-bio and math_data.THEORY are not modified.",
        ],
    }
    (OUT / "freeze.json").write_text(
        json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(freeze, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
