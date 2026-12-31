"""Val-only diagnosis for Hive v3 paraphrase generalization.

Reads train and val. Does not read test prompts or test failures.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import load_model
from hive_h1_data import load_domain_data
from math_data import theory_sample
from sft_format import build_sample, encode

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")
NUMERIC_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
TOKEN_RE = re.compile(r"[a-z0-9ñáéíóúü]+", re.I)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tokens(text: str) -> set[str]:
    return {tok.lower() for tok in TOKEN_RE.findall(text) if len(tok) > 2}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _is_numeric_text(text: str) -> bool:
    return bool(NUMERIC_RE.fullmatch(str(text).strip()))


def _answer_kind(text: str) -> str:
    text = str(text).strip()
    if not text:
        return "empty"
    if _is_numeric_text(text):
        return "numeric"
    if len(text.split()) <= 4:
        return "word"
    return "phrase"


def _template_id(prompt: str, answer_type: str) -> str:
    p = prompt.lower()
    if p.startswith("¿cómo se llama") or p.startswith("¿qué nombre recibe"):
        return "name"
    if p.startswith("decime el término") or p.startswith("¿qué palabra designa"):
        return "name"
    if p.startswith("necesito el nombre") or "el nombre de" in p[:40]:
        return "name"
    if p.startswith("¿cuánt") or p.startswith("indicá el número") or p.startswith("contá"):
        return "count"
    if p.startswith("¿cuánto mide") or p.startswith("indicá la medida"):
        return "measure"
    return f"other-{answer_type}"


@torch.no_grad()
def _prompt_vectors(model, prompts, device, batch_size=16):
    vecs = []
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    use_cuda = str(device).startswith("cuda")
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        ids = [encode(p) or [50256] for p in chunk]
        width = max(len(x) for x in ids)
        x = torch.tensor([row + [50256] * (width - len(row)) for row in ids], device=device)
        with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
            hidden = model.forward_features(x)
        for bi, row in enumerate(ids):
            vecs.append(hidden[bi, len(row) - 1].float().cpu())
    return torch.stack(vecs)


def _nn_probe(train_rows, val_rows, train_vecs, val_vecs):
    train_ans = [r["verify"]["expected"] for r in train_rows]
    hits = 0
    type_hits = 0
    retrieved = []
    sims = F.normalize(val_vecs, dim=-1) @ F.normalize(train_vecs, dim=-1).T
    nn_idx = sims.argmax(dim=-1)
    for i, row in enumerate(val_rows):
        j = int(nn_idx[i])
        pred = train_ans[j]
        gold = row["verify"]["expected"]
        ok = pred == gold or pred in (row["verify"].get("aliases") or [])
        hits += int(ok)
        type_hits += int(_answer_kind(pred) == row.get("answer_type", _answer_kind(gold)))
        retrieved.append(
            {
                "id": row["id"],
                "gold": gold,
                "retrieved_answer": pred,
                "retrieved_id": train_rows[j]["id"],
                "similarity": float(sims[i, j]),
                "ok": ok,
            }
        )
    n = max(len(val_rows), 1)
    return {
        "n": len(val_rows),
        "exact": hits / n,
        "n_ok": hits,
        "answer_type_match": type_hits / n,
        "mean_nn_similarity": float(sims.max(dim=-1).values.mean()),
        "examples": retrieved[:12],
    }


def _jaccard_probe(train_rows, val_rows):
    hits = 0
    for row in val_rows:
        best = max(train_rows, key=lambda tr: _jaccard(row["prompt"], tr["prompt"]))
        pred = best["verify"]["expected"]
        gold = row["verify"]["expected"]
        hits += int(pred == gold or pred in (row["verify"].get("aliases") or []))
    return {"n": len(val_rows), "n_ok": hits, "exact": hits / max(len(val_rows), 1)}


def _error_report(eval_path: Path, train_rows: list[dict], val_rows: list[dict]):
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    val = report["splits"]["val"]["examples"]
    train_answers = Counter(r["verify"]["expected"] for r in train_rows)
    gold_by_id = {r["id"]: r for r in val_rows}
    kinds = Counter()
    confusion = Counter()
    template_train = Counter(_template_id(r["prompt"], r["answer_type"]) for r in train_rows)
    val_templates = Counter(_template_id(r["prompt"], r["answer_type"]) for r in val_rows)
    numeric_emitted_on_word = 0
    word_items = 0
    frequent = []
    for row in val:
        gold = row["gold_answer"]
        pred = (row.get("generated_text") or "").strip()
        gold_type = row["answer_type"]
        pred_type = _answer_kind(pred)
        confusion[f"{gold_type}->{pred_type}"] += 1
        if gold_type == "word":
            word_items += 1
            if pred_type == "numeric":
                numeric_emitted_on_word += 1
        if row["verifier_ok"]:
            kinds["correct"] += 1
            continue
        if row["action"] != "answer":
            kinds["action"] += 1
        elif not pred:
            kinds["empty"] += 1
        elif pred_type != gold_type and gold_type in ("word", "numeric"):
            kinds["answer_type"] += 1
        elif pred in train_answers:
            kinds["wrong_train_answer"] += 1
        else:
            kinds["other_text"] += 1
        frequent.append(pred)
    return {
        "n": len(val),
        "n_ok": sum(1 for r in val if r["verifier_ok"]),
        "error_kinds": dict(kinds),
        "answer_type_confusion": dict(confusion),
        "word_items": word_items,
        "numeric_emitted_on_word": numeric_emitted_on_word,
        "train_templates": dict(template_train),
        "val_templates": dict(val_templates),
        "top_wrong_outputs": Counter(frequent).most_common(8),
        "mean_val_train_jaccard": sum(
            max(_jaccard(v["prompt"], t["prompt"]) for t in train_rows) for v in val_rows
        )
        / max(len(val_rows), 1),
        "same_concept_train_jaccard": _same_concept_jaccard(train_rows, val_rows),
        "gold_by_id_n": len(gold_by_id),
    }


def _same_concept_jaccard(train_rows, val_rows):
    by_c = defaultdict(list)
    for row in train_rows:
        by_c[row["concept_id"]].append(row["prompt"])
    vals = []
    for row in val_rows:
        prompts = by_c.get(row["concept_id"]) or [""]
        vals.append(max(_jaccard(row["prompt"], p) for p in prompts))
    return sum(vals) / max(len(vals), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(MAIN / "data-gen" / "out-v2"))
    ap.add_argument("--bio-dir", default=str(ROOT / "data-gen" / "hive-v3" / "biology"))
    ap.add_argument("--theory-dir", default=str(ROOT / "data-gen" / "hive-v3" / "math-theory"))
    ap.add_argument(
        "--base",
        default=str(MAIN / "runs" / "router-125m-v2-ext" / "ckpt" / "best.pt"),
    )
    ap.add_argument(
        "--math-eval",
        default=str(MAIN / "runs" / "hive-v3-expand" / "eval" / "math-selective-s0.json"),
    )
    ap.add_argument(
        "--bio-eval",
        default=str(MAIN / "runs" / "hive-v3-expand" / "eval" / "bio-selective-s0.json"),
    )
    ap.add_argument(
        "--out",
        default=str(MAIN / "runs" / "hive-v3-gen" / "diag" / "val-diagnosis.json"),
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    math_train = _read_jsonl(Path(args.theory_dir) / "train.jsonl")
    math_val = _read_jsonl(Path(args.theory_dir) / "val.jsonl")
    bio_train = _read_jsonl(Path(args.bio_dir) / "train.jsonl")
    bio_val = _read_jsonl(Path(args.bio_dir) / "val.jsonl")

    model, _, _ = load_model(args.base, args.device, extend=True)
    model.eval()
    math_probe = _nn_probe(
        math_train,
        math_val,
        _prompt_vectors(model, [r["prompt"] for r in math_train], args.device),
        _prompt_vectors(model, [r["prompt"] for r in math_val], args.device),
    )
    bio_probe = _nn_probe(
        bio_train,
        bio_val,
        _prompt_vectors(model, [r["prompt"] for r in bio_train], args.device),
        _prompt_vectors(model, [r["prompt"] for r in bio_val], args.device),
    )
    out = {
        "math": {
            "errors": _error_report(Path(args.math_eval), math_train, math_val),
            "jaccard_nn": _jaccard_probe(math_train, math_val),
            "base_nn": math_probe,
            "de_el_train": sum(1 for r in math_train if "de el " in r["prompt"]),
        },
        "biology": {
            "errors": _error_report(Path(args.bio_eval), bio_train, bio_val),
            "jaccard_nn": _jaccard_probe(bio_train, bio_val),
            "base_nn": bio_probe,
            "de_el_train": sum(1 for r in bio_train if "de el " in r["prompt"]),
        },
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "math_val_exact_nn_base": out["math"]["base_nn"]["exact"],
        "bio_val_exact_nn_base": out["biology"]["base_nn"]["exact"],
        "math_jaccard_nn": out["math"]["jaccard_nn"]["exact"],
        "bio_jaccard_nn": out["biology"]["jaccard_nn"]["exact"],
        "math_errors": out["math"]["errors"]["error_kinds"],
        "bio_errors": out["biology"]["errors"]["error_kinds"],
        "math_confusion": out["math"]["errors"]["answer_type_confusion"],
        "bio_confusion": out["biology"]["errors"]["answer_type_confusion"],
        "math_numeric_on_word": out["math"]["errors"]["numeric_emitted_on_word"],
        "bio_numeric_on_word": out["biology"]["errors"]["numeric_emitted_on_word"],
        "math_train_templates": out["math"]["errors"]["train_templates"],
        "bio_train_templates": out["biology"]["errors"]["train_templates"],
        "math_val_templates": out["math"]["errors"]["val_templates"],
        "bio_val_templates": out["biology"]["errors"]["val_templates"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
