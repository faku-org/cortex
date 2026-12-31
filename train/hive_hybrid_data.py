"""Train/val pools for the hybrid router. Fresh test set is never loaded here."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(r"E:\Proyectos\faku-org\cortex")
V3 = ROOT / "data-gen" / "hive-v3"
V2 = MAIN / "data-gen" / "out-v2"


def read_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _take(rows, n, pred):
    out = [r for r in rows if pred(r)]
    return out[:n]


SYN_ABSTAIN_TRAIN = [
    "eso",
    "bueno ya",
    "el dato",
    "despues vemos",
    "no ahora",
    "la misma",
    "y luego",
    "mmm ok",
    "a ver eso",
    "sigue vos",
    "el tema ese",
    "cuando puedas",
    "algo de ayer",
    "lo pendiente",
    "esa cosa",
    "mas tarde",
    "celula y triangulo juntos",
    "adn mas perimetro",
    "corazon o hexagono",
    "mitosis con fracciones",
    "planta y angulo",
    "sangre y division",
    "hoja y radio",
    "nervio y poligono",
    "raiz de planta y raiz cuadrada",
    "pulmon y area",
]

SYN_ABSTAIN_VAL = [
    "ya fue",
    "despues",
    "el otro",
    "mmm",
    "sigue",
    "mitocondria y cuadrado",
    "bacteria y cociente",
    "clorofila mas hipotenusa",
]


def load_train_val():
    math_tr = [
        {"prompt": r["prompt"], "route": "math", "id": r["id"]}
        for r in read_jsonl(V3 / "math-theory" / "train.jsonl")
    ]
    math_va = [
        {"prompt": r["prompt"], "route": "math", "id": r["id"]}
        for r in read_jsonl(V3 / "math-theory" / "val.jsonl")
    ]
    bio_tr = [
        {"prompt": r["prompt"], "route": "biology", "id": r["id"]}
        for r in read_jsonl(V3 / "biology" / "train.jsonl")
    ]
    bio_va = [
        {"prompt": r["prompt"], "route": "biology", "id": r["id"]}
        for r in read_jsonl(V3 / "biology" / "val.jsonl")
    ]
    v2_tr = read_jsonl(V2 / "train.jsonl")
    v2_va = read_jsonl(V2 / "val.jsonl")
    base_tr = [
        {"prompt": r["prompt"], "route": "base", "id": r["id"]}
        for r in v2_tr
        if r["family"] in ("aritmetica", "hechos", "codemode")
    ][:900]
    base_va = [
        {"prompt": r["prompt"], "route": "base", "id": r["id"]}
        for r in v2_va
        if r["family"] in ("aritmetica", "hechos", "codemode")
    ][:180]
    abs_tr = [
        {"prompt": p, "route": "abstain", "id": f"syn-abs-train-{i}"}
        for i, p in enumerate(SYN_ABSTAIN_TRAIN)
    ]
    abs_va = [
        {"prompt": p, "route": "abstain", "id": f"syn-abs-val-{i}"}
        for i, p in enumerate(SYN_ABSTAIN_VAL)
    ]
    train = math_tr + bio_tr + base_tr + abs_tr
    val = math_va + bio_va + base_va + abs_va
    return train, val
