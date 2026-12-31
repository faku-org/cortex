"""Build a structurally varied Hive v3 train set from train rows only.

The frozen tree data-gen/hive-v3/ is left unchanged. This writer reads only
train.jsonl. Val and test files are copied as opaque bytes so the trainer can
still load splits; their prompts are not parsed here.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "hive-v3"
OUT = ROOT / "hive-v3-aug"

# Shared request styles. The same styles wrap both word and numeric concepts.
STYLES = [
    "style-card",
    "style-rewrite",
    "style-oral",
    "style-cloze",
    "style-reverse",
    "style-note",
    "style-check",
    "style-brief",
]


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fix_de_el(text: str) -> str:
    return (
        text.replace(" de el ", " del ")
        .replace(" a el ", " al ")
        .replace(" De el ", " Del ")
        .replace(" A el ", " Al ")
    )


def parse_train_concept(rows: list[dict]) -> dict:
    ordered = sorted(rows, key=lambda r: int(r.get("phrasing", 0)))
    p0 = _fix_de_el(ordered[0]["prompt"].strip())
    m = re.match(r"¿Cómo se llama (.+)\?$", p0, flags=re.I)
    if m:
        return {"kind": "name", "clue": m.group(1).strip()}
    m = re.match(r"¿Cuánt[oa]s? (.+) tiene (.+)\?$", p0, flags=re.I)
    if m:
        return {"kind": "count", "qty": m.group(1).strip(), "subject": m.group(2).strip()}
    m = re.match(r"¿Cuánto mide (.+)\?$", p0, flags=re.I)
    if m:
        return {"kind": "measure", "clue": m.group(1).strip()}
    m = re.match(r"¿En cuánt[oa]s? (.+)\?$", p0, flags=re.I)
    if m:
        return {"kind": "raw", "clue": p0.rstrip("?")}
    return {"kind": "raw", "clue": p0.rstrip("¿?").strip()}


def _topic(parsed: dict) -> str:
    kind = parsed["kind"]
    if kind == "name":
        return parsed["clue"]
    if kind == "count":
        return f"{parsed['qty']} en {parsed['subject']}"
    if kind == "measure":
        return parsed["clue"]
    return parsed["clue"]


def paraphrases(parsed: dict) -> list[str]:
    topic = _topic(parsed)
    kind = parsed["kind"]
    if kind == "count":
        qty, subject = parsed["qty"], parsed["subject"]
        specific = [
            f"Hace falta el cardinal de {qty} que corresponden a {subject}.",
            f"Si contas {qty} de {subject}, ¿qué total queda?",
            f"Inventario escolar de {subject}: cantidad de {qty}.",
            f"{subject} contiene {qty}. El numero exacto es el que buscamos.",
        ]
    elif kind == "measure":
        specific = [
            f"Pasame la magnitud de {parsed['clue']}.",
            f"Medicion pedida, sin unidades extra si no hacen falta: {parsed['clue']}.",
            f"El valor numerico asociado a {parsed['clue']} es el dato.",
            f"Cuantifica {parsed['clue']} como en una prueba corta.",
        ]
    elif kind == "name":
        specific = [
            f"Hay un vocablo de clase para esto: {parsed['clue']}.",
            f"Traduci la idea a un termino corto: {parsed['clue']}.",
            f"Nomenclatura pedida. Idea: {parsed['clue']}.",
            f"Si un libro describe {parsed['clue']}, ¿qué entrada de glosario usa?",
        ]
    else:
        specific = [
            f"Consigna original reescrita sin la pregunta habitual: {topic}.",
            f"Pedido escolar sobre {topic}.",
            f"Dato minimo para {topic}.",
            f"Resolver en una linea: {topic}.",
        ]
    shared = [
        f"Tarjeta de estudio. Contenido: {topic}. Escribi solo el dato.",
        f"Reescribo el pedido con otras palabras. Busco {topic}.",
        f"Pregunta oral de repaso acerca de {topic}.",
        f"Completar: el dato de [{topic}] es ____.",
        f"Orden invertido. Primero: respuesta corta. Despues: {topic}.",
        f"Nota al margen del cuaderno: {topic}.",
        f"Chequeo rapido antes del examen: {topic}.",
        f"{topic} // dato",
    ]
    # Mix four concept-specific rewrites with four shared styles.
    return specific + shared[:4]


def _example(base: dict, phrasing: int, prompt: str) -> dict:
    domain = "math" if base["family"] == "matematica" else "biology"
    return {
        "id": f"{domain}-train-{base['concept_id']}-aug-{phrasing}",
        "family": base["family"],
        "subtype": base.get("subtype", ""),
        "split": "train",
        "prompt": prompt,
        "target_action": "answer",
        "target_text": base["target_text"],
        "verify": base["verify"],
        "entities": [],
        "concept_id": base["concept_id"],
        "origin": base.get("origin", "old"),
        "answer_type": base["answer_type"],
        "phrasing": 100 + phrasing,
        "augmented": True,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_domain(src_dir: Path, out_dir: Path) -> dict:
    train = _read_jsonl(src_dir / "train.jsonl")
    by_c = defaultdict(list)
    for row in train:
        by_c[row["concept_id"]].append(row)
    extra = []
    kinds = defaultdict(int)
    for cid, rows in by_c.items():
        parsed = parse_train_concept(rows)
        kinds[parsed["kind"]] += 1
        base = sorted(rows, key=lambda r: int(r.get("phrasing", 0)))[0]
        for i, prompt in enumerate(paraphrases(parsed)):
            extra.append(_example(base, i, _fix_de_el(prompt)))
    merged = list(train) + extra
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", merged)
    shutil.copyfile(src_dir / "val.jsonl", out_dir / "val.jsonl")
    shutil.copyfile(src_dir / "test.jsonl", out_dir / "test.jsonl")
    return {
        "n_train_original": len(train),
        "n_train_added": len(extra),
        "n_train": len(merged),
        "n_concepts": len(by_c),
        "parse_kinds": dict(kinds),
        "sha256_train": _sha256(out_dir / "train.jsonl"),
    }


def main():
    stats = {
        "math": build_domain(SRC / "math-theory", OUT / "math-theory"),
        "biology": build_domain(SRC / "biology", OUT / "biology"),
        "styles": STYLES,
        "notes": [
            "Built from hive-v3 train.jsonl only.",
            "Frozen hive-v3 files were not modified.",
            "Val and test jsonl were copied as bytes for loader compatibility.",
        ],
    }
    (OUT / "build.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
