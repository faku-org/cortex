"""Genera ejemplos SFT con formatos naturales (estilo externo) sin tocar el eval externo.

Tres grupos, todos sobre el mundo sintetico de `data-gen/out-v2`:
  - `aug_wordproblem`: problemas de texto en espanol natural -> `execute` (script BigInt verificable)
  - `aug_factquestion`: preguntas naturales sobre nodos del grafo train/val -> `search`
  - `aug_abstain`: preguntas naturales futuras / de opinion / sin datos -> `abstain`

Escribe `augment-train.jsonl` y `augment-val.jsonl` en `--out` (default `data-gen/out-v2`).
Uso: train/.venv/Scripts/python.exe train/build_augment.py
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data-gen" / "out-v2"
SEED = 1337


def jdump(path: Path, rows: list[dict]):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


NAMES = [
    "Ana",
    "Bruno",
    "Carla",
    "Diego",
    "Elena",
    "Federico",
    "Gabriela",
    "Hugo",
    "Inés",
    "Julián",
    "Lucía",
    "Mateo",
    "Nora",
    "Omar",
    "Paula",
    "Ramiro",
    "Sofía",
    "Tomás",
    "Valeria",
]
THINGS = [
    "figuritas",
    "lápices",
    "manzanas",
    "tornillos",
    "sillas",
    "libros",
    "estampas",
    "cuadernos",
    "monedas",
    "flores",
    "cajas",
    "botellas",
]
PLACES = [
    "en el aula",
    "en el depósito",
    "en la biblioteca",
    "en el taller",
    "en la granja",
    "en el club",
]


def wp_templates(rng: random.Random, split: str, start: int) -> list[dict]:
    out = []
    idx = start

    def add(prompt: str, script: str, value: int):
        nonlocal idx
        out.append(
            {
                "id": f"aug-wn-{split}-{idx:04d}",
                "family": "aug_wordproblem",
                "subtype": "word_problem",
                "split": split,
                "prompt": prompt,
                "target_action": "execute",
                "target_text": script,
                "verify": {
                    "kind": "script_result",
                    "expected": {"value": str(value), "world": None},
                },
                "entities": [],
            }
        )
        idx += 1

    for _ in range(260 if split == "train" else 60):
        a, b, c = rng.randint(2, 80), rng.randint(2, 60), rng.randint(2, 12)
        n, thing, place = rng.choice(NAMES), rng.choice(THINGS), rng.choice(PLACES)
        kind = rng.choice(["sum", "diff", "mul", "two", "pct", "speed"])
        if kind == "sum":
            add(
                f"{n} tiene {a} {thing} {place} y consigue {b} más. ¿Cuántas {thing} tiene ahora?",
                f'return String(BigInt("{a}") + BigInt("{b}"));',
                a + b,
            )
        elif kind == "diff":
            add(
                f"Había {a} {thing} {place}. Se retiraron {b}. ¿Cuántas {thing} quedan?",
                f'return String(BigInt("{a}") - BigInt("{b}"));',
                a - b,
            )
        elif kind == "mul":
            add(
                f"Cada caja trae {b} {thing}. Si hay {c} cajas, ¿cuántas {thing} hay en total?",
                f'return String(BigInt("{b}") * BigInt("{c}"));',
                b * c,
            )
        elif kind == "two":
            add(
                f"{n} tenía {a} {thing}, ganó {b} y después regaló {c}. ¿Cuántas {thing} le quedan?",
                f'return String(BigInt("{a}") + BigInt("{b}") - BigInt("{c}"));',
                a + b - c,
            )
        elif kind == "pct":
            pct = rng.choice([10, 20, 25, 50])
            base = pct * rng.randint(2, 12)
            add(
                f"El {pct}% de las {base} personas de una encuesta prefiere el té. ¿Cuántas personas prefieren el té?",
                f'return String(BigInt("{base}") * BigInt("{pct}") / BigInt("100"));',
                base * pct // 100,
            )
        else:
            add(
                f"Un auto viaja a {b} km/h durante {c} horas. ¿Cuántos kilómetros recorre?",
                f'return String(BigInt("{b}") * BigInt("{c}"));',
                b * c,
            )
    return out


FACT_TEMPLATES = {
    "fundada": [
        "¿Me decís en qué año se fundó la empresa {e}?",
        "Necesito el año de fundación de {e}.",
        "¿Sabés cuándo se creó {e}?",
    ],
    "empleados": [
        "¿Cuánta gente trabaja hoy en {e}?",
        "Necesito el número de empleados de {e}.",
        "¿Sabés cuántos empleados tiene {e}?",
    ],
    "sede": [
        "¿Dónde tiene la sede {e}?",
        "Necesito saber en qué ciudad tiene su sede central {e}.",
        "¿En qué ciudad está instalada {e}?",
    ],
    "fundador": [
        "¿Quién creó la empresa {e}?",
        "Necesito saber quién fundó {e}.",
        "¿Sabés quién está detrás de {e}?",
    ],
    "nacimiento": [
        "¿En qué año nació {e}?",
        "Necesito el año de nacimiento de {e}.",
        "¿Sabés cuándo nació {e}?",
    ],
    "ciudad_natal": [
        "¿Dónde nació {e}?",
        "Necesito saber la ciudad natal de {e}.",
        "¿En qué ciudad vino al mundo {e}?",
    ],
    "campo": [
        "¿A qué se dedica {e}?",
        "Necesito saber el campo de trabajo de {e}.",
        "¿En qué área trabaja {e}?",
    ],
    "habitantes": [
        "¿Cuánta gente vive en la ciudad de {e}?",
        "Necesito la población de {e}.",
        "¿Sabés cuántos habitantes tiene {e}?",
    ],
    "fundacion": [
        "¿En qué año se fundó la ciudad de {e}?",
        "Necesito el año de fundación de {e}.",
        "¿Sabés cuándo fue fundada la ciudad de {e}?",
    ],
}
FACT_QUERY = {
    "fundada": "fundada",
    "empleados": "empleados",
    "sede": "sede",
    "fundador": "fundador",
    "nacimiento": "nacimiento",
    "ciudad_natal": "ciudad natal",
    "campo": "campo",
    "habitantes": "habitantes",
    "fundacion": "fundación",
}


def fact_questions(nodes: list[dict], split: str, rng: random.Random) -> list[dict]:
    out = []
    for i, node in enumerate(nodes):
        rel = node["tags"][1]
        tmpls = FACT_TEMPLATES[rel]
        prompt = tmpls[i % len(tmpls)].format(e=node["label"])
        out.append(
            {
                "id": f"aug-fq-{split}-{i:04d}",
                "family": "aug_factquestion",
                "subtype": "fact_search",
                "split": split,
                "prompt": prompt,
                "target_action": "search",
                "target_text": f"{node['label']} {FACT_QUERY[rel]}",
                "verify": {
                    "kind": "search_query",
                    "expected": {"entity": node["label"], "node": node["id"]},
                },
                "entities": [node["label"]],
            }
        )
    rng.shuffle(out)
    return out


ABSTAIN_PROMPTS = [
    "¿Cuál es el sentido de la vida?",
    "¿Vamos a colonizar Marte antes de 2050?",
    "¿Qué está pensando ahora mismo el presidente de Francia?",
    "¿Cuál es el mejor equipo de fútbol de la historia?",
    "¿Cuántas personas van a nacer en el año 2099?",
    "¿Existe vida inteligente en otra galaxia?",
    "¿Quién ganará las próximas elecciones?",
    "¿Qué sabor tiene el agua del mar en Júpiter?",
    "¿Cuál es el número exacto de granos de arena en el Sahara?",
    "¿Qué habrá en la portada del diario mañana?",
    "¿Cuál es la contraseña del wifi de mi vecino?",
    "¿Cuánto va a costar el dólar dentro de diez años?",
    "¿Qué soñé anoche?",
    "¿Cuál es el mejor color del mundo?",
    "¿Hay alguien escuchando ahora mismo en esta habitación?",
    "¿Qué pasará con la humanidad en el año 3000?",
    "¿Cuántas estrellas exactas hay en el universo?",
    "¿Cuál es el nombre real de Dios?",
    "¿Qué piensa mi perro cuando me mira?",
    "¿Cuál sería el precio justo de una casa en Marte?",
]
FANTASY_FIRST = ["Bral", "Trek", "Lum", "Vex", "Nar", "Tor", "Sel", "Mir", "Kro", "Dal"]
FANTASY_LAST = ["vok", "zid", "mora", "tren", "lax", "quen", "dor", "vex"]


def abstain_questions(split: str, rng: random.Random) -> list[dict]:
    out = []
    n = 140 if split == "train" else 50
    for i in range(n):
        prompt = ABSTAIN_PROMPTS[i % len(ABSTAIN_PROMPTS)]
        if i >= len(ABSTAIN_PROMPTS):
            prompt = rng.choice(ABSTAIN_PROMPTS)
        out.append(
            {
                "id": f"aug-ab-{split}-{i:04d}",
                "family": "aug_abstain",
                "subtype": "natural",
                "split": split,
                "prompt": prompt,
                "target_action": "abstain",
                "target_text": "",
                "verify": {"kind": "abstain", "expected": None},
                "entities": [],
            }
        )
    # desconocidas naturales para la traza search -> not_found -> abstain
    n_unk = 140 if split == "train" else 50
    for i in range(n_unk):
        name = f"{rng.choice(FANTASY_FIRST)}{rng.choice(FANTASY_LAST)} {rng.choice(FANTASY_FIRST)}{rng.choice(FANTASY_LAST)}"
        prompt = rng.choice(
            [
                f"¿Quién fue {name}?",
                f"¿Cuándo nació {name}?",
                f"¿Cuál es la obra más famosa de {name}?",
                f"¿Dónde vivió {name}?",
            ]
        )
        out.append(
            {
                "id": f"aug-unk-{split}-{i:04d}",
                "family": "aug_abstain",
                "subtype": "unknown",
                "split": split,
                "prompt": prompt,
                "target_action": "abstain",
                "target_text": "",
                "verify": {"kind": "abstain", "expected": None},
                "entities": [name],
            }
        )
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    out = Path(a.out)
    graph = json.loads((out / "graph.json").read_text(encoding="utf-8"))["nodes"]
    rng = random.Random(a.seed)
    for split in ("train", "val"):
        nodes = [n for n in graph if n.get("split") == split]
        rows = (
            wp_templates(rng, split, 0)
            + fact_questions(nodes, split, rng)
            + abstain_questions(split, rng)
        )
        rng.shuffle(rows)
        p = out / f"augment-{split}.jsonl"
        jdump(p, rows)
        from collections import Counter

        print(
            split,
            len(rows),
            dict(Counter((r["family"], r["target_action"]) for r in rows)),
            "->",
            p,
        )


if __name__ == "__main__":
    main()
