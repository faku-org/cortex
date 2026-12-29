"""Datos del módulo de Matemática para Hive v3 (prototipo v0).

Mezcla dos fuentes:
  - teoría: preguntas y respuestas curadas (español), con una paráfrasis reservada
    para validación por concepto para medir generalización de fraseo;
  - execute: ejemplos de aritmética de data-gen/out-v2 (mismos tokens especiales
    <|execute|>/<|result|>/<|answer|>/<|end|> que el router).

Cada ejemplo es un Sample de sft_format (ids + mask + action_pos). El adapter del
módulo se entrena con loss enmascarada: solo la acción y la respuesta.
"""

import random
from pathlib import Path

from actions import ACTION_TOKENS, END_ID, SPECIAL_IDS
from sft_format import Sample, build_sample, encode, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data-gen" / "out-v2"

# (id, [3 preguntas: 2 train + 1 val], respuesta)
THEORY = [
    (
        "primo",
        [
            "¿Qué es un número primo?",
            "Definí número primo.",
            "¿Cuándo decimos que un número es primo?",
        ],
        "Un número primo es un entero mayor que 1 que solo es divisible por 1 y por sí mismo.",
    ),
    (
        "compuesto",
        [
            "¿Qué es un número compuesto?",
            "Definí número compuesto.",
            "¿Cuándo un número es compuesto?",
        ],
        "Un número compuesto es un entero mayor que 1 que tiene más de dos divisores.",
    ),
    (
        "par",
        [
            "¿Qué caracteriza a un número par?",
            "¿Cuándo un número es par?",
            "Definí número par.",
        ],
        "Un número entero es par si es divisible por 2.",
    ),
    (
        "fraccion",
        [
            "¿Qué es una fracción?",
            "Definí fracción.",
            "¿Cómo se representa una fracción?",
        ],
        "Una fracción representa una o varias partes iguales de un entero y se escribe como numerador sobre denominador.",
    ),
    (
        "numerador",
        [
            "¿Qué indica el numerador de una fracción?",
            "¿Qué representa el numerador?",
            "Definí numerador.",
        ],
        "El numerador indica cuántas partes iguales se toman del entero.",
    ),
    (
        "denominador",
        [
            "¿Qué indica el denominador de una fracción?",
            "¿Qué representa el denominador?",
            "Definí denominador.",
        ],
        "El denominador indica en cuántas partes iguales se divide el entero.",
    ),
    (
        "porcentaje",
        [
            "¿Qué es un porcentaje?",
            "¿Qué significa por ciento?",
            "Definí porcentaje.",
        ],
        "Un porcentaje expresa una proporción sobre 100: por ejemplo, 25 % es 25 de cada 100.",
    ),
    (
        "perimetro",
        [
            "¿Qué es el perímetro de una figura?",
            "Definí perímetro.",
            "¿Cómo se calcula el perímetro de un polígono?",
        ],
        "El perímetro es la suma de las longitudes de todos los lados de una figura.",
    ),
    (
        "area",
        [
            "¿Qué es el área de una figura?",
            "Definí área.",
            "¿En qué unidades se expresa el área?",
        ],
        "El área es la medida de la superficie que ocupa una figura y se expresa en unidades cuadradas.",
    ),
    (
        "triangulo",
        [
            "¿Cuántos lados tiene un triángulo?",
            "¿Cuántos ángulos interiores tiene un triángulo?",
            "¿Cuántos lados y ángulos tiene un triángulo?",
        ],
        "Un triángulo tiene 3 lados y 3 ángulos interiores, que suman 180°.",
    ),
    (
        "cuadrado",
        [
            "¿Qué propiedades tiene un cuadrado?",
            "¿Cuántos lados iguales tiene un cuadrado?",
            "Definí cuadrado.",
        ],
        "Un cuadrado tiene 4 lados iguales y 4 ángulos rectos de 90°.",
    ),
    (
        "rectangulo",
        [
            "¿Qué propiedades tiene un rectángulo?",
            "¿Cuántos ángulos rectos tiene un rectángulo?",
            "Definí rectángulo.",
        ],
        "Un rectángulo tiene 4 lados, con lados opuestos iguales, y 4 ángulos rectos de 90°.",
    ),
    (
        "angulo_recto",
        [
            "¿Cuánto mide un ángulo recto?",
            "¿Qué ángulo mide 90°?",
            "Definí ángulo recto.",
        ],
        "Un ángulo recto mide 90°.",
    ),
    (
        "angulo_llano",
        [
            "¿Cuánto mide un ángulo llano?",
            "¿Qué ángulo mide 180°?",
            "Definí ángulo llano.",
        ],
        "Un ángulo llano mide 180°.",
    ),
    (
        "angulo_completo",
        [
            "¿Cuánto mide un ángulo completo?",
            "¿Qué ángulo mide 360°?",
            "Definí ángulo completo.",
        ],
        "Un ángulo completo mide 360°.",
    ),
    (
        "potencia",
        [
            "¿Qué es una potencia?",
            "Definí potencia en matemática.",
            "¿Una potencia es una multiplicación repetida?",
        ],
        "Una potencia es una multiplicación repetida de una base por sí misma: el exponente indica cuántas veces.",
    ),
    (
        "raiz_cuadrada",
        [
            "¿Qué es la raíz cuadrada de un número?",
            "Definí raíz cuadrada.",
            "¿Qué valor representa la raíz cuadrada de un número?",
        ],
        "La raíz cuadrada de un número es el valor que, multiplicado por sí mismo, da ese número.",
    ),
    (
        "div2",
        [
            "¿Cuándo un número es divisible por 2?",
            "¿Qué regla de divisibilidad cumple un número par?",
            "¿Cómo saber si un número es divisible por 2?",
        ],
        "Un número es divisible por 2 si su última cifra es 0, 2, 4, 6 u 8.",
    ),
    (
        "div3",
        [
            "¿Cuándo un número es divisible por 3?",
            "¿Qué regla de divisibilidad cumple el 3?",
            "¿Cómo saber si un número es divisible por 3?",
        ],
        "Un número es divisible por 3 si la suma de sus cifras es divisible por 3.",
    ),
    (
        "div5",
        [
            "¿Cuándo un número es divisible por 5?",
            "¿Qué regla de divisibilidad cumple el 5?",
            "¿Cómo saber si un número es divisible por 5?",
        ],
        "Un número es divisible por 5 si su última cifra es 0 o 5.",
    ),
    (
        "orden_operaciones",
        [
            "¿En qué orden se resuelven las operaciones combinadas?",
            "¿Qué se calcula primero en una expresión con paréntesis y potencias?",
            "Enunciá la prioridad de las operaciones.",
        ],
        "Primero se resuelven los paréntesis, después las potencias y raíces, luego multiplicaciones y divisiones, y al final sumas y restas.",
    ),
    (
        "promedio",
        [
            "¿Qué es el promedio de varios números?",
            "¿Cómo se calcula el promedio?",
            "Definí promedio.",
        ],
        "El promedio es la suma de los números dividida por la cantidad de números.",
    ),
    (
        "entero",
        [
            "¿Qué es un número entero?",
            "Definí número entero.",
            "¿Qué incluye el conjunto de los números enteros?",
        ],
        "Los números enteros incluyen los positivos, el cero y los negativos, sin parte decimal.",
    ),
    (
        "probabilidad",
        [
            "¿Qué mide la probabilidad de un evento?",
            "Definí probabilidad.",
            "¿Entre qué valores se encuentra una probabilidad?",
        ],
        "La probabilidad mide la posibilidad de que ocurra un evento y varía entre 0 y 1.",
    ),
]


def theory_sample(question: str, answer: str) -> Sample:
    """Formato de respuesta del módulo: P <|answer|> T <|end|> (loss en acción, T y end)."""
    ids = encode(question)
    mask = [0] * len(ids)
    action_pos = len(ids)
    add = [SPECIAL_IDS[ACTION_TOKENS["answer"]]] + encode(answer) + [END_ID]
    ids += add
    mask += [1] * len(add)
    return Sample(ids, mask, action_pos, "answer")


def theory_samples():
    train, val = [], []
    for cid, questions, answer in THEORY:
        assert len(questions) == 3, cid
        train.append(theory_sample(questions[0], answer))
        train.append(theory_sample(questions[1], answer))
        val.append(theory_sample(questions[2], answer))
    return train, val


def arithmetic_samples(data_dir: Path = DEFAULT_DATA_DIR):
    data_dir = Path(data_dir)
    out = {}
    for split in ("train", "val"):
        rows = read_jsonl(data_dir / f"{split}.jsonl")
        ex = [r for r in rows if r["family"] == "aritmetica"]
        out[split] = [build_sample(r, {}, [], random.Random(0)) for r in ex]
    return out["train"], out["val"]


def build_datasets(data_dir: Path = DEFAULT_DATA_DIR):
    th_tr, th_va = theory_samples()
    ar_tr, ar_va = arithmetic_samples(data_dir)
    if not ar_tr:
        raise ValueError(f"no hay ejemplos de aritmetica en {data_dir}")
    return {
        "train": {"theory": th_tr, "arithmetic": ar_tr},
        "val": {"theory": th_va, "arithmetic": ar_va},
    }


if __name__ == "__main__":
    ds = build_datasets()
    print({s: {k: len(v) for k, v in d.items()} for s, d in ds.items()})
