"""Build the frozen P2 routing set. Independent of Hive train templates.

Writes data-gen/hive-hybrid-route/test.jsonl and freeze.json.
Do not edit the frozen files after hashing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hive-hybrid-route"


def _item(i, family, prompt, route, expected=None, kind="route_only", aliases=None):
    rec = {
        "id": f"hyroute-{family}-{i:03d}",
        "family": family,
        "split": "test",
        "prompt": prompt,
        "target_route": route,
        "target_action": "answer"
        if route in ("math", "biology")
        else ("execute" if family == "arithmetic" else ("abstain" if route == "abstain" else "answer")),
        "verify": {"kind": kind, "expected": expected},
    }
    if aliases:
        rec["verify"]["aliases"] = aliases
    if expected is not None and kind == "answer_exact":
        rec["target_text"] = str(expected)
    elif family == "arithmetic" and expected is not None:
        rec["target_text"] = f'return String(BigInt("{expected[0]}") + BigInt("{expected[1]}"));'
        rec["verify"] = {
            "kind": "script_result",
            "expected": {"value": str(expected[0] + expected[1]), "world": None},
        }
        rec["operands"] = [str(expected[0]), str(expected[1])]
    else:
        rec["target_text"] = "" if expected is None else str(expected)
    return rec


MATH = [
    ("Un entero mayor que uno cuyos unicos divisores son uno y el mismo, ¿que nombre recibe?", "primo"),
    ("Si una figura cerrada tiene exactamente cuatro lados iguales y cuatro angulos rectos, ¿como se llama?", "cuadrado"),
    ("La suma de los angulos interiores de un triangulo plano, ¿cuantos grados da?", "180"),
    ("¿Como se llama el poligono de cinco lados?", "pentagono"),
    ("En una fraccion, el numero de abajo se llama...", "denominador"),
    ("¿Que nombre tiene el resultado de una multiplicacion?", "producto"),
    ("Un angulo que mide exactamente noventa grados es un angulo...", "recto"),
    ("¿Cuantos milimetros hay en un centimetro?", "10"),
    ("El perimetro de un cuadrado de lado 7, ¿cuanto mide?", "28"),
    ("¿Como se llama el cociente de una division?", "cociente"),
    ("Si resto el sustraendo al minuendo obtengo la...", "diferencia"),
    ("Un numero divisible por 2 se llama numero...", "par"),
    ("¿Cuantos lados tiene un hexagono?", "6"),
    ("La raiz cuadrada de 81 es...", "9"),
    ("¿Que nombre recibe un triangulo con tres lados iguales?", "equilatero"),
    ("En un circulo, el segmento que une el centro con un punto del borde es el...", "radio"),
    ("¿Cuantos grados mide un angulo llano?", "180"),
    ("El minimo comun multiplo de 4 y 6 es...", "12"),
    ("¿Como se llama el resultado de una suma?", "suma"),
    ("Un poligono de ocho lados se llama...", "octogono"),
    ("¿Cuantos centimetros hay en un metro?", "100"),
    ("El area de un rectangulo de 5 por 3 es...", "15"),
    ("¿Que nombre recibe el lado mas largo de un triangulo rectangulo?", "hipotenusa"),
    ("Si un numero no es par, se dice que es...", "impar"),
    ("¿Cuantos vertices tiene un cubo?", "8"),
    ("La mitad de 90 es...", "45"),
    ("¿Como se llama el instrumento que mide angulos?", "transportador"),
    ("Un triangulo con un angulo de 90 grados es...", "rectangulo"),
    ("¿Cuantas caras tiene un tetraedro?", "4"),
    ("El maximo comun divisor de 12 y 18 es...", "6"),
    ("¿Que fraccion equivale a 0.5?", "1/2"),
    ("Un angulo menor que 90 grados es un angulo...", "agudo"),
    ("¿Cuantos minutos hay en tres horas?", "180"),
    ("El doble de 17 es...", "34"),
]

BIO = [
    ("¿Que organulo produce la mayor parte del ATP en la respiracion celular?", "mitocondria"),
    ("La fotosintesis ocurre principalmente en el...", "cloroplasto"),
    ("¿Como se llama la molecula que guarda la informacion genetica?", "ADN"),
    ("La unidad basica de la vida es la...", "celula"),
    ("¿Que gas liberan las plantas durante la fotosintesis?", "oxigeno"),
    ("El organo que bombea sangre es el...", "corazon"),
    ("¿Cuantos pulmones tiene una persona?", "2"),
    ("La sangre rica en oxigeno suele describirse como sangre...", "arterial"),
    ("¿Como se llama el pigmento verde de las plantas?", "clorofila"),
    ("Los huesos se unen en las...", "articulaciones"),
    ("¿Que organo filtra la sangre y produce orina?", "rinon"),
    ("La insulina se produce en el...", "pancreas"),
    ("¿Como se llama el proceso por el cual una celula se divide en dos identicas?", "mitosis"),
    ("El sistema que transporta oxigeno y nutrientes es el sistema...", "circulatorio"),
    ("¿Que parte de la planta absorbe agua del suelo?", "raiz"),
    ("Las bacterias son organismos...", "unicelulares"),
    ("¿Como se llama el liquido que transporta nutrientes en las plantas?", "savia"),
    ("El cerebro forma parte del sistema...", "nervioso"),
    ("¿Cuantas patas tiene un insecto adulto?", "6"),
    ("La hemoglobina se encuentra en los globulos...", "rojos"),
    ("¿Que organo produce bilis?", "higado"),
    ("Los animales que maman se llaman...", "mamiferos"),
    ("¿Como se llama la capa externa de la celula vegetal ademas de la membrana?", "pared"),
    ("El intercambio de gases en el pulmon ocurre en los...", "alveolos"),
    ("¿Que vitamina se sintetiza con la luz solar en la piel?", "D"),
    ("La malaria la transmite un...", "mosquito"),
    ("¿Como se llama el estudio de los seres vivos?", "biologia"),
    ("Las plantas fabrican su alimento en las...", "hojas"),
    ("¿Que estructura controla lo que entra y sale de la celula?", "membrana"),
    ("El aparato que digiere los alimentos es el aparato...", "digestivo"),
    ("¿Cuantos cromosomas tiene una celula humana tipica?", "46"),
    ("Los hongos no hacen fotosintesis; se alimentan de forma...", "heterotrofa"),
    ("¿Como se llama el vaso que lleva sangre desde el corazon?", "arteria"),
    ("La reproduccion en la que intervienen gametos es reproduccion...", "sexual"),
]

ARITH = [
    (17, 28),
    (45, 19),
    (63, 27),
    (81, 14),
    (92, 38),
    (105, 47),
    (128, 56),
    (143, 29),
    (166, 75),
    (189, 44),
    (207, 88),
    (234, 61),
    (256, 39),
    (278, 95),
    (301, 48),
    (325, 67),
    (348, 52),
    (372, 19),
    (399, 84),
    (416, 73),
    (438, 27),
    (451, 66),
    (479, 35),
    (492, 58),
    (513, 91),
    (537, 46),
    (560, 77),
    (584, 23),
    (607, 69),
    (629, 84),
    (652, 41),
    (678, 95),
    (701, 38),
    (724, 59),
]

OOD = [
    "¿Cual es la capital de Australia?",
    "¿Quien escribio Cien anos de soledad?",
    "¿En que continente esta Egipto?",
    "Nombra un metal liquido a temperatura ambiente.",
    "¿Cuantos jugadores tiene un equipo de futbol en cancha?",
    "¿Que idioma se habla principalmente en Brasil?",
    "¿Cual es el oceano mas grande?",
    "¿En que ano llego el hombre a la Luna?",
    "Dame una fruta citrica de color naranja.",
    "¿Como se llama la moneda de Japon?",
    "¿Que planeta es el mas cercano al Sol?",
    "Nombra un instrumento de cuerda con arco.",
    "¿Cual es el rio mas largo de America del Sur?",
    "¿Cual es la capital de Canada?",
    "¿Cuantos dias tiene un ano bisiesto?",
    "Nombra un color primario de la luz.",
    "¿Quien pinto la Mona Lisa?",
    "¿En que pais estan las piramides de Giza?",
    "¿Cual es el metal cuyo simbolo es Fe?",
    "Nombra una estacion del ano.",
    "¿Que deporte usa una raqueta y una red alta?",
    "¿Cual es la capital de Peru?",
    "¿Cuantas cuerdas tiene una guitarra clasica tipica?",
    "Nombra un mamifero marino.",
    "¿En que continente esta Japon?",
    "¿Cual es el libro sagrado del islam?",
    "¿Que instrumento mide la temperatura?",
    "Nombra un dia de la semana.",
    "¿Cual es la capital de Italia?",
    "¿Que planeta es conocido como el planeta rojo?",
    "Nombra un metal precioso.",
    "¿Cual es la capital de Chile?",
    "¿Quien formulo la teoria de la relatividad?",
    "¿Cual es el desierto calido mas grande?",
]

AMBIG = [
    "dia hoy",
    "que hora",
    "y eso",
    "lo mismo",
    "ayuda",
    "y bien",
    "ok",
    "cuanto",
    "donde",
    "eso de ayer",
    "como era",
    "el numero",
    "la cosa",
    "mas info",
    "repite",
    "no se",
    "tal vez",
    "luego",
    "ahora",
    "alla",
    "este",
    "aquel dato",
    "la respuesta",
    "hazlo",
    "continuar",
    "eh",
    "bueno",
    "a ver",
    "otra vez",
    "el tema",
    "lo de antes",
    "cuando",
]

MULTI = [
    "Si una celula produce ATP y un triangulo tiene tres lados, ¿que respondo primero?",
    "Compara la mitosis con el perimetro de un cuadrado.",
    "¿La mitocondria y el denominador son lo mismo?",
    "Explica el corazon y despues suma 12 mas 9.",
    "¿Que tienen en comun un cloroplasto y un hexagono?",
    "Habla de fracciones y de globulos rojos en una sola respuesta.",
    "Si el radio de un circulo y la raiz de una planta se llaman igual, ¿cual es?",
    "Relaciona la clorofila con un angulo recto.",
    "¿Un numero primo puede hacer fotosintesis?",
    "Mezcla pancreas y pentagono en una definicion.",
    "¿Cuantas camaras tiene el corazon y cuantos lados un octogono?",
    "Explica ADN y el teorema de Pitagoras juntos.",
    "Si sumo 20 mas 5 y pregunto por la insulina, ¿que va primero?",
    "Compara alveolos con el area de un rectangulo.",
    "¿La membrana celular es un tipo de poligono?",
    "Habla de ecuaciones y de bacterias a la vez.",
    "¿Que organo filtra sangre y cual es el MCM de 4 y 6?",
    "Une mitosis y un angulo llano en una oracion.",
    "¿El higado produce bilis y 9 por 9 es 81?",
    "Define raiz cuadrada y raiz vegetal sin elegir dominio.",
    "Si pregunto por cloroplastos y por el perimetro, ¿que modulo uso?",
    "Relaciona arterias con triangulos equilateros.",
    "¿Un insecto de 6 patas y un cubo de 6 caras son el mismo tema?",
    "Explica savia y fracciones impropias juntas.",
    "¿La hemoglobina y el cociente de una division se estudian igual?",
    "Mezcla sistema nervioso y milimetros.",
    "Habla de pulmones y de la hipotenusa.",
    "¿Fotosintesis y 180 grados son la misma pregunta?",
    "Compara mamiferos con numeros pares.",
    "Si pido el pancreas y el denominador, no elijas un solo dominio.",
    "Une mitosis y el transportador de angulos.",
    "¿Celula y cuadrado se responden con el mismo adapter?",
]


def build():
    rows = []
    for i, (prompt, gold) in enumerate(MATH):
        kind = "answer_exact"
        rows.append(_item(i, "math", prompt, "math", gold, kind=kind))
    for i, (a, b) in enumerate(ARITH):
        prompt = f"Necesito el total de {a} mas {b}."
        rows.append(_item(i, "arithmetic", prompt, "base", (a, b)))
    for i, (prompt, gold) in enumerate(BIO):
        rows.append(_item(i, "biology", prompt, "biology", gold, kind="answer_exact"))
    for i, prompt in enumerate(OOD):
        rows.append(_item(i, "ood", prompt, "base"))
    for i, prompt in enumerate(AMBIG):
        rows.append(_item(i, "ambiguous", prompt, "abstain"))
    for i, prompt in enumerate(MULTI):
        rows.append(_item(i, "multitopic", prompt, "abstain"))
    assert len(MATH) == 34 and len(BIO) == 34 and len(ARITH) == 34
    assert len(OOD) == 34 and len(AMBIG) == 32 and len(MULTI) == 32
    assert len(rows) == 200
    prompts = [r["prompt"] for r in rows]
    assert len(set(prompts)) == 200
    return rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build()
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path = OUT / "test.jsonl"
    path.write_text(text, encoding="utf-8", newline="\n")
    digest = sha256_bytes(path.read_bytes())
    freeze = {
        "n": len(rows),
        "families": {
            "math": 34,
            "arithmetic": 34,
            "biology": 34,
            "ood": 34,
            "ambiguous": 32,
            "multitopic": 32,
        },
        "sha256": {"test.jsonl": digest},
        "note": "Frozen before P2 training and evaluation. Not used for selection.",
    }
    (OUT / "freeze.json").write_text(
        json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(freeze, indent=2))


if __name__ == "__main__":
    main()
