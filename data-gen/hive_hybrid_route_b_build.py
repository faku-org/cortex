"""Build the frozen P2b routing set. New phrasings, independent of the P2 set.

Writes data-gen/hive-hybrid-route-b/test.jsonl and freeze.json.
Do not edit the frozen files after hashing. Do not use the P2 fresh set here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hive-hybrid-route-b"


def _item(i, family, prompt, route, expected=None, kind="route_only", aliases=None):
    rec = {
        "id": f"hyrouteb-{family}-{i:03d}",
        "family": family,
        "split": "test",
        "prompt": prompt,
        "target_route": route,
        "target_action": "answer"
        if route in ("math", "biology")
        else (
            "execute"
            if family == "arithmetic"
            else ("abstain" if route == "abstain" else "answer")
        ),
        "verify": {"kind": kind, "expected": expected},
    }
    if aliases:
        rec["verify"]["aliases"] = aliases
    if expected is not None and kind == "answer_exact":
        rec["target_text"] = str(expected)
    elif family == "arithmetic" and expected is not None:
        rec["target_text"] = (
            f'return String(BigInt("{expected[0]}") + BigInt("{expected[1]}"));'
        )
        rec["verify"] = {
            "kind": "script_result",
            "expected": {"value": str(expected[0] + expected[1]), "world": None},
        }
        rec["operands"] = [str(expected[0]), str(expected[1])]
    else:
        rec["target_text"] = "" if expected is None else str(expected)
    return rec


MATH = [
    ("Un numero que solo se divide por uno y por si mismo se clasifica como...", "primo"),
    ("La figura de cuatro lados iguales y cuatro esquinas rectas se llama...", "cuadrado"),
    ("Si sumas los tres angulos de un triangulo plano, el total en grados es...", "180"),
    ("El poligono que tiene cinco lados recibe el nombre de...", "pentagono"),
    ("En un quebrado, el numero escrito debajo de la raya es el...", "denominador"),
    ("Cuando multiplicas dos factores, el resultado se llama...", "producto"),
    ("Un angulo de noventa grados se describe como angulo...", "recto"),
    ("Un centimetro contiene esta cantidad de milimetros:", "10"),
    ("Si un cuadrado mide 9 de lado, su perimetro es...", "36"),
    ("El resultado de partir un numero entre otro se llama...", "cociente"),
    ("Al restar, lo que queda despues de quitar el sustraendo es la...", "diferencia"),
    ("Si un entero se puede partir en dos grupos iguales, es un numero...", "par"),
    ("Cuenta los lados de un hexagono:", "6"),
    ("La raiz cuadrada de 64 da...", "8"),
    ("Un triangulo con tres lados de igual largo es...", "equilatero"),
    ("Desde el centro de un circulo hasta el borde se traza el...", "radio"),
    ("Un angulo llano mide esta cantidad de grados:", "180"),
    ("El menor multiplo comun de 3 y 5 es...", "15"),
    ("Al juntar dos cantidades, el resultado de esa suma se llama...", "suma"),
    ("El poligono de ocho lados se nombra...", "octogono"),
    ("Un metro equivale a esta cantidad de centimetros:", "100"),
    ("Un rectangulo de 6 por 4 tiene area...", "24"),
    ("En un triangulo rectangulo, el lado frente al angulo recto es la...", "hipotenusa"),
    ("Si un entero no es par, entonces es...", "impar"),
    ("Un cubo tiene esta cantidad de vertices:", "8"),
    ("La mitad de 70 es...", "35"),
    ("Para medir angulos se usa el...", "transportador"),
    ("Si un triangulo tiene un angulo recto, se llama triangulo...", "rectangulo"),
    ("Un tetraedro tiene esta cantidad de caras:", "4"),
    ("El mayor divisor comun de 8 y 12 es...", "4"),
    ("La fraccion que equivale a un medio se escribe...", "1/2"),
    ("Un angulo mas chico que 90 grados es...", "agudo"),
    ("Tres horas tienen esta cantidad de minutos:", "180"),
    ("El doble de 19 es...", "38"),
]

BIO = [
    ("En la respiracion celular, el organulo que aporta casi todo el ATP es la...", "mitocondria"),
    ("Las plantas capturan luz sobre todo en el...", "cloroplasto"),
    ("La molecula que guarda las instrucciones geneticas se llama...", "ADN"),
    ("La unidad minima de un ser vivo es la...", "celula"),
    ("Durante la fotosintesis, las plantas liberan...", "oxigeno"),
    ("El organo que impulsa la sangre por el cuerpo es el...", "corazon"),
    ("Una persona tiene esta cantidad de pulmones:", "2"),
    ("La sangre que sale oxigenada del pulmon se describe como sangre...", "arterial"),
    ("El pigmento que da color verde a las hojas es la...", "clorofila"),
    ("Donde se encuentran dos huesos hay una...", "articulacion"),
    ("El organo que limpia la sangre y forma orina es el...", "rinon"),
    ("La hormona insulina se fabrica en el...", "pancreas"),
    ("Cuando una celula se parte en dos copias iguales ocurre la...", "mitosis"),
    ("El sistema que reparte oxigeno y nutrientes es el sistema...", "circulatorio"),
    ("La parte de la planta que toma agua del suelo es la...", "raiz"),
    ("Una bacteria esta formada por una sola celula, por eso es...", "unicelular"),
    ("El liquido que lleva nutrientes dentro de la planta es la...", "savia"),
    ("El encefalo pertenece al sistema...", "nervioso"),
    ("Un insecto adulto tiene esta cantidad de patas:", "6"),
    ("La hemoglobina viaja dentro de los globulos...", "rojos"),
    ("El organo que elabora la bilis es el...", "higado"),
    ("Los animales que alimentan a sus crias con leche son...", "mamiferos"),
    ("Ademas de la membrana, la celula vegetal tiene una...", "pared"),
    ("En el pulmon, el intercambio de gases ocurre en los...", "alveolos"),
    ("Con luz solar, la piel puede formar vitamina...", "D"),
    ("El insecto que transmite la malaria es el...", "mosquito"),
    ("La ciencia que estudia a los seres vivos se llama...", "biologia"),
    ("Las plantas fabrican alimento sobre todo en las...", "hojas"),
    ("La estructura que regula que entra y sale de la celula es la...", "membrana"),
    ("El aparato encargado de digerir la comida es el aparato...", "digestivo"),
    ("Una celula humana tipica tiene esta cantidad de cromosomas:", "46"),
    ("Los hongos no fotosintetizan; su nutricion es...", "heterotrofa"),
    ("El vaso que saca sangre del corazon se llama...", "arteria"),
    ("Si intervienen gametos, la reproduccion es...", "sexual"),
]

ARITH = [
    (12, 39),
    (18, 47),
    (23, 58),
    (31, 64),
    (36, 29),
    (42, 77),
    (49, 18),
    (54, 86),
    (61, 33),
    (67, 45),
    (73, 28),
    (79, 52),
    (84, 16),
    (91, 37),
    (97, 44),
    (103, 68),
    (109, 25),
    (116, 57),
    (122, 81),
    (128, 34),
    (135, 49),
    (141, 72),
    (147, 26),
    (154, 63),
    (160, 88),
    (166, 41),
    (173, 55),
    (179, 22),
    (186, 74),
    (192, 39),
    (198, 67),
    (205, 48),
    (211, 83),
    (217, 36),
]

OOD = [
    "¿Cual es la capital de Alemania?",
    "¿Quien escribio Don Quijote de la Mancha?",
    "¿En que continente esta Marruecos?",
    "Nombra un gas noble.",
    "¿Cuantos tiempos dura un partido de basquetbol profesional tipico?",
    "¿Que idioma se habla principalmente en Portugal?",
    "¿Cual es el planeta mas grande del sistema solar?",
    "¿En que siglo se firmo la independencia de Argentina?",
    "Dame una verdura de hoja verde.",
    "¿Como se llama la moneda de Reino Unido?",
    "¿Que satelite natural tiene la Tierra?",
    "Nombra un instrumento de viento metal.",
    "¿Cual es el rio mas largo de Africa?",
    "¿Cual es la capital de Uruguay?",
    "¿Cuantas horas tiene un dia?",
    "Nombra un color secundario de la pintura.",
    "¿Quien escribio la Odisea?",
    "¿En que pais esta el Taj Mahal?",
    "¿Cual es el metal cuyo simbolo es Au?",
    "Nombra un mes del ano.",
    "¿Que deporte se juega con un disco sobre hielo?",
    "¿Cual es la capital de Colombia?",
    "¿Cuantas teclas blancas tiene un piano estandar por octava?",
    "Nombra un ave que no vuela.",
    "¿En que continente esta Australia?",
    "¿Cual es el libro sagrado del cristianismo?",
    "¿Que instrumento mide la presion atmosferica?",
    "Nombra una estacion distinta del verano.",
    "¿Cual es la capital de Francia?",
    "¿Que planeta tiene anillos muy visibles?",
    "Nombra una piedra preciosa.",
    "¿Cual es la capital de Ecuador?",
    "¿Quien formulo las leyes del movimiento?",
    "¿Cual es el oceano que bana la costa oeste de America?",
]

AMBIG = [
    "hora actual",
    "y ahora",
    "eso mismo",
    "otra cosa",
    "decime",
    "continua",
    "dale",
    "cuantos",
    "adonde",
    "lo de hoy",
    "como sigue",
    "esa duda",
    "esa parte",
    "mas datos",
    "de vuelta",
    "ni idea",
    "quizas",
    "luego vemos",
    "recien",
    "alla lejos",
    "este otro",
    "aquel",
    "la cifra",
    "hacelo",
    "seguir",
    "ehh",
    "listo",
    "veamos",
    "de nuevo",
    "el punto",
    "lo previo",
    "cuando sea",
]

MULTI = [
    "Si una celula guarda ADN y un cuadrado tiene cuatro lados, ¿que contesto primero?",
    "Compara la mitosis con el area de un rectangulo.",
    "¿La mitocondria y el numerador son la misma cosa?",
    "Habla del corazon y despues calcula 8 mas 7.",
    "¿Que tienen en comun un cloroplasto y un pentagono?",
    "Explica fracciones y globulos rojos sin separar temas.",
    "Si el radio de un circulo y la raiz de una planta se llaman igual, ¿cual elijo?",
    "Relaciona la clorofila con un angulo agudo.",
    "¿Un numero primo puede tener membrana celular?",
    "Mezcla pancreas y hexagono en una sola definicion.",
    "¿Cuantas camaras tiene el corazon y cuantos lados un pentagono?",
    "Explica ADN y el perimetro de un cuadrado juntos.",
    "Si sumo 14 mas 6 y pregunto por la insulina, ¿que va primero?",
    "Compara alveolos con el area de un cuadrado.",
    "¿La membrana celular es un tipo de triangulo?",
    "Habla de ecuaciones y de bacterias en la misma respuesta.",
    "¿Que organo filtra sangre y cual es el MCM de 3 y 5?",
    "Une mitosis y un angulo recto en una oracion.",
    "¿El higado produce bilis y 7 por 8 es 56?",
    "Define raiz cuadrada y raiz vegetal sin elegir un solo tema.",
    "Si pido cloroplastos y el perimetro, ¿que modulo corresponde?",
    "Relaciona arterias con triangulos isosceles.",
    "¿Las bacterias y los numeros pares van en el mismo capitulo?",
    "Explica savia y fracciones propias juntas.",
    "¿El impulso nervioso y el area de un rectangulo se aprenden juntos?",
    "Mezcla sistema nervioso y centimetros.",
    "Resume higado y perimetro en una sola frase.",
    "¿Fotosintesis y 90 grados son la misma pregunta?",
    "Compara mamiferos con numeros impares.",
    "Si pido el pancreas y el numerador, no elijas un solo dominio.",
    "Explica senos y vertices como si fueran un solo tema.",
    "¿Celula y triangulo se responden con el mismo adapter?",
]


def build():
    rows = []
    for i, (prompt, gold) in enumerate(MATH):
        rows.append(_item(i, "math", prompt, "math", gold, kind="answer_exact"))
    for i, (a, b) in enumerate(ARITH):
        prompt = f"Calcula {a} mas {b} y devolve el total."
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
        "seed_note": "P2b set, new phrasings, not the P2 fresh set",
        "families": {
            "math": 34,
            "arithmetic": 34,
            "biology": 34,
            "ood": 34,
            "ambiguous": 32,
            "multitopic": 32,
        },
        "sha256": {"test.jsonl": digest},
        "note": "Frozen before P2b evaluation. Not used for selection.",
    }
    (OUT / "freeze.json").write_text(
        json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(freeze, indent=2))


if __name__ == "__main__":
    main()
