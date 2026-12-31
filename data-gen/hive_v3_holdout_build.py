"""Write a fresh Hive hold-out set, independent of the augmentation frames.

Prompts were authored from train concept ids and answers only. Frozen
hive-v3 test prompts were not used. The file is hashed before final eval.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "hive-v3"
OUT = ROOT / "hive-v3-holdout"

# 50 math + 50 biology. Wording is independent of train templates and of
# the augmentation styles.
MATH = [
    ("primo", "En una lista de enteros, 17 no se puede partir en factores propios. ¿Qué clase de entero es?"),
    ("compuesto", "El 21 admite divisores aparte de 1 y 21. ¿Cómo se clasifica?"),
    ("par", "Una cantidad que se puede repartir en dos montones iguales, ¿qué tipo de entero es?"),
    ("fraccion", "Anoto 5 sobre 8 para indicar partes de una tableta. ¿Qué clase de número escribí?"),
    ("numerador", "En 5/8, el 5 cuenta las partes tomadas. ¿Qué nombre tiene ese 5?"),
    ("denominador", "En 5/8, el 8 dice en cuántas partes se partió la tableta. ¿Qué nombre tiene ese 8?"),
    ("porcentaje", "Un cartel dice 15 de cada 100. ¿Qué clase de expresión es?"),
    ("perimetro", "Camino todo el borde de un cantero y sumo los lados. ¿Qué medida obtengo?"),
    ("area", "Quiero saber cuánta pintura cubre el piso de una pieza. ¿Qué medida necesito?"),
    ("triangulo", "Una señal vial tiene tres vértices. ¿Cuántos lados tiene esa figura?"),
    ("cuadrado", "Una baldosa tiene cuatro lados iguales y ángulos rectos. ¿Cuántos lados cuento?"),
    ("rectangulo", "La tapa de un libro es rectangular. ¿Cuántos lados tiene?"),
    ("angulo_recto", "La esquina de una ventana forma un ángulo recto. ¿Cuántos grados mide?"),
    ("angulo_llano", "Dos rayos opuestos forman una línea recta. ¿Cuántos grados hay en ese ángulo llano?"),
    ("angulo_completo", "Una vuelta entera alrededor de un punto, ¿cuántos grados suma?"),
    ("potencia", "Escribo 2·2·2·2 de forma abreviada. ¿Cómo se llama esa operación repetida?"),
    ("raiz_cuadrada", "Busco el valor que, multiplicado por sí mismo, da 49. ¿Cómo se llama ese valor?"),
    ("div2", "Todo entero par se puede dividir exactamente por un número chico. ¿Cuál es?"),
    ("div3", "Sumo las cifras de un entero para probar un divisor. ¿Qué divisor es?"),
    ("div5", "Si la última cifra de un entero es 0 o 5, ese entero se puede partir exactamente. ¿Entre qué divisor?"),
    ("impar", "Un entero que no se puede partir en dos grupos iguales, ¿qué tipo es?"),
    ("promedio", "Sumo tres notas y divido por tres. ¿Qué medida estoy calculando?"),
    ("pentagono", "Una figura cerrada tiene cinco vértices. ¿Cuántos lados tiene?"),
    ("hexagono", "Un panal muestra celdas de seis lados. ¿Cuántos lados tiene cada celda?"),
    ("octogono", "Una señal de stop es un octógono. ¿Cuántos lados tiene?"),
    ("cubo_caras", "Cuento las superficies planas de un dado de seis lados. ¿Qué número sale?"),
    ("cubo_vertices", "Un cubo de madera, ¿cuántas esquinas tiene?"),
    ("cubo_aristas", "Cuento los bordes de un dado cúbico, uno por cada unión de caras. ¿Qué total anoto?"),
    ("metro_cm", "Un metro de cinta, ¿a cuántos centímetros equivale?"),
    ("km_m", "Un kilómetro de ruta, ¿cuántos metros son?"),
    ("hora_min", "Una hora de clase, ¿cuántos minutos dura?"),
    ("dia_h", "Un día completo, ¿cuántas horas tiene?"),
    ("semana_d", "De lunes a domingo, sin saltar ninguno, ¿qué cantidad de jornadas hay?"),
    ("docena", "Pido una docena de huevos. ¿Cuántas unidades son?"),
    ("decena", "Una decena de lápices, ¿cuántas unidades son?"),
    ("centena", "Una centena de hojas, ¿cuántas unidades son?"),
    ("radio", "Desde el centro de una moneda hasta el borde hay un segmento. ¿Cómo se llama?"),
    ("diametro", "Un segmento que cruza el círculo pasando por el centro, ¿cómo se llama?"),
    ("hipotenusa", "En un triángulo rectángulo, el lado frente al ángulo recto, ¿cómo se llama?"),
    ("pi", "La razón entre el perímetro de un círculo y su diámetro, ¿qué nombre recibe?"),
    ("paralelas", "Dos rectas que no se cruzan y mantienen la misma distancia, ¿cómo se llaman?"),
    ("perpendiculares", "Dos rectas que se cortan formando ángulos rectos, ¿cómo se llaman?"),
    ("mediana", "Ordeno cinco números y tomo el del medio. ¿Qué estadístico es?"),
    ("moda", "El valor que más se repite en una lista, ¿cómo se llama?"),
    ("volumen", "Quiero saber cuánta agua entra en una caja. ¿Qué medida calculo?"),
    ("ecuacion", "Una igualdad con una letra desconocida, ¿cómo se llama en álgebra escolar?"),
    ("incognita", "En x+3=7, la letra x, ¿qué nombre recibe?"),
    ("mitad", "Para obtener mitades, ¿en cuántas partes iguales parto el entero?"),
    ("siglo_anos", "Un siglo, ¿cuántos años dura?"),
    ("triangulo_angulos", "Los ángulos interiores de un triángulo, ¿cuántos grados suman?"),
]

BIO = [
    ("camaras-corazon", "Aurículas y ventrículos del corazón humano, juntos, ¿cuántas cavidades suman?"),
    ("ventriculos-corazon", "Las cavidades que expulsan la sangre del corazón, ¿cuántas son?"),
    ("auriculas-corazon", "Arriba, el corazón tiene cámaras de entrada. ¿Cuántas cámaras de entrada hay?"),
    ("huesos-adulto", "Al terminar el crecimiento, el armazón interno de una persona suma muchas piezas óseas. ¿Cuántas suele haber?"),
    ("dientes-permanentes", "La dentición permanente completa, ¿cuántas piezas tiene?"),
    ("costillas", "La caja torácica humana, ¿cuántas costillas tiene en total?"),
    ("cromosomas-humanos", "En el núcleo de una célula del cuerpo, no de un gameto, el ADN se empaqueta en varias unidades. ¿Cuántas hay en humanos?"),
    ("pares-cromosomas", "Esos cromosomas humanos, ¿en cuántos pares se agrupan?"),
    ("pulmones", "El aparato respiratorio humano, ¿cuántos pulmones tiene?"),
    ("rinones", "El aparato urinario humano, ¿cuántos riñones tiene?"),
    ("patas-insecto", "Un insecto adulto típico, ¿cuántas patas tiene?"),
    ("patas-arana", "Miro un arácnido de jardín y cuento sus apéndices locomotores. ¿Qué número obtengo?"),
    ("alas-mariposa", "Un lepidóptero adulto despliega dos pares de alas. ¿Cuántas alas son en total?"),
    ("tentaculos-pulpo", "Un pulpo, ¿cuántos tentáculos tiene?"),
    ("mitocondria", "El orgánulo que produce la mayor parte del ATP, ¿cómo se llama?"),
    ("cloroplasto", "El orgánulo verde donde ocurre la fotosíntesis, ¿cómo se llama?"),
    ("ribosoma", "La estructura que arma proteínas a partir del ARN, ¿cómo se llama?"),
    ("nucleo", "El compartimento que guarda el ADN en una célula eucariota, ¿cómo se llama?"),
    ("membrana", "La envoltura que separa el interior celular del medio, ¿cómo se llama?"),
    ("fotosintesis", "El proceso con el que una planta fabrica glucosa usando luz, ¿cómo se llama?"),
    ("osmosis", "El paso de agua a través de una membrana semipermeable, ¿cómo se llama?"),
    ("mitosis", "Una célula del cuerpo se parte y deja dos copias con el mismo juego cromosómico. ¿Qué nombre tiene ese proceso?"),
    ("meiosis", "La división que produce gametos con la mitad de cromosomas, ¿cómo se llama?"),
    ("gen", "Un tramo de ADN que codifica un rasgo, ¿cómo se llama?"),
    ("adn", "En el núcleo hay un ácido nucleico de dos hebras enrolladas que archiva genes. ¿Cómo se lo nombra en clase?"),
    ("arn", "La molécula que copia información del ADN para fabricar proteínas, ¿cómo se llama?"),
    ("clorofila", "El color verde de una hoja se debe a una molécula que captura luz. ¿Qué nombre tiene?"),
    ("xilema", "El tejido vegetal que sube agua y sales desde la raíz, ¿cómo se llama?"),
    ("floema", "El tejido vegetal que reparte azúcares, ¿cómo se llama?"),
    ("estoma", "El poro de la hoja por donde entra y sale gas, ¿cómo se llama?"),
    ("hemoglobina", "Dentro de los eritrocitos hay una proteína con hierro que carga oxígeno. ¿Qué nombre escolar tiene?"),
    ("neurona", "La célula especializada en transmitir impulsos nerviosos, ¿cómo se llama?"),
    ("plaquetas", "Los fragmentos celulares que ayudan a cerrar una herida, ¿cómo se llaman?"),
    ("higado", "El órgano que produce bilis, ¿cómo se llama?"),
    ("pancreas", "El órgano que produce insulina, ¿cómo se llama?"),
    ("estomago", "El órgano en forma de bolsa donde sigue la digestión después del esófago, ¿cómo se llama?"),
    ("cerebelo", "La parte del encéfalo que coordina el equilibrio y el movimiento fino, ¿cómo se llama?"),
    ("traquea", "Después de la laringe, el aire baja por un conducto rígido hasta bifurcarse. ¿Cómo se llama ese conducto?"),
    ("alveolo", "Al final del árbol bronquial hay pequeñas bolsas donde la sangre toma oxígeno. ¿Cómo se llama cada bolsa?"),
    ("aorta", "Del ventrículo izquierdo sale el vaso arterial de mayor calibre. ¿Qué nombre recibe?"),
    ("diafragma", "El músculo que separa tórax y abdomen y ayuda a respirar, ¿cómo se llama?"),
    ("homeostasis", "La capacidad de mantener estables las condiciones internas, ¿cómo se llama?"),
    ("enzima", "Una proteína que acelera una reacción biológica, ¿cómo se llama?"),
    ("insulina", "Cuando sube el azúcar en sangre, el páncreas libera una señal química que la hace bajar. ¿Cuál es?"),
    ("vacuna", "Una inyección con antígenos atenuados enseña defensas sin enfermar del todo. ¿Cómo se llama ese preparado?"),
    ("habitat", "El ambiente concreto donde una especie encuentra comida y refugio, ¿qué término ecológico usa?"),
    ("productor", "En una cadena alimentaria, el ser que fabrica su alimento con luz, ¿cómo se llama?"),
    ("descomponedor", "El ser que degrada materia muerta y devuelve nutrientes, ¿cómo se llama?"),
    ("vertebrados", "Los animales con columna vertebral, ¿cómo se llaman?"),
    ("cromosomas-gameto", "Las células sexuales humanas llevan la mitad del juego cromosómico. ¿Cuántos cromosomas hay en cada una?"),
]


def _index(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("phrasing", 0)) == 0:
            out[row["concept_id"]] = row
    return out


def _row(domain: str, base: dict, prompt: str, i: int) -> dict:
    family = "matematica" if domain == "math" else "biologia"
    return {
        "id": f"{domain}-holdout-{base['concept_id']}-{i}",
        "family": family,
        "subtype": base.get("subtype", ""),
        "split": "holdout",
        "prompt": prompt,
        "target_action": "answer",
        "target_text": base["target_text"],
        "verify": base["verify"],
        "entities": [],
        "concept_id": base["concept_id"],
        "origin": base.get("origin", "old"),
        "answer_type": base["answer_type"],
        "phrasing": 0,
    }


def _write(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    math_idx = _index(SRC / "math-theory" / "train.jsonl")
    bio_idx = _index(SRC / "biology" / "train.jsonl")
    math_rows = [_row("math", math_idx[cid], prompt, i) for i, (cid, prompt) in enumerate(MATH)]
    bio_rows = [_row("biology", bio_idx[cid], prompt, i) for i, (cid, prompt) in enumerate(BIO)]
    assert len(math_rows) == 50 and len(bio_rows) == 50
    hashes = {
        "math-theory.jsonl": _write(OUT / "math-theory.jsonl", math_rows),
        "biology.jsonl": _write(OUT / "biology.jsonl", bio_rows),
        "n_math": 50,
        "n_biology": 50,
        "notes": [
            "Authored independently of augmentation frames.",
            "Frozen before final evaluation.",
            "Not used for checkpoint or recipe selection.",
        ],
    }
    (OUT / "freeze.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(json.dumps(hashes, indent=2), flush=True)


if __name__ == "__main__":
    main()
