"""Shared helpers for Hive v3 fact records."""

from __future__ import annotations


def fact(
    fid: str,
    origin: str,
    category: str,
    answer: str,
    answer_type: str,
    train: list[str],
    val: str,
    test: list[str],
    aliases: list[str] | None = None,
) -> dict:
    return {
        "id": fid,
        "origin": origin,
        "category": category,
        "answer": answer,
        "answer_type": answer_type,
        "aliases": aliases or [],
        "train": train,
        "val": val,
        "test": test,
    }


def count_train(qty: str, subject: str, feminine: bool = True) -> list[str]:
    how = "Cuántas" if feminine else "Cuántos"
    return [
        f"¿{how} {qty} tiene {subject}?",
        f"Indicá el número de {qty} de {subject}.",
        f"Contá las {qty} que hay en {subject}."
        if feminine
        else f"Contá los {qty} que hay en {subject}.",
        f"Necesito saber {how.lower()} {qty} hay en {subject}.",
        f"En una ficha escolar, ¿qué cifra corresponde a {qty} de {subject}?",
        f"Si revisás {subject}, ¿{how.lower()} {qty} vas a contar?",
        f"Decime la cantidad de {qty} de {subject}.",
    ]


def name_train(clue: str) -> list[str]:
    return [
        f"¿Cómo se llama {clue}?",
        f"¿Qué nombre recibe {clue}?",
        f"Decime el término para {clue}.",
        f"¿Qué palabra designa {clue}?",
        f"Necesito el nombre de {clue}.",
        f"Si hay que nombrar {clue}, ¿qué término corresponde?",
        f"Completá: el nombre de {clue} es...",
    ]


def measure_train(ask: str) -> list[str]:
    return [
        f"¿Cuánto mide {ask}?",
        f"Indicá la medida de {ask}.",
        f"¿Cuál es el valor de {ask}?",
        f"Necesito el número de {ask}.",
        f"En clase preguntan la medida de {ask}.",
        f"Decime cuánto vale {ask}.",
        f"Respondé con la medida de {ask}.",
    ]
