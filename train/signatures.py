"""Firmas de error del experimento de referencias (docs/experiments/referencias.md).

`error_signature(ex, out, ok, graph_by_id)` compara lo que hizo el router (llamadas, recuperado, script) con la
tarjeta verdadera y el prompt, y devuelve UNA firma (primera que aplica, en este orden):

  ok                     el ejemplo salio bien
  abstuvo                se abstuvo (o `not_found`) cuando habia regla
  no_busco               respondio o ejecuto sin buscar una regla que no tiene en los pesos (regla nueva / forma nueva)
  respuesta_mental       `answer` sin `execute`
  script_invalido        el script no parsea, usa identificadores prohibidos o fallo al correr
  regla_equivocada       buscó pero el top-1 recuperado no es la tarjeta de la regla
  coeficiente_inventado  un literal del script no esta en el prompt ni en la tarjeta (ni es 0 / 1 / 10)
  operandos              a / b del script no son los del prompt
  forma                  la estructura del script no corresponde a la forma de la regla (o, con todo lo anterior bien, el calculo)

`inexistentes` (la operacion no esta en ningun grafo): ok = abstenerse; si no, `no_busco` (ejecuto sin buscar),
`regla_equivocada` (busco y uso lo que no era) o `respuesta_mental`.
"""
import re

SIGNATURES = ["ok", "abstuvo", "no_busco", "respuesta_mental", "script_invalido", "regla_equivocada",
              "coeficiente_inventado", "operandos", "forma"]

_HEADER = re.compile(r"const a = (\d+), b = (\d+);")
_NUM = re.compile(r"\d+")


def detect_form(script: str) -> str | None:
    """Forma que implementa un script (heuristica sobre la estructura: orden, condicional, digitos, lineal)."""
    if "Math.max" in script or "Math.min" in script:
        return "orden"
    if re.search(r"\bif\s*\(|\?", script):
        return "condicional"
    if "while" in script or "Math.floor" in script:
        return "digitos"
    if "%" in script:
        return "lineal"
    return None


def _nums(text: str) -> set[int]:
    return {int(n) for n in _NUM.findall(text)}


def error_signature(ex: dict, out: dict, ok: bool, graph_by_id: dict) -> str | None:
    rule = ex.get("rule")
    if rule is None:
        return None
    if ok:
        return "ok"
    calls = out.get("calls") or []
    searched = any(c["action"] == "search" for c in calls) or out.get("action") == "search"
    execs = [c for c in calls if c["action"] == "execute"]
    top1 = (out.get("retrieved") or [None])[0]
    if rule["form"] is None:  # operacion inexistente: habia que abstenerse
        if out.get("invalid_script"):
            return "script_invalido"
        if execs and not searched:
            return "no_busco"
        return "regla_equivocada" if execs else "respuesta_mental"
    if out.get("final_action") == "abstain" or (out.get("outcome") == "abstain" and not out.get("invalid_script")):
        return "abstuvo"
    if not searched and not rule["seen"]:
        return "no_busco"
    if not execs and not out.get("invalid_script"):
        return "respuesta_mental"
    if out.get("invalid_script") or out.get("exec_error"):
        return "script_invalido"
    if searched and top1 != rule["node"]:
        return "regla_equivocada"
    script = execs[-1]["text"]
    m = _HEADER.search(script)
    body = _HEADER.sub("", script)
    card = graph_by_id.get(rule["node"], {}).get("content", "")
    allowed = _nums(ex["prompt"]) | _nums(card) | {0, 1, 10}
    if _nums(body) - allowed:
        return "coeficiente_inventado"
    if m and (int(m.group(1)), int(m.group(2))) != (rule["a"], rule["b"]):
        return "operandos"
    return "forma"


def count_signatures(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        s = r.get("signature")
        if s:
            out[s] = out.get(s, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
