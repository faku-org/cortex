"""Tabla markdown lado a lado de 2+ eval.json (fase 6: router vs linea base answer_only).

Uso: python compare.py runs/router-125m-v1/eval.json runs/answer-125m-v1/eval.json [--out ...]
Cada argumento es una ruta a eval.json o un run-id (se busca runs/<id>/eval.json). Escribe
runs/compare-<fecha>.md y la imprime. Por familia: exactitud y alucinacion; global: exactitud,
alucinacion, abstenciones correctas, ECE (si existe) y scripts invalidos ("-" = no aplica / no existe).
"""
import argparse
import json
import time
from pathlib import Path

from sft_format import RUNS_DIR


def load(arg: str) -> dict:
    p = Path(arg)
    if not p.is_file():
        p = RUNS_DIR / arg / "eval.json"
    rep = json.loads(p.read_text(encoding="utf-8"))
    rep.setdefault("mode", "router")  # eval.json previos al campo `mode` son del router
    return rep


def pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def num(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def render(reps: list[dict]) -> str:
    heads = [f"{r['run']} ({r['mode']}{'' if r.get('variant', 'base') == 'base' else ', ' + r['variant']})" for r in reps]
    lines = ["# Comparacion de evaluaciones", "", f"Test: `{reps[0].get('test', '?')}`. Cada celda: exactitud / alucinacion.", ""]
    row = lambda cells: "| " + " | ".join(cells) + " |"
    lines += [row(["Familia (n)"] + heads), row(["---"] + ["---:"] * len(reps))]
    fams = sorted({f for r in reps for f in r["by_family"]})
    for f in fams:
        cells = []
        for r in reps:
            s = r["by_family"].get(f)
            cells.append("-" if s is None else f"{pct(s['accuracy'])} / {pct(s['hallucination_rate'])} (n={s['n']})")
        lines.append(row([f] + cells))
    lines += ["", row(["Global"] + heads), row(["---"] + ["---:"] * len(reps))]
    metrics = [
        ("exactitud", lambda o: pct(o["accuracy"])),
        ("alucinaciones (tasa)", lambda o: pct(o["hallucination_rate"])),
        ("alucinaciones (n)", lambda o: str(o["hallucinations"])),
        ("abstenciones correctas", lambda o: pct(o["abstain_correct"])),
        ("ECE accion", lambda o: num(o.get("ece_action"))),
        ("ECE resultado", lambda o: num(o.get("ece_outcome"))),
        ("not_found (search)", lambda o: str(o["not_found"]) if o.get("not_found") is not None else "-"),
        ("scripts invalidos", lambda o: "-" if o.get("invalid_scripts") is None else str(o["invalid_scripts"])),
        ("n", lambda o: str(o["n"])),
    ]
    for name, fn in metrics:
        lines.append(row([name] + [fn(r["overall"]) for r in reps]))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="rutas a eval.json o run-ids (2 o mas)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if len(a.evals) < 2:
        raise SystemExit("hacen falta 2 o mas eval.json")
    md = render([load(e) for e in a.evals])
    out = Path(a.out) if a.out else RUNS_DIR / f"compare-{time.strftime('%Y-%m-%d')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
