"""Gramática de execute: los scripts del dataset pasan máscara por máscara y los inválidos se cortan."""

from common import check

from actions import END_ID
from copyconstraint import ScriptCopy, table
from grammar import Grammar, combine
from sft_format import encode

SCRIPTS = [
    "let r = 1n;\nfor (let i = 0; i < 3; i++) r = (r * 7n) % 11n;\nreturn String(r);",
    'return String(BigInt("12") * BigInt("34"));',
    (
        "const lists = await codemode.checklist.lists.list();\n"
        'const list = lists.find((l) => l.name === "Sikrex");\n'
        "if (!list) return null;\n"
        "const items = await codemode.checklist.items.list({ listId: list.id });\n"
        "return items.filter((i) => i.done).length;"
    ),
    (
        "const lists = await codemode.checklist.lists.list();\n"
        "let best = null;\n"
        "for (const l of lists) if (best === null || l.open > best.open) best = l;\n"
        "return best ? best.name : null;"
    ),
    (
        'const c = await codemode.wegraph.proposals.update({ rationale: "Hecho", op: { op: "add_node", node: { id: "wg.x", type: "Conocimiento", label: "X", content: "Y" } } });\n'
        "return c.status;"
    ),
]

g = Grammar()
t = table()
for s in SCRIPTS:
    ids = []
    for tok in encode(s):
        m = g.allowed(ids)
        check(
            bool(m[tok]),
            f"script permitido en cada token ({s[:24]!r}, tok {t.bytes[tok]!r})",
        )
        ids.append(tok)
    m = g.allowed(ids)
    check(bool(m[END_ID]), f"END permitido solo al completar ({s[:24]!r})")
g.close() if False else None

# inválidos: tokens que rompen la sintaxis no están en la máscara
ids = encode("const x = ")
m = g.allowed(ids)
semi = t.by_bytes[b";"]
rpar = t.by_bytes[b")"]
check(
    not bool(m[semi]) and not bool(m[rpar]),
    "tras `const x = ` no se permiten `;` ni `)`",
)
check(bool(m[END_ID]) is False, "prefijo incompleto no permite END")

ids = encode('return "abc')
m = g.allowed(ids)
check(not bool(m[END_ID]), "string sin cerrar no permite END")
check(bool(m[t.by_bytes[b'"']]), "el string sin cerrar acepta la comilla de cierre")
nl = t.by_bytes[b"\n"]
check(not bool(m[nl]), "string sin cerrar no acepta salto de linea")

ids = encode("return 1;")
m = g.allowed(ids)
check(bool(m[END_ID]), "programa completo permite END")

ids = encode("return 1 + ")
m = g.allowed(ids)
check(
    not bool(m[t.by_bytes[b";"]]) and not bool(m[t.by_bytes[b")"]]),
    "tras un operador binario no se permite ; ni )",
)

# combinación con copy constraint: el script del dataset sigue pasando ambos filtros
prompt = "La empresa Sikrex tiene 12 empleados, 34 proyectos y fue fundada en 1999."
s = 'return String(BigInt("12") + BigInt("34"));'
proc = combine(ScriptCopy(prompt), g)
ids = []
for tok in encode(s):
    check(bool(proc.allowed(ids)[tok]), "copy + gramática permiten el script esperado")
    ids.append(tok)
g.close()
print("PASS test_grammar")
