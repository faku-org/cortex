"""Gramática para la decodificación restringida de `execute` (fase 5).

En vez de validar el script DESPUÉS de generar (runtime v1), cada posición de decodificación
recibe una máscara de tokens permitidos: solo tokens cuya concatenación deja el prefijo como un
prefijo válido de un programa JavaScript (cuerpo de función async de Code Mode) según
`@babel/parser`. `<|end|>` solo se permite cuando el prefijo ya parsea completo.

El oráculo de sintaxis corre en un proceso Bun persistente (`grammar-oracle.ts`): los tokens
puros (identificadores, números, espacios, contenido de string) se filtran por clase con
máscaras precalculadas y los tokens ambiguos (sintaxis, keywords, comillas) se validan contra
el oráculo, con caché por firma de estado del parser. `combine` permite intersección con la
máscara de copia de literales (`copyconstraint.ScriptCopy`).
"""

import base64
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import torch

from actions import END_ID, MIN_VOCAB
from copyconstraint import table

ORACLE = Path(__file__).resolve().parent / "grammar-oracle.ts"

RESERVED = set(
    "await break case catch class const continue debugger default delete do else enum "
    "export extends false finally for function if import in instanceof let new static "
    "super switch this throw true try typeof var void while with yield async of null".split()
)

# Probes de estado: si el prefijo + probe sigue siendo prefijo válido, el parser está en un
# estado que admite ese tipo de continuación. La firma (bits de los probes) cachea la máscara
# de tokens ambiguos; dentro de un string se sondean las continuaciones tras cerrarlo.
SYNTAX_PROBES = [
    b"(",
    b")",
    b"{",
    b"}",
    b"[",
    b"]",
    b",",
    b";",
    b":",
    b".",
    b"?",
    b"+",
    b"-",
    b"*",
    b"/",
    b"%",
    b"=",
    b"!",
    b"<",
    b">",
    b"&",
    b"|",
    b"&&",
    b"||",
    b"===",
    b"=>",
    b"++",
    b"return",
    b"const",
    b"let",
    b"if",
    b"else",
    b"for",
    b"while",
    b"await",
    b"true",
    b"false",
    b"null",
    b"Math",
    b"BigInt",
    b"codemode",
    b'"',
    b'""',
    b'");',
    b'",',
    b'"]',
]
OUTSIDE_PROBES = [
    b"zzz",
    b" zzz",
    b"\nzzz",
    b"0",
    b" 0",
    b"\n0",
    *SYNTAX_PROBES,
]
INSIDE_PROBES = [b'"' + p for p in SYNTAX_PROBES]


def bun_path() -> str:
    p = shutil.which("bun") or str(Path.home() / ".bun" / "bin" / "bun.exe")
    if not Path(p).exists() and not shutil.which(p):
        raise RuntimeError("no encuentro bun para el oraculo de gramatica")
    return p


def _inside_string(b: bytes) -> bool:
    """True si el prefijo termina dentro de un string con comillas dobles (sin escapes)."""
    n = 0
    for c in b:
        if c == 0x22:
            n ^= 1
        elif c in (0x0A, 0x0D) and n:
            return False  # string roto: el oraculo rechaza cualquier continuacion
    return bool(n)


@lru_cache(maxsize=1)
def masks():
    """Máscaras por clase de token y lista de tokens ambiguos (sobre bytes del tokenizer)."""
    t = table()
    ident_re = __import__("re").compile(rb"[A-Za-z_$][A-Za-z0-9_$]*\Z")
    num_re = __import__("re").compile(rb"[0-9]+n?\Z")
    ws = torch.zeros(MIN_VOCAB, dtype=torch.bool)
    content = torch.zeros(MIN_VOCAB, dtype=torch.bool)
    ident_groups: dict[bytes, torch.Tensor] = {}
    num_groups: dict[bytes, torch.Tensor] = {}
    ambig: list[int] = []
    quote_ambig: list[int] = []

    def add(d, key, i):
        if key not in d:
            d[key] = torch.zeros(MIN_VOCAB, dtype=torch.bool)
        d[key][i] = True

    for i, b in enumerate(t.bytes):
        if not b:
            continue
        # fuera de strings: sin escapes, comillas simples ni backticks/templates
        bad_outside = b"\\`'" in b
        has_quote = 0x22 in b
        has_newline = b"\n" in b or b"\r" in b
        if not has_quote and not has_newline and b"\\`'" not in b:
            content[i] = True
        if bad_outside:
            continue
        ascii_ = all(c < 128 for c in b)
        lead = 0
        while lead < len(b) and b[lead] in (32, 10, 9, 13):
            lead += 1
        rest = b[lead:]
        if not rest:  # solo whitespace
            ws[i] = True
            continue
        if not ascii_:
            continue  # fuera de strings no se usan tokens no ASCII
        if ident_re.fullmatch(rest):
            if rest.decode() in RESERVED or rest == b"n":
                # `n` puede cerrar un BigInt (`1n`), no siempre es identificador.
                ambig.append(i)
            else:
                key = (
                    b"\nzzz"
                    if b"\n" in b[:lead] or b"\r" in b[:lead]
                    else (b" zzz" if lead else b"zzz")
                )
                add(ident_groups, key, i)
        elif num_re.fullmatch(rest):
            key = (
                b"\n0"
                if b"\n" in b[:lead] or b"\r" in b[:lead]
                else (b" 0" if lead else b"0")
            )
            add(num_groups, key, i)
        else:
            if has_quote:
                quote_ambig.append(i)
            ambig.append(i)
    return {
        "ws": ws,
        "content": content,
        "ident": ident_groups,
        "num": num_groups,
        "ambig_ids": ambig,
        "ambig_bytes": [t.bytes[i] for i in ambig],
        "quote_ids": quote_ambig,
        "quote_bytes": [t.bytes[i] for i in quote_ambig],
    }


def _tensor(ids: list[int], values: list[bool]) -> torch.Tensor:
    m = torch.zeros(MIN_VOCAB, dtype=torch.bool)
    if ids:
        m[torch.tensor(ids)] = torch.tensor(values, dtype=torch.bool)
    return m


class _Oracle:
    def __init__(self):
        cwd = Path(__file__).resolve().parent.parent
        self.p = subprocess.Popen(
            [bun_path(), str(ORACLE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=cwd,
        )

    def batch(self, prefix: bytes, candidates: list[bytes], complete: bool = False):
        req = {
            "p": base64.b64encode(prefix).decode("ascii"),
            "c": [base64.b64encode(c).decode("ascii") for c in candidates],
        }
        if complete:
            req["complete"] = True
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("oraculo de gramatica termino inesperadamente")
        return json.loads(line)

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


_KEEP = RESERVED | {
    "Math",
    "String",
    "BigInt",
    "Number",
    "JSON",
    "codemode",
    "true",
    "false",
    "null",
}
_IDENT_RE = __import__("re").compile(r"[A-Za-z_$][A-Za-z0-9_$]*")


def _context_key(prefix: bytes) -> tuple[str, str]:
    """Cola normalizada del prefijo + stack de brackets: desambigua la firma de probes."""
    s = prefix[-100:].decode("latin1")
    s = __import__("re").sub(r'"[^"\n]*"?', '"', s)
    s = __import__("re").sub(
        r"[A-Za-z_$][A-Za-z0-9_$]*",
        lambda m: m.group(0) if m.group(0) in _KEEP else "x",
        s,
    )
    s = __import__("re").sub(r"[0-9]+", "0", s)
    s = __import__("re").sub(r"\s+", " ", s).strip()
    stack: list[str] = []
    in_str = False
    for c in prefix.decode("latin1"):
        if c == '"':
            in_str = not in_str
        elif not in_str:
            if c in "([{":
                stack.append(c)
            elif c in ")]}":
                if stack:
                    stack.pop()
    return s, "".join(stack)


class Grammar:
    """Decodificación restringida por gramática: `allowed(ids_generados)` -> máscara bool."""

    def __init__(self):
        self.m = masks()
        self.oracle = None
        self.cache: dict[tuple, torch.Tensor] = {}

    def _ensure(self):
        if self.oracle is None:
            self.oracle = _Oracle()
        return self.oracle

    def close(self):
        if self.oracle is not None:
            self.oracle.close()
            self.oracle = None

    def _ambig_mask(self, prefix: bytes, sig: tuple, inside: bool) -> torch.Tensor:
        key = (inside, sig, _context_key(prefix))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        m = self.m
        if inside:
            ids, cands = m["quote_ids"], m["quote_bytes"]
        else:
            ids, cands = m["ambig_ids"], m["ambig_bytes"]
        res = self._ensure().batch(prefix, cands, complete=False)
        mask = _tensor(ids, res["r"])
        self.cache[key] = mask
        return mask

    def allowed(self, ids: list[int]) -> torch.Tensor:
        t = table()
        prefix = b"".join(t.bytes[i] or b"" for i in ids if 0 <= i < t.size)
        inside = _inside_string(prefix)
        m = self.m
        if inside:
            probes = INSIDE_PROBES
            res = self._ensure().batch(prefix, probes, complete=False)
            # tokens de puro contenido (incluye sintaxis sin comillas) siempre permitidos
            mask = m["content"].clone()
            mask[END_ID] = False
        else:
            probes = OUTSIDE_PROBES
            res = self._ensure().batch(prefix, probes, complete=True)
            mask = m["ws"].clone()
            for key, group in m["ident"].items():
                if key in probes and res["r"][probes.index(key)]:
                    mask |= group
            for key, group in m["num"].items():
                if key in probes and res["r"][probes.index(key)]:
                    mask |= group
            mask[END_ID] = bool(res.get("complete"))
        sig = (inside, tuple(res["r"]))
        mask |= self._ambig_mask(prefix, sig, inside)
        mask[END_ID] = bool((not inside) and res.get("complete"))
        return mask


def combine(*procs):
    """Combina máscaras de varios procesadores (AND) en uno solo; None = sin restricción."""
    filtered = [p for p in procs if p is not None]
    if not filtered:
        return None
    if len(filtered) == 1:
        return filtered[0]

    class _Combined:
        def allowed(self, ids):
            keep = None
            for p in filtered:
                ok = p.allowed(ids)
                if ok is None:
                    continue
                keep = ok.clone() if keep is None else keep & ok
            return keep

    return _Combined()
