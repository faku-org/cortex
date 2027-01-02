"""Decodificacion restringida por copia (sin reentrenar): los literales de la accion salen del prompt.

  ScriptCopy(prompt)  `execute`: dentro de un string "..." el contenido es un SUBSTRING del prompt; un numero
                      (fuera de strings) es un numero que aparece en el prompt o una constante 0..10.
  QueryCopy(prompt)   `search`: cada palabra de la consulta es una palabra del prompt o del vocabulario de
                      relaciones (empleados, fundada, sede...), asi la entidad sale copiada.

Ambas devuelven, para el texto generado hasta ahora (ids), una mascara bool [MIN_VOCAB] de tokens permitidos
(`allowed(ids)`), o None si no restringen esa posicion. Todo trabaja sobre BYTES del tokenizer tiktoken GPT-2
(un caracter UTF-8 puede venir partido en varios tokens). Los tokens que cruzan la comilla de cierre (`")`, `",`,
`");`) se validan por partes. Las comillas simples y los template literals no se tratan (el dataset solo usa `"`).
"""
import re
from functools import lru_cache

import torch

from actions import BASE_VOCAB, END_ID, MIN_VOCAB
from sft_format import GEN_OUT, _enc, read_jsonl

QUOTE = ord('"')
IDENT = set(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$")
SMALL_CONSTS = [str(i).encode() for i in range(11)]
MAX_TOK = 24  # bytes: los tokens mas largos que esto no se consideran como continuacion de copia
_DIGITS = re.compile(rb"^ ?[0-9]+$")
_FALLBACK_REL = ["campo", "ciudad", "empleados", "fundación", "fundada", "fundador", "habitantes", "natal", "nacimiento", "sede"]


class TokenTable:
    """Bytes de cada token real (ids < 50257) y los indices que usan las mascaras."""

    def __init__(self):
        self.size = BASE_VOCAB
        self.bytes: list[bytes | None] = []
        for i in range(self.size):
            try:
                self.bytes.append(_enc.decode_single_token_bytes(i))
            except Exception:
                self.bytes.append(None)
        self.by_bytes = {b: i for i, b in enumerate(self.bytes) if b}
        self.digit_ids = [i for i, b in enumerate(self.bytes) if b and _DIGITS.match(b)]
        self.digit_spaced = {i: self.bytes[i][:1] == b" " for i in self.digit_ids}
        self.digit_val = {i: self.bytes[i].lstrip(b" ") for i in self.digit_ids}
        self.quote_ids = [i for i, b in enumerate(self.bytes) if b and QUOTE in b]
        self.quote_parts = {i: self.bytes[i].split(b'"') for i in self.quote_ids}

    def prefixes(self, rem: bytes) -> list[int]:
        """Ids de tokens cuyos bytes son un prefijo no vacio de `rem`."""
        out = []
        for n in range(1, min(len(rem), MAX_TOK) + 1):
            t = self.by_bytes.get(rem[:n])
            if t is not None:
                out.append(t)
        return out


@lru_cache(maxsize=1)
def table() -> TokenTable:
    return TokenTable()


def _word_flags(text: str) -> list[bool]:
    """Por byte UTF-8: True si pertenece a una palabra (letra, digito o _). ¿ ¡ « » y similares no."""
    out = []
    for ch in text:
        out += [ch.isalnum() or ch == "_"] * len(ch.encode("utf-8"))
    return out


def _mask(allowed_ids, size=None) -> torch.Tensor:
    m = torch.zeros(size or MIN_VOCAB, dtype=torch.bool)
    if allowed_ids:
        m[torch.tensor(sorted(set(allowed_ids)))] = True
    return m


def tail_state(b: bytes):
    """Estado al final de `b`: ("str", contenido abierto) | ("num", digitos) | ("free", ultimo byte o None)."""
    in_str, start = False, 0
    for i, c in enumerate(b):
        if c == QUOTE:
            in_str = not in_str
            start = i + 1
    if in_str:
        return "str", b[start:]
    j = len(b)
    while j > 0 and 48 <= b[j - 1] <= 57:
        j -= 1
    if j < len(b) and (j == 0 or b[j - 1] not in IDENT):  # racha de digitos que no es parte de un identificador
        return "num", b[j:]
    return "free", (b[-1] if b else None)


class ScriptCopy:
    """`aligned=True` (default): el literal empieza y termina en limites de palabra del prompt (un substring que
    corta una palabra o un numero por la mitad, como "828" dentro de 9828301, no vale). `aligned=False`: substring."""

    def __init__(self, prompt: str, aligned: bool = True):
        self.aligned = aligned
        self.t = table()
        self.p = prompt.encode("utf-8")
        self.wb = _word_flags(prompt)
        nums = set(re.findall(rb"[0-9]+", self.p)) | set(SMALL_CONSTS)
        self.nums = nums
        self.num_prefixes = {n[:k] for n in nums for k in range(1, len(n) + 1)}

    # -- literales de string -------------------------------------------------------------------
    def _starts(self, lit: bytes) -> list[int]:
        """Posiciones del prompt donde empieza una aparicion de `lit` (alineada al inicio de palabra si `aligned`)."""
        p, out = self.p, []
        i = p.find(lit)
        while i != -1:
            if not self.aligned or i == 0 or not self.wb[i - 1]:
                out.append(i)
            i = p.find(lit, i + 1)
        return out

    def _in_p(self, s: bytes, closed: bool = False) -> bool:
        """`s` es copiable del prompt. `closed`: el literal termina aqui (tiene que acabar en limite de palabra)."""
        if not s:
            return True
        if not self.aligned:
            return s in self.p
        for i in self._starts(s):
            e = i + len(s)
            if not closed or e == len(self.p) or not self.wb[e]:
                return True
        return False

    def _str_allowed(self, lit: bytes, numeric: bool = False) -> set[int]:
        t, p, out = self.t, self.p, set()
        starts = [i + len(lit) for i in self._starts(lit)] if lit else self._starts(b"")
        for e in starts:  # continuacion de cada aparicion
            out.update(t.prefixes(p[e : e + MAX_TOK]))
        for i in t.quote_ids:  # tokens que cierran el literal (y siguen con puntuacion / otro literal)
            if numeric and not lit:
                continue  # operando numerico vacio: no cerrar el literal sin copiar al menos un token
            parts = t.quote_parts[i]
            if self._in_p(lit + parts[0], closed=True) and all(self._in_p(parts[k], closed=True) for k in range(2, len(parts), 2)):
                out.add(i)
        return out

    # -- fuera de strings ----------------------------------------------------------------------
    def _free_mask(self, prev: int | None, in_number: bool = False) -> torch.Tensor:
        t = self.t
        m = torch.ones(MIN_VOCAB, dtype=torch.bool)
        starts_ok = [i for i in t.digit_ids if t.digit_val[i] in self.num_prefixes]
        for i in t.digit_ids:  # un token de digitos que EMPIEZA un numero debe ser prefijo de uno permitido
            if t.digit_spaced[i] or (prev not in IDENT and not in_number):
                m[i] = False
        for i in starts_ok:
            if t.digit_spaced[i] or (prev not in IDENT and not in_number):
                m[i] = True
        if in_number:  # digitos sin espacio: solo extienden el numero (los maneja el llamador)
            for i in t.digit_ids:
                if not t.digit_spaced[i]:
                    m[i] = False
        for i in t.quote_ids:  # literales abiertos por el token: su contenido tiene que estar en el prompt
            parts = t.quote_parts[i]
            ks = range(1, len(parts), 2)
            m[i] = all(self._in_p(parts[k], closed=k < len(parts) - 1) for k in ks)
        return m

    def allowed(self, ids: list[int]) -> torch.Tensor | None:
        t = self.t
        b = b"".join(t.bytes[i] or b"" for i in ids if i < t.size)
        kind, st = tail_state(b)
        if kind == "str":
            numeric = bool(
                re.search(rb'(?<![A-Za-z0-9_$])(?:BigInt|Number|parseInt|parseFloat)\s*\(\s*"$', b)
            )
            m = _mask(self._str_allowed(st, numeric=numeric))
        elif kind == "num":
            ext = []
            for a in self.nums:  # extensiones que siguen siendo prefijo de un numero permitido
                if a.startswith(st) and len(a) > len(st):
                    ext += [i for i in t.prefixes(a[len(st) :]) if i in t.digit_val and not t.digit_spaced[i]]
            if st in self.nums:  # numero completo: puede terminar (o seguir si hay uno mas largo)
                m = self._free_mask(st[-1], in_number=True)
            else:
                m = torch.zeros(MIN_VOCAB, dtype=torch.bool)
            if ext:
                m[torch.tensor(sorted(set(ext)))] = True
        else:
            m = self._free_mask(st)
        if kind == "str":
            m[END_ID] = False
        else:
            m[END_ID] = kind != "num" or st in self.nums
        return m


_WORD_STRIP = ".,;:!?¿¡()\"'«»"


def prompt_words(prompt: str) -> set[bytes]:
    return {w.strip(_WORD_STRIP).encode("utf-8") for w in prompt.split() if w.strip(_WORD_STRIP)}


@lru_cache(maxsize=1)
def relation_words() -> tuple[str, ...]:
    """Palabras de relacion de las consultas de search de train (las que empiezan en minuscula)."""
    p = GEN_OUT / "train.jsonl"
    if not p.exists():
        return tuple(_FALLBACK_REL)
    ws = {w for e in read_jsonl(p) if e["target_action"] == "search" for w in e["target_text"].split() if w[:1].islower()}
    return tuple(sorted(ws | set(_FALLBACK_REL)))


class QueryCopy:
    def __init__(self, prompt: str, rel_words=None):
        self.t = table()
        self.vocab = prompt_words(prompt) | {w.encode("utf-8") for w in (rel_words if rel_words is not None else relation_words())}
        self.vocab.discard(b"")

    def allowed(self, ids: list[int]) -> torch.Tensor | None:
        t = self.t
        b = b"".join(t.bytes[i] or b"" for i in ids if i < t.size)
        cur = b.rsplit(b" ", 1)[-1]
        out = set()
        for w in self.vocab:
            if cur and w.startswith(cur) and len(w) > len(cur):
                out.update(t.prefixes(w[len(cur) :]))
            elif not cur:  # inicio de palabra (primer token o tras un espacio suelto): sin espacio inicial
                out.update(t.prefixes(w))
        if cur in self.vocab:  # palabra completa: se puede seguir con " otra" o terminar
            for w in self.vocab:
                out.update(t.prefixes(b" " + w))
        m = _mask(out)
        m[END_ID] = bool(cur in self.vocab and b)
        return m
