"""KV cache en el runtime: equivalencia numerica, misma decodificacion que sin cache y latencia."""

import time

from common import TINY, check

import torch

from model import GPT
from runtime import Router
from sft_format import encode


def tiny():
    torch.manual_seed(0)
    m = GPT(TINY)
    m.eval()
    return m


m = tiny()
ids = torch.tensor([[1, 5, 9, 12, 3, 7, 42, 11, 8]])
with torch.no_grad():
    full, _ = m(ids)
    # prefill + un token nuevo a la vez
    lg, past = m.forward_cached(ids[:, :5], None)
    check(
        torch.allclose(lg[0, -1], full[0, 4], atol=1e-4),
        "prefill coincide con forward completo",
    )
    for i in range(5, ids.size(1)):
        lg, past = m.forward_cached(ids[:, i : i + 1], past)
        check(
            torch.allclose(lg[0, -1], full[0, i], atol=1e-4),
            f"token {i} con cache coincide con forward completo",
        )
    check(past[0][0].size(2) == ids.size(1), "el cache crece un token por paso")
    # varios tokens nuevos sobre cache (T > 1)
    lg, past2 = m.forward_cached(ids[:, :4], None)
    lg2, past2 = m.forward_cached(ids[:, 4:], past2)
    check(
        torch.allclose(lg2[0, -1], full[0, -1], atol=1e-4)
        and past2[0][0].size(2) == ids.size(1),
        "chunk de varios tokens sobre cache coincide",
    )
    try:
        m.forward_cached(torch.ones(1, TINY["block_size"] + 1, dtype=torch.long))
        check(False, "exceder block_size debe fallar")
    except ValueError:
        check(True, "cache que excede block_size se rechaza")

# misma decodificacion con y sin KV cache
prompt = "Cuanto es 2+2?"
r_on = Router(m, graph=[], kv_cache=True)
r_off = Router(m, graph=[], kv_cache=False)
for text, mx in [("hola mundo", 16), (prompt, 12)]:
    a = r_on._decode(encode(text), mx)
    b = r_off._decode(encode(text), mx)
    check(a == b, f"misma salida con y sin cache ({len(a)} tokens)")
    check(len(a) > 0, "la decodificacion genera tokens")

# medicion de latencia: mismas condiciones, solo cambia el KV cache
seq = encode("El gato camina por la casa y luego")[-120:]
t0 = time.perf_counter()
out_off = r_off._decode(seq, 80)
t_off = time.perf_counter() - t0
t0 = time.perf_counter()
out_on = r_on._decode(seq, 80)
t_on = time.perf_counter() - t0
check(out_on == out_off, "la medicion genera los mismos tokens")
print(
    f"  medicion CPU diminuto ({len(out_on)} tok): sin cache {t_off * 1000:.0f} ms "
    f"({len(out_on) / t_off:.1f} tok/s), con cache {t_on * 1000:.0f} ms ({len(out_on) / t_on:.1f} tok/s)"
)
print("PASS test_kv_cache")
