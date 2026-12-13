"""Forward instrumentado para la vista "Por dentro": lo que pasa adentro del modelo en una pasada.

Reimplementa `Block.forward` con la atencion explicita (softmax(QK^T/sqrt(d)) con mascara causal) para poder
leer los pesos de atencion; usa los mismos pesos del checkpoint, asi que los logits coinciden con `GPT.forward`
(lo verifica tests/test_internals.py). Corre en fp32 (124M entra de sobra) y sin gradientes.

Devuelve, para la ultima posicion (la que predice el proximo token):
  tokens       ids + texto de cada token (los especiales con su nombre)
  embeddings   norma de la fila de wte y de wpe por token, similitud coseno entre tokens del prompt,
               vecinos mas cercanos en el vocabulario y un tramo del vector de cada token
  layers       por capa: atencion (promedio de cabezas, TxT) y por cabeza desde la ultima posicion,
               cuanto suman la atencion y el MLP al residuo, y la "lente de logits" (ln_f + head sobre el residuo
               de esa capa): top-5 tokens y probabilidad de cada accion del router
  next         top-k del proximo token (logit y probabilidad con T=1), entropia
  route        probabilidades de las 4 acciones con la temperatura calibrada
"""
import math
import time

import torch
import torch.nn.functional as F

from actions import ACTION_IDS, ACTIONS, EOT, MIN_VOCAB, SPECIAL_IDS
from sft_format import decode

NAMES = {i: tok for tok, i in SPECIAL_IDS.items()} | {EOT: "<|endoftext|>"}
MAX_ATTN = 64  # posiciones de la matriz de atencion (las ultimas)
MAX_SIM = 32  # tokens de la matriz de similitud y de los vecinos (los ultimos)
VEC_DIMS = 48  # tramo del vector de embedding que se muestra


def tok_text(i: int) -> str:
    return NAMES.get(i) or decode([i])


def r(x: float, n=4) -> float:
    return round(float(x), n)


@torch.no_grad()
def inspect(model, ids: list[int], temperature=1.0, top_k=40, neighbors=6) -> dict:
    t0 = time.perf_counter()
    model.eval()
    dev = model.wte.weight.device
    ids = ids[-(model.block_size - 1) :]
    T = len(ids)
    if T == 0:
        raise ValueError("no hay tokens")
    real = min(model.wte.weight.size(0), MIN_VOCAB)  # sin las filas de padding del vocab
    W = model.wte.weight[:real].float()
    idx = torch.tensor(ids, device=dev)

    tok_e = W[idx]
    pos_e = model.wpe.weight[:T].float()
    x = tok_e + pos_e

    # --- embeddings ---------------------------------------------------------------------------
    s0 = max(0, T - MAX_SIM)
    Wn = F.normalize(W, dim=-1)
    en = Wn[idx[s0:]]
    sim = en @ en.T
    near_s, near_i = (en @ Wn.T).topk(neighbors + 1, dim=-1)  # el primero es el propio token
    emb = {
        "offset": s0,
        "tok_norm": [r(v, 3) for v in tok_e.norm(dim=-1).tolist()],
        "pos_norm": [r(v, 3) for v in pos_e.norm(dim=-1).tolist()],
        "sim": [[r(v, 3) for v in row] for row in sim.tolist()],
        "neighbors": [
            [{"id": int(j), "text": tok_text(int(j)), "cos": r(c, 3)} for c, j in zip(cs, js) if int(j) != ids[s0 + k]][
                :neighbors
            ]
            for k, (cs, js) in enumerate(zip(near_s.tolist(), near_i.tolist()))
        ],
        "vec": [[r(v, 3) for v in row[:VEC_DIMS]] for row in tok_e[s0:].tolist()],
        "dim": int(W.size(1)),
    }

    # --- capas ----------------------------------------------------------------------------------
    a0 = max(0, T - MAX_ATTN)
    mask = torch.ones(T, T, device=dev, dtype=torch.bool).tril()
    act_idx = torch.tensor(ACTION_IDS, device=dev)
    layers = []
    for L, b in enumerate(model.blocks):
        B, D, H = 1, x.size(-1), b.n_head
        hd = D // H
        q, k, v = b.qkv(b.ln1(x.unsqueeze(0))).float().split(D, dim=2)
        q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)  # (1, H, T, T)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        a_out = b.proj(y)[0].float()
        x = x + a_out
        m_out = b.out(F.gelu(b.fc(b.ln2(x.unsqueeze(0)))))[0].float()
        x = x + m_out

        lens = model.head(model.ln_f(x[-1:]))[0, :real].float()
        p = lens.softmax(-1)
        top_p, top_i = p.topk(5)
        ap = (lens[act_idx] / temperature).softmax(-1)
        layers.append(
            {
                "attn_mean": [[r(v, 3) for v in row[a0:]] for row in att[0].mean(0)[a0:].tolist()],
                "attn_heads_last": [[r(v, 3) for v in row] for row in att[0, :, -1, :].tolist()],
                "attn_norm": r(a_out[-1].norm(), 3),
                "mlp_norm": r(m_out[-1].norm(), 3),
                "resid_norm": r(x[-1].norm(), 3),
                "lens_top": [{"id": int(i), "text": tok_text(int(i)), "p": r(pp)} for pp, i in zip(top_p.tolist(), top_i.tolist())],
                "lens_actions": {a: r(ap[j]) for j, a in enumerate(ACTIONS)},
            }
        )

    # --- proximo token ----------------------------------------------------------------------------
    logits = model.head(model.ln_f(x[-1:]))[0, :real].float()
    probs = logits.softmax(-1)
    entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum())
    lt, li = logits.topk(top_k)
    route = (logits[act_idx] / temperature).softmax(-1)

    return {
        "tokens": [{"id": i, "text": tok_text(i), "special": i in NAMES} for i in ids],
        "context": int(model.block_size),
        "n_layer": len(model.blocks),
        "n_head": int(model.blocks[0].n_head),
        "attn_offset": a0,
        "embeddings": emb,
        "layers": layers,
        "next": {
            "top": [
                {"id": int(i), "text": tok_text(int(i)), "logit": r(l, 3), "p": r(probs[i], 5)}
                for l, i in zip(lt.tolist(), li.tolist())
            ],
            "entropy": r(entropy, 3),
        },
        "route": {
            "temperature": r(temperature),
            "probs": {a: r(route[j]) for j, a in enumerate(ACTIONS)},
            "raw_logits": {a: r(logits[ACTION_IDS[j]], 3) for j, a in enumerate(ACTIONS)},
        },
        "ms": r((time.perf_counter() - t0) * 1000, 1),
    }
