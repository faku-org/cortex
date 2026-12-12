"""internals.inspect: la atencion explicita reproduce GPT.forward y la salida tiene la forma que espera la UI."""
from common import TINY, check, make_tiny_ckpt

import torch

from actions import ACTIONS, load_model
from internals import MAX_ATTN, MAX_SIM, inspect
from sft_format import encode

model, _, _ = load_model(make_tiny_ckpt("tiny-internals"), "cpu")
model.eval()

ids = encode("Cuanto es la regla de prueba aplicada a 7?")
out = inspect(model, ids, temperature=1.3, top_k=10)

with torch.no_grad():
    ref = model(torch.tensor([ids]))[0][0, -1].float()
check(out["next"]["top"][0]["id"] == int(ref.argmax()), "el top-1 coincide con GPT.forward")
check(abs(out["next"]["top"][0]["logit"] - float(ref.max())) < 1e-2, "el logit top-1 coincide con GPT.forward")

T = len(ids)
check(len(out["tokens"]) == T and out["n_layer"] == TINY["n_layer"], "un token por id y una entrada por capa")
L0 = out["layers"][0]
check(len(L0["attn_mean"]) == min(T, MAX_ATTN) and len(L0["attn_heads_last"]) == TINY["n_head"], "forma de la atencion")
check(all(abs(sum(row) - 1) < 1e-2 for row in L0["attn_heads_last"]), "cada fila de atencion suma 1")
check(all(v == 0 for v in L0["attn_mean"][0][1:]), "mascara causal: la primera posicion no mira adelante")
check(abs(sum(out["route"]["probs"].values()) - 1) < 1e-3 and set(out["route"]["probs"]) == set(ACTIONS), "probabilidades del router")
check(len(out["embeddings"]["sim"]) == min(T, MAX_SIM) and len(out["embeddings"]["neighbors"][0]) == 6, "similitud y vecinos")
check(len(out["next"]["top"]) == 10, "top-k del proximo token")

# un prompt mas largo que la ventana de atencion se recorta a las ultimas posiciones
long_ids = encode(" uno dos tres" * 40)
lo = inspect(model, long_ids)
check(len(lo["layers"][0]["attn_mean"]) == MAX_ATTN and lo["attn_offset"] == len(long_ids) - MAX_ATTN, "recorte de la atencion")
