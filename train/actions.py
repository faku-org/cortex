"""Tokens de accion del router (fase 5): ids, extension de vocab y carga de checkpoints.

Los ids van por encima de 50257 (<|endoftext|>) dentro del vocab ya padeado a 50304, asi que el
checkpoint base carga sin cambios de forma. Si un modelo tiene un vocab menor, `extend_state`
agrega filas. Las filas nuevas se inicializan con la media de los embeddings de los 50257 tokens
reales (arranque neutro: no hay informacion en las filas sin entrenar del padding).
"""
import torch

from model import GPT

EOT = 50256
ACTIONS = ["answer", "search", "execute", "abstain"]
ACTION_TOKENS = {a: f"<|{a}|>" for a in ACTIONS}  # mismo contrato que data-gen/tokens.ts
RESULT = "<|result|>"
END = "<|end|>"
SPECIALS = [ACTION_TOKENS[a] for a in ACTIONS] + [RESULT, END]
BASE_VOCAB = 50257
SPECIAL_IDS = {tok: BASE_VOCAB + 1 + i for i, tok in enumerate(SPECIALS)}  # 50258..50263
ACTION_IDS = [SPECIAL_IDS[ACTION_TOKENS[a]] for a in ACTIONS]
RESULT_ID = SPECIAL_IDS[RESULT]
END_ID = SPECIAL_IDS[END]
MIN_VOCAB = max(SPECIAL_IDS.values()) + 1


def extend_state(state: dict) -> dict:
    """Si wte/head tienen menos filas que MIN_VOCAB, las completa con la media (vocab chico)."""
    for key in ("wte.weight", "head.weight"):
        if key in state and state[key].size(0) < MIN_VOCAB:
            w = state[key]
            pad = w[:BASE_VOCAB].float().mean(0, keepdim=True).to(w.dtype).repeat(MIN_VOCAB - w.size(0), 1)
            state[key] = torch.cat([w, pad], 0)
    return state


def load_model(path, device="cpu", extend=True, grad_checkpointing=False):
    """Carga un checkpoint (base o SFT) del formato de train.py: {model, config, ...}."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    mcfg = dict(cfg["model"])
    state = ck["model"]
    if extend and state["wte.weight"].size(0) < MIN_VOCAB:
        state = extend_state(state)
        mcfg["vocab_size"] = state["wte.weight"].size(0)
    model = GPT(mcfg, grad_checkpointing)
    model.load_state_dict(state)
    return model.to(device), {**cfg, "model": mcfg}, ck


def init_special_rows(model: GPT):
    """Media de los embeddings reales en las filas especiales (modelo ya construido)."""
    with torch.no_grad():
        w = model.wte.weight
        w[list(SPECIAL_IDS.values())] = w[:BASE_VOCAB].float().mean(0).to(w.dtype)
