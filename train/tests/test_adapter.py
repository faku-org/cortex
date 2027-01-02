"""Tests CPU del adapter LoRA sobre un GPT diminuto (sin tocar runs/ ni GPU)."""

import copy
import tempfile
from pathlib import Path

from common import TINY, check

import torch
from adapter import (
    DEFAULT_TARGETS,
    LoRALinear,
    add_lora,
    apply_adapter,
    lora_state_dict,
    merge_lora,
    save_adapter,
    trainable_params,
)
from model import GPT


torch.manual_seed(0)
base = GPT(TINY).eval()
ref = copy.deepcopy(base)

x = torch.randint(0, 100, (3, 16))
with torch.no_grad():
    logits_base = base(x)[0]

model = copy.deepcopy(base)
add_lora(model, rank=8, alpha=16)
model.eval()
with torch.no_grad():
    logits_lora = model(x)[0]
check(
    torch.allclose(logits_lora, logits_base, atol=1e-6),
    "B=0: el adapter arranca como identidad",
)

n_layer = TINY["n_layer"]
d = TINY["n_embd"]
# por bloque y capa: rank * (in + out); qkv 4d, proj 2d, fc 5d, out 5d => 16 * rank * d
expected_lora = n_layer * 8 * 16 * d
check(
    sum(p.numel() for p in trainable_params(model)) == expected_lora,
    "solo los parámetros LoRA son entrenables",
)
check(
    all(not p.requires_grad for n, p in model.named_parameters() if ".lora_" not in n),
    "la base queda congelada",
)
check(
    any(
        isinstance(getattr(b, n), LoRALinear)
        for b in model.blocks
        for n in DEFAULT_TARGETS
    ),
    "capas envueltas",
)

# Un paso de entrenamiento: solo los LoRA reciben gradiente.
opt = torch.optim.AdamW(trainable_params(model), lr=1e-3)
loss = model(x)[0].float().square().mean()
opt.zero_grad()
loss.backward()
base_grads = [
    n for n, p in model.named_parameters() if ".lora_" not in n and p.grad is not None
]
check(not base_grads, "la base no recibe gradientes")
check(
    any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable_params(model)),
    "LoRA recibe gradiente",
)
opt.step()

# Guardar y cargar en una base idéntica.
model.eval()
with torch.no_grad():
    logits_trained = model(x)[0]
tmp = Path(tempfile.mkdtemp(prefix="cortex-lora-")) / "adapter.pt"
save_adapter(model, tmp, {"base": "tiny-base", "domain": "matematica"})
ck = torch.load(tmp, map_location="cpu", weights_only=False)
check(
    ck["config"]["rank"] == 8 and ck["config"]["domain"] == "matematica",
    "adapter guarda config",
)
check(
    all(k.endswith(("lora_A", "lora_B")) for k in lora_state_dict(model)),
    "solo matrices LoRA en el archivo",
)

fresh = copy.deepcopy(base).eval()
apply_adapter(fresh, ck).eval()
with torch.no_grad():
    logits_loaded = fresh(x)[0]
check(
    torch.allclose(logits_loaded, logits_trained, atol=1e-6),
    "cargar el adapter reproduce los logits",
)

# Fusionar en los pesos deja de necesitar el módulo LoRA.
merged = copy.deepcopy(base).eval()
apply_adapter(merged, ck).eval()
merge_lora(merged)
check(
    not any(
        isinstance(getattr(b, n), LoRALinear)
        for b in merged.blocks
        for n in DEFAULT_TARGETS
    ),
    "merge desenvuelve",
)
with torch.no_grad():
    logits_merged = merged(x)[0]
check(
    torch.allclose(logits_merged, logits_trained, atol=1e-5),
    "merge equivale al adapter entrenado",
)
check(
    not torch.allclose(logits_base, logits_trained, atol=1e-6),
    "entrenar el adapter cambió la salida",
)

# Strict shape checks on load: mismatches fail loudly (no silent broadcast).
bad = copy.deepcopy(ck)
bad["adapter"]["blocks.0.qkv.lora_A"] = torch.zeros(1, d)
try:
    apply_adapter(copy.deepcopy(base).eval(), bad)
    raise AssertionError("shape broadcast no fallo")
except ValueError as e:
    check("blocks.0.qkv.lora_A" in str(e), "shape mismatch falla con la clave (broadcast)")

bad = copy.deepcopy(ck)
bad["adapter"]["blocks.0.fc.lora_B"] = torch.zeros(9, 9)
try:
    apply_adapter(copy.deepcopy(base).eval(), bad)
    raise AssertionError("shape mismatch no fallo")
except ValueError as e:
    check("blocks.0.fc.lora_B" in str(e), "shape mismatch falla con la clave (rank)")

print("PASS test_adapter")
