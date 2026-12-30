"""CPU tests for selective tied embedding rows on a tiny GPT."""

import copy
import tempfile
from pathlib import Path

from common import TINY, check

import torch

from adapter import add_lora, apply_adapter, save_adapter
from model import GPT
from selective_wte import (
    apply_wte_payload,
    assert_unselected_unchanged,
    attach_selective_rows,
    wte_payload,
)


torch.manual_seed(0)
base = GPT(TINY).eval()
x = torch.randint(0, 100, (2, 12))
row_ids = [3, 11, 42, 12843]

model = copy.deepcopy(base)
add_lora(model, rank=4, alpha=8)
frozen = model.wte.weight.detach().clone()
attach_selective_rows(model, row_ids)
check(
    model.wte.weight.requires_grad is False,
    "tabla tied original queda congelada",
)
check(
    torch.equal(model.wte.weight.detach(), frozen),
    "adjuntar filas no cambia la tabla congelada",
)
with torch.no_grad():
    logits_attached = model(x)[0]
check(logits_attached.shape[-1] == TINY["vocab_size"], "logits usan vocab completo")

opt = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-2,
    weight_decay=0.1,
)
model.train()
loss = model(x)[0].float().square().mean()
opt.zero_grad()
loss.backward()
opt.step()
model.eval()
assert_unselected_unchanged(model.wte.weight.detach(), frozen, row_ids)
check(True, "filas no seleccionadas siguen exactamente iguales tras AdamW")
check(
    not torch.equal(model.selective_rows.rows.detach().cpu(), frozen[row_ids].cpu()),
    "filas seleccionadas si cambian",
)
check(
    torch.equal(model.wte.weight.detach(), frozen),
    "el entrenamiento selectivo no escribe la tabla congelada",
)

# Weight-decay trap: if the full table is in AdamW, unselected rows move.
trap = copy.deepcopy(base)
trap.wte.weight.requires_grad_(True)
trap_frozen = trap.wte.weight.detach().clone()
trap_opt = torch.optim.AdamW([trap.wte.weight], lr=1e-3, weight_decay=0.1)
trap.wte.weight.grad = torch.zeros_like(trap.wte.weight)
trap_opt.step()
moved = not torch.equal(trap.wte.weight.detach(), trap_frozen)
check(moved, "AdamW con weight decay mueve filas aunque el gradiente sea cero")

tmp = Path(tempfile.mkdtemp(prefix="cortex-rows-")) / "adapter.pt"
save_adapter(model, tmp, {"domain": "math"})
ck = torch.load(tmp, map_location="cpu", weights_only=False)
check(ck["wte"]["mode"] == "selective", "el adapter guarda las filas seleccionadas")
check(
    [int(i) for i in ck["wte"]["row_ids"].tolist()] == row_ids,
    "el adapter guarda los ids de fila",
)

fresh = copy.deepcopy(base).eval()
apply_adapter(fresh, ck).eval()
with torch.no_grad():
    logits_trained = model(x)[0]
    logits_loaded = fresh(x)[0]
check(
    torch.allclose(logits_loaded, logits_trained, atol=1e-5),
    "cargar adapter+filas reproduce los logits",
)
assert_unselected_unchanged(fresh.wte.weight.detach(), base.wte.weight.detach(), row_ids)
check(True, "al cargar, las filas no seleccionadas siguen en los valores base")

payload = wte_payload(model)
clone = copy.deepcopy(base)
apply_wte_payload(clone, payload)
check(
    torch.equal(clone.wte.weight[row_ids], model.selective_rows.rows.detach()),
    "apply_wte_payload escribe solo las filas entrenadas",
)

print("PASS test_selective_wte")
