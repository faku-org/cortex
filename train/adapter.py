"""Adaptadores LoRA para los módulos de Hive sobre el tronco GPT compartido.

Un adapter congela la base y agrega matrices de bajo rango (A, B) a las proyecciones
de atención/MLP de cada bloque. Con B=0 el adapter es identidad exacta (los logits
iniciales no cambian). El archivo guardado solo contiene las matrices LoRA + config;
la base (p. ej. runs/base-125m-v2/ckpt/best.pt) se carga aparte y se comparte.

Uso típico:
    model, cfg, ck = load_model(base_ckpt, device)
    init_special_rows(model)
    add_lora(model, rank=8, alpha=16)
    ... entrenar solo parámetros con requires_grad ...
    save_adapter(model, out_path, {"base": str(base_ckpt), "rank": 8, "alpha": 16, ...})
"""

import math
from pathlib import Path

import torch
import torch.nn as nn

from selective_wte import apply_wte_payload, wte_payload

DEFAULT_TARGETS = ("qkv", "proj", "fc", "out")


class LoRALinear(nn.Module):
    """W congelado + B A de bajo rango: y = W x + scaling * dropout(x) A^T B^T."""

    def __init__(
        self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0
    ):
        super().__init__()
        if isinstance(base, LoRALinear):
            raise TypeError("la capa ya tiene LoRA")
        if rank <= 0:
            raise ValueError("rank debe ser > 0")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        w = base.weight
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=w.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=w.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.drop(x).to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T
        return out + delta.to(out.dtype) * self.scaling


def add_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    targets=DEFAULT_TARGETS,
    dropout: float = 0.0,
) -> nn.Module:
    """Congela toda la base y envuelve qkv/proj/fc/out de cada bloque con LoRALinear."""
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:
        for name in targets:
            layer = getattr(block, name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"bloque.{name} no es Linear (¿ya tiene adapter?)")
            setattr(
                block, name, LoRALinear(layer, rank=rank, alpha=alpha, dropout=dropout)
            )
    if not hasattr(model, "adapter_config"):
        model.adapter_config = {"rank": rank, "alpha": alpha, "targets": list(targets)}
    return model


def trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in model.named_parameters()
        if ".lora_" in k and v.requires_grad
    }


def save_adapter(model: nn.Module, path, config: dict | None = None) -> None:
    state = lora_state_dict(model)
    if not state:
        raise ValueError("el modelo no tiene parámetros LoRA entrenables")
    cfg = {
        "rank": getattr(model, "adapter_config", {}).get("rank"),
        "alpha": getattr(model, "adapter_config", {}).get("alpha"),
        "targets": getattr(model, "adapter_config", {}).get("targets"),
        **(config or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {"adapter": state, "config": cfg}
    extra = wte_payload(model)
    if extra is not None:
        payload["wte"] = extra
        cfg["wte_mode"] = extra["mode"]
        if extra["mode"] == "selective":
            cfg["n_selected_rows"] = int(extra["row_ids"].numel())
    torch.save(payload, tmp)
    tmp.replace(path)


def load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = {
        k: v for k, v in model.named_parameters() if ".lora_" in k and v.requires_grad
    }
    missing = sorted(set(own) - set(state))
    extra = sorted(set(state) - set(own))
    if missing or extra:
        raise KeyError(f"adapter no coincide: faltan={missing[:3]} sobran={extra[:3]}")
    bad_shapes = [
        f"{k}: adapter {tuple(v.shape)} != model {tuple(own[k].shape)}"
        for k, v in state.items()
        if tuple(v.shape) != tuple(own[k].shape)
    ]
    if bad_shapes:
        shown = "; ".join(bad_shapes[:3])
        more = f" (+{len(bad_shapes) - 3} more)" if len(bad_shapes) > 3 else ""
        raise ValueError(f"adapter shape mismatch: {shown}{more}")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.to(own[k].device, own[k].dtype))


def apply_adapter(model: nn.Module, adapter_ckpt: dict) -> nn.Module:
    """Carga un adapter guardado con save_adapter() sobre un modelo base fresco."""
    cfg = adapter_ckpt.get("config", {})
    add_lora(
        model,
        rank=cfg.get("rank") or 8,
        alpha=cfg.get("alpha") or 16,
        targets=cfg.get("targets") or DEFAULT_TARGETS,
    )
    load_adapter_state(model, adapter_ckpt["adapter"])
    apply_wte_payload(model, adapter_ckpt.get("wte"))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Fusiona B*A en el peso base y desenvuelve las capas (para servir sin LoRA)."""
    targets = getattr(model, "adapter_config", {}).get("targets") or list(
        DEFAULT_TARGETS
    )
    with torch.no_grad():
        for block in model.blocks:
            for name in targets:
                layer = getattr(block, name, None)
                if not isinstance(layer, LoRALinear):
                    continue
                delta = (layer.lora_B @ layer.lora_A) * layer.scaling
                layer.base.weight.add_(delta.to(layer.base.weight.dtype))
                setattr(block, name, layer.base)
    return model
