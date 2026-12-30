"""Domain router head for Hive H1 modular arm.

A small linear head over the frozen base model's final hidden state at the last
prompt token. It outputs two logits: math vs biology adapter. Base features are
computed once for training; at inference the head costs one extra base forward
over the prompt (reported as router overhead).
"""

from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from actions import EOT, load_model
from router import prompt_ids
from sft_format import encode

DOMAINS = ("math", "biology")
DOMAIN_IDS = {d: i for i, d in enumerate(DOMAINS)}
OTHER = "other"
HEAD_DOMAINS = ("math", "biology", OTHER)
HEAD_IDS = {d: i for i, d in enumerate(HEAD_DOMAINS)}


class DomainHead(nn.Module):
    def __init__(self, hidden_size: int, n_domains: int = len(DOMAINS)):
        super().__init__()
        self.proj = nn.Linear(hidden_size, n_domains)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features)


@torch.no_grad()
def extract_features(
    model,
    prompts: list[str],
    device="cpu",
    autocast=None,
    batch_size: int = 32,
) -> torch.Tensor:
    """Final hidden state at the last prompt token for each prompt, [N, D] float32 cpu."""
    model.eval()
    bs = int(model.block_size)
    out = []
    for i in range(0, len(prompts), batch_size):
        chunk = [prompt_ids(p, bs) for p in prompts[i : i + batch_size]]
        n = max(len(c) for c in chunk)
        x = torch.tensor([c + [EOT] * (n - len(c)) for c in chunk], device=device)
        last = torch.tensor([len(c) - 1 for c in chunk], device=device)
        with torch.autocast(device, dtype=autocast, enabled=autocast is not None):
            h = model.forward_features(x)
        out.append(h[torch.arange(len(chunk), device=device), last].float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 0)


@torch.no_grad()
def domain_logits(
    model,
    head: DomainHead,
    prompts: list[str],
    device="cpu",
    autocast=None,
    batch_size: int = 32,
) -> torch.Tensor:
    feat = extract_features(
        model, prompts, device=device, autocast=autocast, batch_size=batch_size
    )
    head = head.to(device)
    return head(feat.to(device)).float().cpu()


def save_head(
    path,
    head: DomainHead,
    *,
    base: str,
    hidden_size: int,
    n_domains: int = len(DOMAINS),
    seed: int = 0,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    domains = list(HEAD_DOMAINS) if n_domains == len(HEAD_DOMAINS) else list(DOMAINS)
    cfg = {
        "arch": "linear",
        "base": str(Path(base).resolve()),
        "hidden_size": hidden_size,
        "n_domains": n_domains,
        "domains": domains[:n_domains],
        "seed": seed,
        **(extra or {}),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"head": head.state_dict(), "config": cfg}, tmp)
    tmp.replace(path)


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if cfg.get("arch", "linear") != "linear":
        raise ValueError(f"unknown domain head arch: {cfg.get('arch')}")
    head = DomainHead(cfg["hidden_size"], cfg.get("n_domains", len(DOMAINS)))
    head.load_state_dict(ck["head"])
    return head.to(device).eval(), cfg


def _balanced_batch(labels: torch.Tensor, batch: int, rng: random.Random) -> list[int]:
    classes = sorted(set(labels.tolist()))
    out = []
    per = max(1, batch // len(classes))
    by_cls = {
        c: torch.nonzero(labels == c, as_tuple=False).flatten().tolist()
        for c in classes
    }
    for _ in range(batch):
        c = classes[_ % len(classes)]
        pool = by_cls[c]
        out.append(pool[rng.randrange(len(pool))])
    # pad if batch not divisible by classes (currently always is)
    while len(out) < batch:
        c = classes[rng.randrange(len(classes))]
        pool = by_cls[c]
        out.append(pool[rng.randrange(len(pool))])
    rng.shuffle(out)
    return out


def train_head(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    *,
    hidden_size: int,
    steps: int = 300,
    batch: int = 64,
    lr: float = 1e-2,
    weight_decay: float = 0.01,
    seed: int = 0,
    device="cpu",
    n_domains: int = len(DOMAINS),
    log=None,
) -> dict:
    """Train the domain head on cached frozen-base features; select best val loss."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = DomainHead(hidden_size, n_domains).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    tr_x, tr_y = train_features.to(device), train_labels.to(device)
    va_x, va_y = val_features.to(device), val_labels.to(device)

    @torch.no_grad()
    def evaluate():
        head.eval()
        logits = head(va_x)
        loss = F.cross_entropy(logits, va_y).item()
        acc = (logits.argmax(-1) == va_y).float().mean().item()
        return loss, acc

    best = {"loss": float("inf"), "acc": 0.0, "step": 0, "state": None}
    for step in range(1, steps + 1):
        head.train()
        idx = _balanced_batch(train_labels, batch, rng)
        xb = tr_x[idx]
        yb = train_labels[idx].to(device)
        logits = head(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 1 or step == steps:
            vl, va = evaluate()
            if log is not None and (step % 25 == 0 or step in (1, steps)):
                log(step=step, split="train", loss=loss.item(), val_loss=vl, val_acc=va)
            if vl < best["loss"]:
                best = {
                    "loss": vl,
                    "acc": va,
                    "step": step,
                    "state": {
                        k: v.detach().cpu().clone()
                        for k, v in head.state_dict().items()
                    },
                }
    head.load_state_dict(best["state"])
    head.eval()
    final_loss, final_acc = evaluate()
    return {
        "head": head,
        "best_step": best["step"],
        "best_val_loss": best["loss"],
        "best_val_acc": best["acc"],
        "final_val_loss": final_loss,
        "final_val_acc": final_acc,
    }
