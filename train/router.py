"""Probabilidad del router: softmax restringido a los 4 tokens de accion en la primera posicion."""
import torch
import torch.nn.functional as F

from actions import ACTION_IDS, ACTIONS, EOT
from sft_format import encode


def prompt_ids(prompt: str, block_size: int) -> list[int]:
    return encode(prompt)[-(block_size - 1) :]


@torch.no_grad()
def action_logits(model, prompts: list[str], device="cpu", batch_size=16, autocast=None) -> torch.Tensor:
    """[N, 4] logits crudos de los tokens de accion tras el prompt (orden de `ACTIONS`)."""
    model.eval()
    bs = model.block_size
    out = []
    for i in range(0, len(prompts), batch_size):
        chunk = [prompt_ids(p, bs) for p in prompts[i : i + batch_size]]
        n = max(len(c) for c in chunk)
        x = torch.tensor([c + [EOT] * (n - len(c)) for c in chunk], device=device)
        with torch.autocast(device, dtype=autocast, enabled=autocast is not None):
            logits, _ = model(x)
        last = torch.tensor([len(c) - 1 for c in chunk], device=device)
        sel = logits[torch.arange(len(chunk), device=device), last][:, ACTION_IDS]
        out.append(sel.float().cpu())
    return torch.cat(out) if out else torch.zeros(0, len(ACTIONS))


def ece(conf: torch.Tensor, correct: torch.Tensor, bins: int = 10) -> float:
    """Expected Calibration Error con `bins` bins de igual ancho sobre la confianza."""
    if len(conf) == 0:
        return 0.0
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(correct[m].float().mean().item() - conf[m].mean().item())
    return total


def router_metrics(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> dict:
    """acc_action, ece (confianza = prob. de la accion elegida) y precision/recall por accion."""
    probs = F.softmax(logits / temperature, dim=-1)
    conf, pred = probs.max(-1)
    correct = pred == labels
    per = {}
    for i, a in enumerate(ACTIONS):
        tp = ((pred == i) & (labels == i)).sum().item()
        n_pred, n_true = (pred == i).sum().item(), (labels == i).sum().item()
        per[a] = {
            "precision": tp / n_pred if n_pred else None,
            "recall": tp / n_true if n_true else None,
            "support": n_true,
        }
    return {
        "acc_action": correct.float().mean().item() if len(labels) else 0.0,
        "ece": ece(conf, correct),
        "nll": F.cross_entropy(logits / temperature, labels).item() if len(labels) else 0.0,
        "per_action": per,
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling: T que minimiza la NLL sobre val (LBFGS sobre log T, acotado a [0.05, 20])."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp().clamp(0.05, 20), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20).item())


def labels_of(examples: list[dict]) -> torch.Tensor:
    return torch.tensor([ACTIONS.index(e["target_action"]) for e in examples])
