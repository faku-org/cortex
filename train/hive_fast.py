"""Faster Hive H1 training helpers.

The legacy trainer pads every sequence to 128, rebuilds Python tensors each
step, runs two micro-batches, and scores the full vocabulary at pad positions.
This module keeps the same examples and the same per-micro-batch loss
normalization, but packs tensors once, merges the micro-batches into one
forward, and computes logits only on positive-weight targets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from actions import EOT
from sft_format import to_xy


def pack_sample(sample, max_len: int, action_weight: float, copy_weight: float = 1.0):
    return to_xy(sample, max_len, action_weight, copy_weight)


def pack_pool(samples, max_len: int, action_weight: float, copy_weight: float = 1.0):
    return [pack_sample(s, max_len, action_weight, copy_weight) for s in samples]


def static_pad_len(rows, max_len: int, multiple: int = 8) -> int:
    """Pad length that covers every packed row, aligned for tensor cores."""
    longest = 1
    for x, _, _ in rows:
        longest = max(longest, len(x))
    longest = min(int(max_len), longest)
    if multiple > 1:
        aligned = ((longest + multiple - 1) // multiple) * multiple
        longest = min(int(max_len), aligned)
    return max(1, longest)


def collate_packed(rows, pad_to: int, device):
    """Pad packed (x, y, w) rows to a fixed length and move them to device."""
    xs, ys, ws = [], [], []
    real = 0
    for x, y, w in rows:
        if len(x) > pad_to:
            x, y, w = x[:pad_to], y[:pad_to], w[:pad_to]
        pad = pad_to - len(x)
        real += len(x)
        xs.append(x + [EOT] * pad)
        ys.append(y + [0] * pad)
        ws.append(w + [0.0] * pad)
    return (
        torch.tensor(xs, device=device),
        torch.tensor(ys, device=device),
        torch.tensor(ws, device=device),
        real,
    )


def project_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "selective_rows"):
        if getattr(model, "_selective_efficient", False):
            return model.selective_rows.logits(hidden, model.wte.weight)
        return F.linear(hidden, model.selective_rows.compose(model.wte.weight))
    return model.head(hidden)


def loss_from_hidden(model, hidden, y, w) -> torch.Tensor:
    """Weighted next-token loss using only positions with positive weight."""
    selected = w > 0
    if not bool(selected.any()):
        return hidden.float().sum() * 0.0
    logits = project_logits(model, hidden[selected])
    target = y[selected]
    weight = w[selected]
    ce = F.cross_entropy(logits.float(), target, reduction="none")
    return (ce * weight).sum() / weight.sum().clamp(min=1.0)


def merged_microbatch_loss(model, micro_rows, pad_to: int, device):
    """One forward over concatenated micro-batches, averaged per micro-batch.

    ``micro_rows`` is a list of micro-batches; each micro-batch is a list of
    packed (x, y, w) rows. Returns (loss, real_tokens, padded_tokens).
    """
    if not micro_rows:
        raise ValueError("need at least one micro-batch")
    sizes = [len(rows) for rows in micro_rows]
    if len(set(sizes)) != 1:
        raise ValueError("micro-batches must have the same size")
    flat = [row for rows in micro_rows for row in rows]
    x, y, w, real = collate_packed(flat, pad_to, device)
    hidden = model.forward_features(x)
    losses = []
    start = 0
    for n in sizes:
        sl = slice(start, start + n)
        losses.append(loss_from_hidden(model, hidden[sl], y[sl], w[sl]))
        start += n
    loss = sum(losses) / len(losses)
    return loss, real, int(x.numel())
