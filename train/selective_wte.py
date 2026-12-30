"""Selective tied embedding/output rows for Hive LoRA adapters.

The frozen GPT ties ``wte`` and ``head`` to one table. Training a LoRA adapter
while leaving that table frozen cannot separate near-clone rows. This module
keeps the original table frozen and trains a small Parameter that holds only
the selected rows. Unselected rows are never passed to the optimizer, so
weight decay and Adam moments cannot move them.

The selected rows are stored next to the LoRA weights. At load time they are
written back into the tied table; every other row stays at the base values.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SELECT_MODES = (
    "theory-targets",
    "theory-all",
    "math-targets",
    "math-all",
    "bio-targets",
    "bio-all",
)
BASE_PARAM_COUNT = 123_999_744


def _unique_ids(samples, targets_only: bool) -> list[int]:
    ids: set[int] = set()
    for sample in samples:
        if targets_only:
            for token_id, mask in zip(sample.ids, sample.mask):
                if mask:
                    ids.add(int(token_id))
        else:
            ids.update(int(token_id) for token_id in sample.ids)
    return sorted(ids)


def select_row_ids(data: dict, mode: str) -> list[int]:
    """Choose trainable embedding rows from the matching domain train split only."""
    if mode not in SELECT_MODES:
        raise ValueError(f"unknown row select mode: {mode}")
    if mode == "bio-targets":
        return _unique_ids(data["biology"]["train_pools"][0][1], targets_only=True)
    if mode == "bio-all":
        return _unique_ids(data["biology"]["train_pools"][0][1], targets_only=False)
    theory = data["math"]["train_pools"][0][1]
    arithmetic = data["math"]["train_pools"][1][1]
    if mode == "theory-targets":
        return _unique_ids(theory, targets_only=True)
    if mode == "theory-all":
        return _unique_ids(theory, targets_only=False)
    if mode == "math-targets":
        return _unique_ids(theory + arithmetic, targets_only=True)
    if mode == "math-all":
        return _unique_ids(theory + arithmetic, targets_only=False)
    raise ValueError(f"unknown row select mode: {mode}")


def target_token_ids(samples) -> set[int]:
    ids: set[int] = set()
    for sample in samples:
        for token_id, mask in zip(sample.ids, sample.mask):
            if mask:
                ids.add(int(token_id))
    return ids


class SelectiveRows(nn.Module):
    """Trainable copies of selected tied wte/head rows."""

    def __init__(self, row_ids: torch.Tensor, rows: torch.Tensor, vocab_size: int):
        super().__init__()
        if row_ids.ndim != 1:
            raise ValueError("row_ids must be 1-D")
        if rows.ndim != 2 or rows.size(0) != row_ids.numel():
            raise ValueError("rows must have shape [n_selected, dim]")
        self.register_buffer("row_ids", row_ids.to(dtype=torch.long))
        mapping = torch.full((int(vocab_size),), -1, dtype=torch.long, device=row_ids.device)
        mapping[row_ids.to(dtype=torch.long)] = torch.arange(
            row_ids.numel(), device=row_ids.device, dtype=torch.long
        )
        self.register_buffer("id_to_sel", mapping)
        self.rows = nn.Parameter(rows.detach().clone())

    def compose(self, frozen_weight: torch.Tensor) -> torch.Tensor:
        """Return a tied table with selected rows replaced by the trained copies."""
        return frozen_weight.index_copy(
            0, self.row_ids, self.rows.to(dtype=frozen_weight.dtype)
        )

    def embed(self, idx: torch.Tensor, frozen_weight: torch.Tensor) -> torch.Tensor:
        """Look up frozen rows, then overwrite selected token ids with trained copies."""
        hidden = F.embedding(idx, frozen_weight)
        selected = self.id_to_sel[idx]
        take = selected >= 0
        gathered = F.embedding(selected.clamp(min=0), self.rows.to(dtype=hidden.dtype))
        return torch.where(take.unsqueeze(-1), gathered, hidden)

    def logits(self, hidden: torch.Tensor, frozen_weight: torch.Tensor) -> torch.Tensor:
        """Project hidden states with the frozen table, then replace selected columns."""
        logits = F.linear(hidden, frozen_weight)
        chosen = F.linear(hidden, self.rows.to(dtype=hidden.dtype))
        return logits.index_copy(-1, self.row_ids, chosen)


def _composed_weight(model: nn.Module) -> torch.Tensor:
    return model.selective_rows.compose(model.wte.weight)


def _patch_forwards(model: nn.Module, efficient: bool = True) -> None:
    if getattr(model, "_selective_rows_patched", False):
        return

    def _embed(self, idx):
        if efficient:
            return self.selective_rows.embed(idx, self.wte.weight)
        return F.embedding(idx, _composed_weight(self))

    def _logits(self, hidden):
        if efficient:
            return self.selective_rows.logits(hidden, self.wte.weight)
        return F.linear(hidden, _composed_weight(self))

    def forward_features(self, idx):
        T = idx.size(1)
        x = _embed(self, idx) + self.wpe(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = (
                checkpoint(block, x, use_reentrant=False)
                if self.gc and self.training
                else block(x)
            )
        return self.ln_f(x)

    def forward(self, idx, targets=None):
        x = self.forward_features(idx)
        logits = _logits(self, x)
        loss = (
            None
            if targets is None
            else F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.view(-1)
            )
        )
        return logits, loss

    def forward_cached(self, idx, past=None, position_ids=None, attn_mask=None):
        T = idx.size(1)
        start = 0 if past is None else past[0][0].size(2)
        if start + T > self.block_size:
            raise ValueError(
                f"KV cache excede block_size ({start + T} > {self.block_size})"
            )
        pos = (
            torch.arange(start, start + T, device=idx.device)
            if position_ids is None
            else position_ids
        )
        x = _embed(self, idx) + self.wpe(pos)
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(
                x,
                past=(past[i] if past is not None else None),
                return_past=True,
                attn_mask=attn_mask,
            )
            presents.append(present)
        logits = _logits(self, self.ln_f(x))
        return logits, tuple(presents)

    model.forward_features = forward_features.__get__(model, type(model))
    model.forward = forward.__get__(model, type(model))
    model.forward_cached = forward_cached.__get__(model, type(model))
    model._selective_rows_patched = True
    model._selective_efficient = bool(efficient)


def attach_selective_rows(
    model: nn.Module, row_ids, init_rows=None, efficient: bool = True
) -> SelectiveRows:
    """Freeze the tied table and train only the selected row copies."""
    device = model.wte.weight.device
    dtype = model.wte.weight.dtype
    ids = torch.as_tensor(list(row_ids), dtype=torch.long, device=device)
    if ids.numel() == 0:
        raise ValueError("row_ids must be non-empty")
    if init_rows is None:
        rows = model.wte.weight.data.index_select(0, ids).clone()
    else:
        rows = torch.as_tensor(init_rows, device=device, dtype=dtype)
    module = SelectiveRows(ids, rows, vocab_size=model.wte.weight.size(0))
    model.add_module("selective_rows", module)
    model.wte.weight.requires_grad_(False)
    if model.head.weight is not model.wte.weight:
        model.head.weight.requires_grad_(False)
    _patch_forwards(model, efficient=efficient)
    return module


def unfreeze_full_wte(model: nn.Module) -> None:
    """Train the entire tied embedding/output table."""
    model.wte.weight.requires_grad_(True)


def wte_payload(model: nn.Module) -> dict | None:
    """Serialize trained embedding rows, if any, for the adapter file."""
    if hasattr(model, "selective_rows"):
        rows = model.selective_rows
        return {
            "mode": "selective",
            "row_ids": rows.row_ids.detach().cpu(),
            "weight": rows.rows.detach().cpu(),
        }
    if model.wte.weight.requires_grad:
        return {
            "mode": "full",
            "weight": model.wte.weight.detach().cpu(),
        }
    return None


def apply_wte_payload(model: nn.Module, payload: dict | None) -> None:
    """Write trained rows into the tied table. Unselected rows stay unchanged."""
    if not payload:
        return
    mode = payload.get("mode")
    weight = payload["weight"]
    target = model.wte.weight
    with torch.no_grad():
        if mode == "full":
            if tuple(weight.shape) != tuple(target.shape):
                raise ValueError(
                    f"full wte shape {tuple(weight.shape)} != {tuple(target.shape)}"
                )
            target.copy_(weight.to(device=target.device, dtype=target.dtype))
            return
        if mode == "selective":
            row_ids = payload["row_ids"].to(device=target.device, dtype=torch.long)
            rows = weight.to(device=target.device, dtype=target.dtype)
            if rows.size(0) != row_ids.numel() or rows.size(1) != target.size(1):
                raise ValueError("selective wte rows do not match row_ids or width")
            target.index_copy_(0, row_ids, rows)
            return
        raise ValueError(f"unknown wte payload mode: {mode}")


def frozen_row_mask(n_rows: int, row_ids, device=None) -> torch.Tensor:
    mask = torch.ones(n_rows, dtype=torch.bool, device=device)
    ids = torch.as_tensor(list(row_ids), dtype=torch.long, device=device)
    mask[ids] = False
    return mask


def assert_unselected_unchanged(
    current: torch.Tensor, frozen: torch.Tensor, row_ids
) -> None:
    mask = frozen_row_mask(current.size(0), row_ids, device=current.device)
    if not torch.equal(current[mask], frozen[mask]):
        delta = (current[mask] - frozen[mask]).abs().max().item()
        raise AssertionError(
            f"unselected embedding rows changed (max abs delta {delta})"
        )
