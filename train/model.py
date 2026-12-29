"""GPT decoder-only (pre-norm, weight tying, SDPA causal)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["n_embd"]
        self.n_head = c["n_head"]
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(c.get("dropout", 0.0))

    def forward(self, x, past=None, return_past=False):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (
            t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
            for t in (q, k, v)
        )
        if past is not None:
            pk, pv = past
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        if past is None or T == 1:
            # Sin cache: causal clasico. Con cache y un solo token nuevo: atiende todas las claves cacheadas.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        else:
            # Varios tokens nuevos sobre cache: la posicion i ve hasta past_len + i.
            past_len = past[0].size(2)
            mask = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(
                diagonal=past_len
            )
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))
        return (x, (k, v)) if return_past else x


class GPT(nn.Module):
    def __init__(self, c, grad_checkpointing=False):
        super().__init__()
        self.block_size = c["block_size"]
        self.gc = grad_checkpointing
        self.wte = nn.Embedding(c["vocab_size"], c["n_embd"])
        self.wpe = nn.Embedding(c["block_size"], c["n_embd"])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["n_layer"]))
        self.ln_f = nn.LayerNorm(c["n_embd"])
        self.head = nn.Linear(c["n_embd"], c["vocab_size"], bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "out.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c["n_layer"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = (
                checkpoint(b, x, use_reentrant=False)
                if self.gc and self.training
                else b(x)
            )
        logits = self.head(self.ln_f(x))
        loss = (
            None
            if targets is None
            else F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.view(-1)
            )
        )
        return logits, loss

    def forward_cached(self, idx, past=None):
        """Inferencia con KV cache: `idx` son solo los tokens nuevos; `past` es [(k, v)] por capa.
        Devuelve (logits de los tokens nuevos, cache nuevo). No usa loss ni checkpointing."""
        T = idx.size(1)
        start = 0 if past is None else past[0][0].size(2)
        if start + T > self.block_size:
            raise ValueError(
                f"KV cache excede block_size ({start + T} > {self.block_size})"
            )
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        presents = []
        for i, b in enumerate(self.blocks):
            x, p = b(x, past=(past[i] if past is not None else None), return_past=True)
            presents.append(p)
        logits = self.head(self.ln_f(x))
        return logits, tuple(presents)
