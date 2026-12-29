"""Sonda: transformer estándar vs looped (bloque de pesos compartidos) en pointer-chasing.

Tarea sintética: un grafo funcional con 12 aristas (una cadena de largo k + ruido).
El prompt trae las aristas mezcladas y una consulta "? q"; el modelo debe devolver
el nodo final siguiendo k saltos. Se entrena con k en 1..4 y se evalúa también en
k = 5..8 (extrapolación de largo). Un looped transformer puede gastar más loops en
test; un transformer estándar no puede cambiar su profundidad.

Uso (desde train/):
  .venv/Scripts/python.exe looped_probe.py --out ../runs/looped-probe/results.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ENT = 16
SEP, QRY, BOS = N_ENT, N_ENT + 1, N_ENT + 2
VOCAB = N_ENT + 3
N_EDGES = 12
MAX_LEN = 1 + N_EDGES * 3 + 2
LAST = MAX_LEN - 1


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n_head = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (
            t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
            for t in (q, k, v)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class TinyLM(nn.Module):
    """blocks=1 y loops>1 => bloque compartido aplicado loops veces (weight tying)."""

    def __init__(self, d, heads, blocks, loops):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, d)
        self.wpe = nn.Embedding(MAX_LEN, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(blocks))
        self.loops = loops
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, loops=None):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        if len(self.blocks) == 1:
            for _ in range(loops or self.loops):
                x = self.blocks[0](x)
        else:
            for b in self.blocks:
                x = b(x)
        return self.head(self.ln_f(x[:, LAST]))


def make_dataset(n_per_k, ks, seed):
    """Genera ejemplos vectorizados. X: [N, MAX_LEN], Y: [N] (índice de entidad)."""
    rng = np.random.default_rng(seed)
    E = N_ENT
    Xs, Ys = [], []
    for k in ks:
        N = n_per_k
        perm = np.argsort(rng.random((N, E)), axis=1)
        chain = perm[:, : k + 1]
        chain_edges = np.stack([chain[:, :-1], chain[:, 1:]], axis=2)  # [N,k,2]
        in_chain = np.zeros((N, E), dtype=np.int64)
        rows = np.repeat(np.arange(N), k + 1)
        in_chain[rows, chain.reshape(-1)] = 1
        m = N_EDGES - k
        order_noise = np.argsort(rng.random((N, E)) + in_chain * 10.0, axis=1)
        noise_src = order_noise[:, :m]
        noise_tgt = rng.integers(0, E, size=(N, m))
        # Los 4 nodos sin arista saliente (terminal + 3 extra) deben aparecer todos
        # como objetivo de alguna arista; si no, "nodo sin salida que es target"
        # filtra al terminal y sirve de atajo barato (sin seguir la cadena).
        if m >= 3:
            noise_tgt[:, :3] = order_noise[:, m : m + 3]
        noise_edges = np.stack([noise_src, noise_tgt], axis=2)
        edges = np.concatenate([chain_edges, noise_edges], axis=1)
        order = np.argsort(rng.random((N, N_EDGES)), axis=1)
        edges = np.take_along_axis(edges, order[:, :, None], axis=1)
        X = np.empty((N, MAX_LEN), dtype=np.int64)
        X[:, 0] = BOS
        for j in range(N_EDGES):
            base = 1 + 3 * j
            X[:, base] = edges[:, j, 0]
            X[:, base + 1] = edges[:, j, 1]
            X[:, base + 2] = SEP
        X[:, 1 + 3 * N_EDGES] = QRY
        X[:, 2 + 3 * N_EDGES] = chain[:, 0]
        Xs.append(X)
        Ys.append(chain[:, k])
    return torch.from_numpy(np.concatenate(Xs)), torch.from_numpy(np.concatenate(Ys))


@torch.no_grad()
def accuracy(model, x, y, loops=None):
    model.eval()
    hits = 0
    for i in range(0, len(x), 256):
        hits += (
            (model(x[i : i + 256], loops=loops).argmax(-1) == y[i : i + 256])
            .sum()
            .item()
        )
    return hits / len(x)


def train_one(name, blocks, loops, d, heads, steps, seed, lr, device, data):
    torch.manual_seed(seed)
    model = TinyLM(d, heads, blocks, loops).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95)
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05, anneal_strategy="cos"
    )
    xtr, ytr = data["train"]
    g = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    for _ in range(steps):
        model.train()
        idx = torch.randint(0, len(xtr), (128,), device=device, generator=g)
        logits = model(xtr[idx])
        loss = F.cross_entropy(logits, ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_s = time.time() - t0
    out = {
        "name": name,
        "params": n_params,
        "steps": steps,
        "train_s": round(train_s, 1),
        "loss": round(loss.item(), 3),
        "acc": {},
    }
    for k in range(1, 9):
        xe, ye = data["eval"][k]
        out["acc"][str(k)] = round(accuracy(model, xe, ye), 3)
    if len(model.blocks) == 1 and loops > 1:
        for extra in sorted({loops * 2, 8} - {loops}):
            out[f"acc_loops{extra}"] = {}
            for k in range(1, 9):
                xe, ye = data["eval"][k]
                out[f"acc_loops{extra}"][str(k)] = round(
                    accuracy(model, xe, ye, loops=extra), 3
                )
    return out


CONFIGS = [
    # name, bloques, loops, d, heads
    ("std2", 2, 1, 96, 4),
    ("std4", 4, 1, 96, 4),
    ("loop1x2", 1, 2, 96, 4),
    ("loop1x4", 1, 4, 96, 4),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed", type=int, help="corre solo este seed")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--data-per-k", type=int, default=32768)
    ap.add_argument("--out", default="../runs/looped-probe/results.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr = make_dataset(a.data_per_k, (1, 2, 3, 4), seed=1234)
    data = {"train": (xtr.to(device), ytr.to(device)), "eval": {}}
    for k in range(1, 9):
        xe, ye = make_dataset(512, (k,), seed=9000 + k)
        data["eval"][k] = (xe.to(device), ye.to(device))
    print(f"train={len(xtr)} eval=512/k device={device}", flush=True)
    results = []
    seeds = [a.seed] if a.seed is not None else list(range(a.seeds))
    for seed in seeds:
        for name, blocks, loops, d, heads in CONFIGS:
            r = train_one(
                name, blocks, loops, d, heads, a.steps, seed, a.lr, device, data
            )
            r["seed"] = seed
            results.append(r)
            print(
                f"seed {seed} {name:8s} params={r['params']:>7,} {r['train_s']:>5.1f}s loss={r['loss']:.3f} "
                f"k1-4={[r['acc'][str(k)] for k in range(1, 5)]} "
                f"k5-8={[r['acc'][str(k)] for k in range(5, 9)]}",
                flush=True,
            )
            if "acc_loops8" in r:
                print(
                    f"   {name} loops8 k1-8={[r['acc_loops8'][str(k)] for k in range(1, 9)]}",
                    flush=True,
                )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
