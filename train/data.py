"""TinyStories -> tokens GPT-2 en .bin (uint16), cacheado en train/data/.

n_stories=None -> dataset completo. Se tokeniza una sola vez; el .bin se escribe
a un .tmp y se renombra al terminar (un corte no deja un cache corrupto).
"""
import os
from pathlib import Path

import numpy as np
import tiktoken

DATA_DIR = Path(__file__).parent / "data"


def build(split: str, n_stories: int | None) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{split}-{'full' if n_stories is None else n_stories}.bin"
    if path.exists():
        return path
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    eot = enc.eot_token
    tmp = path.with_suffix(".bin.tmp")
    total, n, batch = 0, 0, []

    def flush(f):
        nonlocal total, batch
        for ids in enc.encode_ordinary_batch(batch, num_threads=8):
            a = np.array(ids + [eot], dtype=np.uint16)
            a.tofile(f)
            total += len(a)
        batch = []

    with open(tmp, "wb") as f:
        for row in ds:
            if n_stories is not None and n >= n_stories:
                break
            batch.append(row["text"])
            n += 1
            if len(batch) >= 2000:
                flush(f)
                if (n // 2000) % 50 == 0:
                    print(f"  {path.name}: {n:,} stories, {total:,} tokens", flush=True)
        if batch:
            flush(f)
    os.replace(tmp, path)
    print(f"{path.name}: {n:,} stories, {total:,} tokens", flush=True)
    return path


def load(split: str, n_stories: int | None) -> np.ndarray:
    return np.memmap(build(split, n_stories), dtype=np.uint16, mode="r")
