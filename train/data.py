"""TinyStories -> tokens GPT-2 en .bin (uint16), cacheado en train/data/."""
from pathlib import Path

import numpy as np
import tiktoken

DATA_DIR = Path(__file__).parent / "data"


def build(split: str, n_stories: int) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{split}-{n_stories}.bin"
    if path.exists():
        return path
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    eot = enc.eot_token
    chunks = []
    for i, row in enumerate(ds):
        if i >= n_stories:
            break
        chunks.append(np.array(enc.encode_ordinary(row["text"]) + [eot], dtype=np.uint16))
    arr = np.concatenate(chunks)
    arr.tofile(path)
    print(f"{path.name}: {len(arr):,} tokens")
    return path


def load(split: str, n_stories: int) -> np.ndarray:
    return np.memmap(build(split, n_stories), dtype=np.uint16, mode="r")
