"""Utilidades de tests (CPU, modelo diminuto). Los tests nunca tocan runs/ ni la GPU."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # ningun test usa la GPU
TRAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRAIN))
TMP = Path(tempfile.mkdtemp(prefix="cortex-tests-"))
os.environ["CORTEX_RUNS_DIR"] = str(TMP / "runs")  # antes de importar sft_format

import torch  # noqa: E402

from model import GPT  # noqa: E402

TINY = {"n_layer": 2, "n_head": 4, "n_embd": 128, "block_size": 256, "vocab_size": 50304, "dropout": 0.0}


def make_tiny_ckpt(run="tiny-base", seed=0) -> Path:
    """Checkpoint base en el formato de train.py ({model, opt, step, best_val, config})."""
    torch.manual_seed(seed)
    m = GPT(TINY)
    p = TMP / "runs" / run / "ckpt" / "best.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"model": TINY, "data": {}, "train": {}}
    torch.save({"model": m.state_dict(), "opt": {}, "step": 0, "best_val": 9.9, "config": cfg}, p)
    return p


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")
