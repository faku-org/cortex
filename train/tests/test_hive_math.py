"""Tests CPU del módulo de Matemática: datos de teoría/execute y trainer LoRA mínimo."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import TINY, TRAIN, TMP, check, make_tiny_ckpt

import torch
from actions import ACTION_TOKENS, END_ID, SPECIAL_IDS, init_special_rows, load_model
from adapter import apply_adapter
from math_data import build_datasets, theory_samples

# --- formato de teoría -------------------------------------------------------------------------
tr, va = theory_samples()
check(len(tr) >= 20 and len(va) >= 10, "hay preguntas de teoría en train y val")
sample = tr[0]
act = SPECIAL_IDS[ACTION_TOKENS["answer"]]
check(sample.ids[sample.action_pos] == act, "la acción de teoría es <|answer|>")
check(
    all(m == 0 for m in sample.mask[: sample.action_pos]), "sin loss sobre la pregunta"
)
check(sample.ids[-1] == END_ID and sample.mask[-1] == 1, "cierra con <|end|> con loss")
check(
    all(m == 1 for m in sample.mask[sample.action_pos :]),
    "loss sobre acción, respuesta y end",
)

# --- dataset mixto con un data-dir temporal ----------------------------------------------------
data_dir = Path(tempfile.mkdtemp(prefix="cortex-math-"))
ex_train = {
    "id": "aritmetica-train-0001",
    "family": "aritmetica",
    "subtype": "easy",
    "split": "train",
    "target_action": "execute",
    "prompt": "¿Cuánto es 2 + 3?",
    "target_text": 'return String(BigInt("2") + BigInt("3"));',
    "verify": {"kind": "script_result", "expected": {"value": "5", "world": None}},
    "entities": [],
}
ex_val = {
    **ex_train,
    "id": "aritmetica-val-0001",
    "split": "val",
    "prompt": "¿Cuánto es 4 + 5?",
    "target_text": 'return String(BigInt("4") + BigInt("5"));',
    "verify": {"kind": "script_result", "expected": {"value": "9", "world": None}},
}
(data_dir / "train.jsonl").write_text(json.dumps(ex_train) + "\n", encoding="utf-8")
(data_dir / "val.jsonl").write_text(json.dumps(ex_val) + "\n", encoding="utf-8")
ds = build_datasets(data_dir)
check(
    len(ds["train"]["theory"]) > 0 and len(ds["train"]["arithmetic"]) == 1,
    "build_datasets mezcla teoría y aritmética",
)
ar = ds["train"]["arithmetic"][0]
check(
    ar.ids[ar.action_pos] == SPECIAL_IDS[ACTION_TOKENS["execute"]],
    "aritmética usa la acción execute",
)
check(
    ar.mask[: ar.action_pos] == [0] * ar.action_pos,
    "sin loss sobre el prompt de aritmética",
)

# --- trainer LoRA en CPU con modelo diminuto ---------------------------------------------------
ckpt = make_tiny_ckpt("tiny-base-hive")
out_root = TMP / "runs"
env = dict(os.environ, CORTEX_RUNS_DIR=str(out_root))
r = subprocess.run(
    [
        sys.executable,
        str(TRAIN / "hive_math.py"),
        "--init",
        str(ckpt),
        "--run-id",
        "math-test",
        "--data-dir",
        str(data_dir),
        "--max-steps",
        "2",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--eval-interval",
        "2",
        "--rank",
        "4",
        "--alpha",
        "8",
        "--device",
        "cpu",
        "--seed",
        "0",
    ],
    cwd=TRAIN,
    env=env,
    capture_output=True,
    text=True,
    timeout=300,
)
if r.returncode != 0:
    print(r.stdout[-2000:])
    print(r.stderr[-2000:])
check(r.returncode == 0, "hive_math.py corre 2 pasos en CPU")
run_dir = out_root / "math-test"
check(
    (run_dir / "adapter.pt").is_file() and (run_dir / "adapter-last.pt").is_file(),
    "guarda adapter best y last",
)
metrics = [
    json.loads(l)
    for l in (run_dir / "metrics.jsonl").read_text().splitlines()
    if l.strip()
]
check(any(m["split"] == "val" for m in metrics), "loguea validación")
ck = torch.load(run_dir / "adapter.pt", map_location="cpu", weights_only=False)
check(
    ck["config"]["domain"] == "matematica" and ck["config"]["rank"] == 4,
    "el adapter guarda dominio y rank",
)
check(
    len(ck["adapter"]) > 0
    and all(k.endswith(("lora_A", "lora_B")) for k in ck["adapter"]),
    "solo matrices LoRA",
)

base, _, _ = load_model(ckpt, "cpu")
init_special_rows(base)
apply_adapter(base, ck)
base.eval()
x = torch.tensor([[0, 1, 2, 3]])
with torch.no_grad():
    out = base(x)[0]
check(
    torch.isfinite(out).all().item(),
    "aplicar el adapter sobre la base da logits finitos",
)

print("PASS test_hive_math")
