"""CPU tests: fast Hive trainer matches the legacy path within tolerance."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from common import TINY, TRAIN, TMP, check, make_tiny_ckpt

import torch

from adapter import add_lora, apply_adapter, save_adapter
from hive_fast import merged_microbatch_loss, pack_sample, static_pad_len
from hive_h1_train import collate_fixed
from model import GPT
from selective_wte import (
    apply_wte_payload,
    assert_unselected_unchanged,
    attach_selective_rows,
    wte_payload,
)
from sft import weighted_loss
from sft_format import Sample


def _sample(ids, mask_from):
    mask = [0] * mask_from + [1] * (len(ids) - mask_from)
    return Sample(ids=ids, mask=mask, action_pos=mask_from, action="answer")


def _trainable(model, all_params=False):
    if all_params:
        return [(n, p) for n, p in model.named_parameters()]
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _copy_trainable(dst, src, all_params=False):
    for (_, p_dst), (_, p_src) in zip(_trainable(dst, all_params), _trainable(src, all_params)):
        p_dst.data.copy_(p_src.data)
    if hasattr(src, "selective_rows"):
        dst.selective_rows.rows.data.copy_(src.selective_rows.rows.data)


def _legacy_accum(model, batches, max_len=32):
    total = 0.0
    for batch in batches:
        xb, yb, wb = collate_fixed(batch, max_len, 2.0, "cpu", 1.0)
        loss = weighted_loss(model(xb)[0], yb, wb) / len(batches)
        loss.backward()
        total += float(loss.detach())
    return total


def _fast_accum(model, batches, max_len=32):
    packed = [[pack_sample(s, max_len, 2.0, 1.0) for s in batch] for batch in batches]
    flat = [row for batch in packed for row in batch]
    pad_to = static_pad_len(flat, max_len)
    loss, _, _ = merged_microbatch_loss(model, packed, pad_to, "cpu")
    loss.backward()
    return float(loss.detach())


def _assert_grads(left, right, label, all_params=False, atol=3e-4):
    for (n1, p1), (n2, p2) in zip(_trainable(left, all_params), _trainable(right, all_params)):
        check(n1 == n2, f"{label} param names align: {n1}")
        if p1.grad is None and p2.grad is None:
            continue
        check(p1.grad is not None and p2.grad is not None, f"{label} both grads for {n1}")
        check(
            torch.allclose(p1.grad, p2.grad, atol=atol, rtol=atol),
            f"{label} grad matches for {n1}",
        )


torch.manual_seed(0)
base = GPT(TINY).train()
row_ids = [3, 11, 42, 12843]
samples = [
    _sample([1, 5, 9, 3, 11, 7], 3),
    _sample([2, 8, 4, 42, 6], 2),
    _sample([10, 12, 13, 3, 9, 8, 7], 4),
    _sample([4, 4, 4, 11, 5], 3),
]
batches = [samples[:2], samples[2:]]

legacy = copy.deepcopy(base)
add_lora(legacy, rank=4, alpha=8)
attach_selective_rows(legacy, row_ids, efficient=False)
fast = copy.deepcopy(base)
add_lora(fast, rank=4, alpha=8)
attach_selective_rows(fast, row_ids, efficient=True)
_copy_trainable(fast, legacy)
x = torch.tensor([[1, 5, 9, 3, 11, 7, 0, 0], [2, 8, 4, 42, 6, 0, 0, 0]])
with torch.no_grad():
    check(
        torch.allclose(legacy(x)[0], fast(x)[0], atol=1e-5, rtol=1e-5),
        "efficient selective logits match compose",
    )

legacy.train()
fast.train()
legacy.zero_grad(set_to_none=True)
fast.zero_grad(set_to_none=True)
loss_legacy = _legacy_accum(legacy, batches)
loss_fast = _fast_accum(fast, batches)
check(
    abs(loss_legacy - loss_fast) < 1e-5,
    f"selective merged loss matches legacy ({loss_legacy:.6f} vs {loss_fast:.6f})",
)
_assert_grads(legacy, fast, "selective")

frozen = fast.wte.weight.detach().clone()
opt = torch.optim.AdamW(
    [p for p in fast.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1
)
opt.step()
assert_unselected_unchanged(fast.wte.weight.detach(), frozen, row_ids)
check(True, "fast selective step leaves unselected rows bit-identical")

lora_l = copy.deepcopy(base)
lora_f = copy.deepcopy(base)
add_lora(lora_l, rank=4, alpha=8)
add_lora(lora_f, rank=4, alpha=8)
_copy_trainable(lora_f, lora_l)
lora_l.train()
lora_f.train()
lora_l.zero_grad(set_to_none=True)
lora_f.zero_grad(set_to_none=True)
check(
    abs(_legacy_accum(lora_l, batches) - _fast_accum(lora_f, batches)) < 1e-5,
    "LoRA merged loss matches legacy",
)
_assert_grads(lora_l, lora_f, "lora")

mono_l = copy.deepcopy(base).train()
mono_f = copy.deepcopy(base).train()
for p in list(mono_l.parameters()) + list(mono_f.parameters()):
    p.requires_grad_(True)
mono_l.zero_grad(set_to_none=True)
mono_f.zero_grad(set_to_none=True)
check(
    abs(_legacy_accum(mono_l, batches) - _fast_accum(mono_f, batches)) < 1e-5,
    "monolithic merged loss matches legacy",
)
_assert_grads(mono_l, mono_f, "mono", all_params=True)

tmp = Path(TMP) / "fast-adapter.pt"
save_adapter(fast, tmp, {"domain": "math"})
ck = torch.load(tmp, map_location="cpu", weights_only=False)
check(ck["wte"]["mode"] == "selective", "fast path still saves selective rows")
fresh = copy.deepcopy(base).eval()
apply_adapter(fresh, ck).eval()
fast.eval()
with torch.no_grad():
    check(
        torch.allclose(fresh(x)[0], fast(x)[0], atol=1e-5),
        "loaded fast adapter reproduces logits",
    )
payload = wte_payload(fast)
clone = copy.deepcopy(base)
apply_wte_payload(clone, payload)
check(
    torch.equal(clone.wte.weight[row_ids], fast.selective_rows.rows.detach()),
    "apply_wte_payload writes trained rows from the fast path",
)

tiny_ckpt = make_tiny_ckpt("tiny-fast-base")
env = dict(os.environ, PYTHONPATH=str(TRAIN))
run_id = "h1-fast-resume"
args = [
    sys.executable,
    str(TRAIN / "hive_h1_train.py"),
    "--arm",
    "modular",
    "--domain",
    "biology",
    "--init",
    str(tiny_ckpt),
    "--run-id",
    run_id,
    "--fraction",
    "0.02",
    "--max-steps",
    "2",
    "--batch-size",
    "2",
    "--grad-accum",
    "2",
    "--max-len",
    "64",
    "--eval-interval",
    "2",
    "--ckpt-interval",
    "2",
    "--lora-rank",
    "4",
    "--lora-alpha",
    "8",
    "--embed-mode",
    "selective",
    "--row-select",
    "bio-targets",
    "--device",
    "cpu",
    "--seed",
    "0",
    "--no-compile",
]
r = subprocess.run(args, cwd=TRAIN, env=env, capture_output=True, text=True, timeout=300)
if r.returncode != 0:
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
check(r.returncode == 0, "fast trainer runs 2 CPU steps")
run_dir = TMP / "runs" / run_id
cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
check(cfg["trainer"]["path"] == "fast", "fast trainer records path")
r = subprocess.run(
    [
        sys.executable,
        str(TRAIN / "hive_h1_train.py"),
        "--resume",
        "--run-id",
        run_id,
        "--max-steps",
        "4",
        "--device",
        "cpu",
        "--no-compile",
    ],
    cwd=TRAIN,
    env=env,
    capture_output=True,
    text=True,
    timeout=300,
)
if r.returncode != 0:
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
check(r.returncode == 0, "fast trainer resumes to step 4")
metrics = [
    json.loads(l)
    for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
train_steps = sorted({m["step"] for m in metrics if m["split"] == "train"})
check(train_steps == [1, 2, 3, 4], f"fast resume continues without gaps: {train_steps}")
check((run_dir / "adapter.pt").is_file(), "fast trainer writes adapter.pt")

print("PASS test_hive_trainer_speed")
