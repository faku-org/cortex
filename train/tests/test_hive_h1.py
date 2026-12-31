"""CPU tests for Hive H1: data splits, domain router head, adapters, monolith, resume."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import TINY, TRAIN, TMP, check, make_tiny_ckpt

import torch

from domain_router import (
    DOMAINS,
    DomainHead,
    extract_features,
    load_head,
    save_head,
    train_head,
)
from hive_h1_data import load_domain_data

# --- shared splits -----------------------------------------------------------------------------
full = load_domain_data(fraction=1.0)
check(set(full) == {"math", "biology"}, "two domains: math and biology")
check(
    len(full["math"]["test_examples"]) == 174
    and len(full["biology"]["test_examples"]) == 86,
    "math test has 24 theory + 150 arithmetic; biology test has 86",
)
check(
    len(full["math"]["train_pools"]) == 2
    and full["math"]["train_pools"][0][0] == "theory"
    and len(full["math"]["train_pools"][0][1]) == 96
    and len(full["math"]["train_pools"][1][1]) == 1000,
    "math train pools: 96 theory + 1000 arithmetic",
)
check(
    len(full["biology"]["train_pools"]) == 1
    and len(full["biology"]["train_pools"][0][1]) == 344,
    "biology train pool: 344 exact answer examples",
)
limited = load_domain_data(fraction=1.0, theory_train_limit=24)
check(
    len(limited["math"]["train_pools"][0][1]) == 24
    and len(limited["math"]["train_theory_examples"]) == 24
    and len(limited["math"]["val_parts"]["theory"]) == 24
    and len(limited["math"]["test_parts"]["theory"]) == 24,
    "theory_train_limit 24 slices only train theory",
)
frac = load_domain_data(fraction=0.01, seed=0)
check(
    len(frac["math"]["train_pools"][0][1]) == 1
    and len(frac["math"]["train_pools"][1][1]) == 10
    and len(frac["biology"]["train_pools"][0][1]) == 3,
    "fraction 0.01 takes at least one example per pool",
)
check(
    all(
        s.action == "answer" and s.action_pos < len(s.ids)
        for s in full["biology"]["train_pools"][0][1][:5]
    ),
    "biology samples use the answer action at a valid position",
)

# --- domain router head on tiny model ----------------------------------------------------------
torch.manual_seed(0)
from model import GPT

tiny_ckpt = make_tiny_ckpt("tiny-h1-base")
model = GPT(TINY).eval()
prompts = [
    "pregunta de matematica",
    "pregunta de biologia",
    "otra de matematicas",
    "otra de biologia",
]
feats = extract_features(model, prompts, "cpu", batch_size=2)
check(feats.shape == (4, TINY["n_embd"]), f"features shape {tuple(feats.shape)}")
head = DomainHead(TINY["n_embd"], len(DOMAINS))
logits = head(feats)
check(logits.shape == (4, 2), "head returns two domain logits")

g = torch.Generator().manual_seed(0)
xf = torch.randn(40, TINY["n_embd"], generator=g)
yf = torch.tensor([0, 1] * 20)
res = train_head(xf, yf, xf, yf, hidden_size=TINY["n_embd"], steps=5, batch=8, seed=0)
check(res["head"](xf).shape == (40, 2), "trained head still returns two logits")
tmp = Path(tempfile.mkdtemp(prefix="cortex-h1-"))
save_head(
    tmp / "head.pt",
    res["head"],
    base=str(tiny_ckpt),
    hidden_size=TINY["n_embd"],
    seed=0,
)
head2, cfg = load_head(tmp / "head.pt", "cpu")
check(cfg["hidden_size"] == TINY["n_embd"], "head config saved")
check(
    torch.allclose(res["head"](xf), head2(xf)),
    "loaded head reproduces logits",
)

# Three-class gate head: math, biology, other.
yf3 = torch.tensor([0, 1, 2, 1, 2, 0] * 7)[:40]
head3 = DomainHead(TINY["n_embd"], 3)
check(head3(feats).shape == (4, 3), "three-class head returns three logits")
res3 = train_head(
    xf,
    yf3,
    xf,
    yf3,
    hidden_size=TINY["n_embd"],
    steps=5,
    batch=12,
    seed=0,
    n_domains=3,
)
check(res3["head"](xf).shape == (40, 3), "trained gate returns three logits")
save_head(
    tmp / "head3.pt",
    res3["head"],
    base=str(tiny_ckpt),
    hidden_size=TINY["n_embd"],
    n_domains=3,
    seed=0,
)
head3_loaded, cfg3 = load_head(tmp / "head3.pt", "cpu")
check(cfg3["n_domains"] == 3, "three-class head config saved")
check(cfg3["domains"] == ["math", "biology", "other"], "gate domains saved")
check(
    torch.allclose(res3["head"](xf), head3_loaded(xf)),
    "loaded three-class head reproduces logits",
)
val3_path = tmp / "domain_val3.jsonl"
rows3 = [
    {"prompt": "cuanto es dos mas dos", "domain": "math"},
    {"prompt": "que organulo produce ATP", "domain": "biology"},
    {"prompt": "Mike juega al ping pong", "domain": "other"},
    {"prompt": "cuanto es tres mas tres", "domain": "math"},
    {"prompt": "que organo bombea sangre", "domain": "biology"},
    {"prompt": "Un adulto camina 3 km", "domain": "other"},
] * 3
val3_path.write_text("\n".join(json.dumps(r) for r in rows3) + "\n", encoding="utf-8")
cal3_out = tmp / "router_calibration3.json"
r = subprocess.run(
    [
        sys.executable,
        str(TRAIN / "calibrate.py"),
        "--domain-head",
        str(tmp / "head3.pt"),
        "--val",
        str(val3_path),
        "--out",
        str(cal3_out),
        "--device",
        "cpu",
    ],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    timeout=120,
)
if r.returncode != 0:
    print(r.stdout[-1000:])
    print(r.stderr[-1000:])
check(r.returncode == 0, "calibrate.py handles three-class gate")
cal3 = json.loads(cal3_out.read_text(encoding="utf-8"))
check(cal3["n"] == len(rows3), "three-class calibration n matches")

from hive_h1_eval import _route_names  # noqa: E402

check(
    _route_names([0, 1, 2], 3) == ["math", "biology", "base"],
    "three-class route names map other to base",
)
check(
    _route_names([0, 1], 2) == ["math", "biology"],
    "two-class route names keep binary compatibility",
)

# --- Router action path uses frozen base; answer generation uses active model ------------------
from actions import ACTION_TOKENS, SPECIAL_IDS  # noqa: E402
from runtime import Router  # noqa: E402
from sft_format import encode  # noqa: E402

torch.manual_seed(1)
base_r = GPT(TINY).eval()
torch.manual_seed(2)
adapt_r = GPT(TINY).eval()
rt_base = Router(base_r, graph=[], device="cpu", grammar=False)
rt_split = Router(adapt_r, graph=[], device="cpu", grammar=False, action_model=base_r)
p_test = "cuanto es dos mas dos"
act_b, probs_b, ids_b = rt_base.route(p_test)
act_s, probs_s, ids_s = rt_split.route(p_test)
check(act_b == act_s and ids_b == ids_s, "action choice uses frozen base model")
check(
    all(abs(probs_b[k] - probs_s[k]) < 1e-6 for k in probs_b),
    "route probabilities match frozen base model",
)
ids_call = ids_b + [SPECIAL_IDS[ACTION_TOKENS["execute"]]]
txt_exec_base = rt_base._call_text(ids_call, "execute", 2, p_test, [])
txt_exec_split = rt_split._call_text(ids_call, "execute", 2, p_test, [])
check(
    txt_exec_split == txt_exec_base,
    "non-answer call text uses frozen base model",
)
ids_ans = ids_b + [SPECIAL_IDS[ACTION_TOKENS["answer"]]]
rt_adapt = Router(adapt_r, graph=[], device="cpu", grammar=False)
txt_ans_adapt = rt_adapt._call_text(ids_ans, "answer", 2, p_test, [])
txt_ans_split = rt_split._call_text(ids_ans, "answer", 2, p_test, [])
check(txt_ans_split == txt_ans_adapt, "answer call text uses active adapter model")

# calibrate.py --domain-head CLI
val_path = tmp / "domain_val.jsonl"
rows = [
    {"prompt": "cuanto es dos mas dos", "domain": "math"},
    {"prompt": "que organulo produce ATP", "domain": "biology"},
    {"prompt": "cuanto es tres mas tres", "domain": "math"},
    {"prompt": "que organo bombea sangre", "domain": "biology"},
] * 5
val_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
cal_out = tmp / "router_calibration.json"
r = subprocess.run(
    [
        sys.executable,
        str(TRAIN / "calibrate.py"),
        "--domain-head",
        str(tmp / "head.pt"),
        "--val",
        str(val_path),
        "--out",
        str(cal_out),
        "--device",
        "cpu",
    ],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    timeout=120,
)
if r.returncode != 0:
    print(r.stdout[-1000:])
    print(r.stderr[-1000:])
check(r.returncode == 0, "calibrate.py --domain-head exits 0")
cal = json.loads(cal_out.read_text(encoding="utf-8"))
check(0.05 <= cal["temperature"] <= 20, "domain calibration temperature in range")
check(cal["n"] == len(rows), "domain calibration n matches val rows")

# --- modular adapter training + resume ---------------------------------------------------------
env = dict(os.environ, PYTHONPATH=str(TRAIN))
base_args = [
    sys.executable,
    str(TRAIN / "hive_h1_train.py"),
    "--arm",
    "modular",
    "--domain",
    "biology",
    "--init",
    str(tiny_ckpt),
    "--run-id",
    "h1-mod-test",
    "--fraction",
    "0.02",
    "--max-steps",
    "2",
    "--batch-size",
    "2",
    "--grad-accum",
    "1",
    "--max-len",
    "64",
    "--eval-interval",
    "1",
    "--ckpt-interval",
    "1",
    "--lora-rank",
    "4",
    "--lora-alpha",
    "8",
    "--device",
    "cpu",
    "--seed",
    "0",
]
r = subprocess.run(
    base_args, cwd=TRAIN, env=env, capture_output=True, text=True, timeout=300
)
if r.returncode != 0:
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
check(r.returncode == 0, "hive_h1_train.py modular runs 2 CPU steps")
mod_dir = TMP / "runs" / "h1-mod-test"
check(
    (mod_dir / "adapter.pt").is_file()
    and (mod_dir / "adapter-last.pt").is_file()
    and (mod_dir / "ckpt" / "last.pt").is_file(),
    "modular trainer saves adapter and last checkpoint",
)
metrics = [
    json.loads(l)
    for l in (mod_dir / "metrics.jsonl").read_text().splitlines()
    if l.strip()
]
check(any(m["split"] == "val" for m in metrics), "modular trainer logs val")
check(max(m["step"] for m in metrics) == 2, "modular metrics stop at step 2")

r = subprocess.run(
    [
        sys.executable,
        str(TRAIN / "hive_h1_train.py"),
        "--resume",
        "--run-id",
        "h1-mod-test",
        "--max-steps",
        "4",
        "--device",
        "cpu",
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
check(r.returncode == 0, "modular trainer resumes to step 4")
metrics = [
    json.loads(l)
    for l in (mod_dir / "metrics.jsonl").read_text().splitlines()
    if l.strip()
]
train_steps = sorted({m["step"] for m in metrics if m["split"] == "train"})
check(train_steps == [1, 2, 3, 4], f"resume continues without gaps: {train_steps}")
summary = json.loads((mod_dir / "summary.json").read_text())
check(
    summary["steps"] == 4 and summary["tokens_seen"] == 4 * 2 * 64,
    "resume summary counts tokens",
)

# --- monolithic full fine-tune on tiny model ----------------------------------------------------
mono_args = [
    sys.executable,
    str(TRAIN / "hive_h1_train.py"),
    "--arm",
    "monolithic",
    "--domain",
    "union",
    "--init",
    str(tiny_ckpt),
    "--run-id",
    "h1-mono-test",
    "--fraction",
    "0.02",
    "--max-steps",
    "2",
    "--batch-size",
    "2",
    "--grad-accum",
    "1",
    "--max-len",
    "64",
    "--eval-interval",
    "1",
    "--ckpt-interval",
    "1",
    "--lr",
    "5e-5",
    "--device",
    "cpu",
    "--seed",
    "0",
]
r = subprocess.run(
    mono_args, cwd=TRAIN, env=env, capture_output=True, text=True, timeout=300
)
if r.returncode != 0:
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
check(r.returncode == 0, "hive_h1_train.py monolithic runs 2 CPU steps")
mono_dir = TMP / "runs" / "h1-mono-test"
check(
    (mono_dir / "ckpt" / "best.pt").is_file()
    and (mono_dir / "ckpt" / "last.pt").is_file(),
    "monolithic trainer saves best and last checkpoints",
)
ck = torch.load(mono_dir / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
check("model" in ck and "config" in ck, "monolithic best.pt matches load_model format")

# --- configs and helpers ------------------------------------------------------------------------
cfg_dir = TRAIN / "configs" / "hive-h1"
for name in (
    "modular-math.json",
    "modular-biology.json",
    "monolithic.json",
    "router.json",
    "router-gate.json",
    "experiment.json",
):
    check((cfg_dir / name).is_file(), f"config exists: {name}")
    json.loads((cfg_dir / name).read_text(encoding="utf-8"))
exp = json.loads((cfg_dir / "experiment.json").read_text(encoding="utf-8"))
check(exp["seeds"] == [0, 1, 2], "experiment seeds are [0, 1, 2]")
check(
    exp["tokens_per_step"] * exp["steps_per_adapter"] * 2 == exp["tokens_per_arm"],
    "modular token budget matches two adapters",
)
from hive_h1_eval import _stat, _subset

check(_stat([1.0, 2.0, 3.0])["median_ms"] == 2.0, "_stat median")
check(
    [r["id"] for r in _subset([{"id": "a"}, {"id": "b"}], ["b"])] == ["b"],
    "_subset filters",
)

print("PASS test_hive_h1")
