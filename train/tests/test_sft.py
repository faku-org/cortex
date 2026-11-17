"""sft.py corre 20 pasos en CPU con un modelo diminuto y el loss baja; el formato SFT es el esperado."""
import json
import random
import subprocess
import sys

from common import TMP, TRAIN, check, make_tiny_ckpt  # common fija el entorno (CPU, runs temporales)

import torch

from actions import ACTION_TOKENS, END_ID, RESULT_ID, SPECIAL_IDS, extend_state
from sft_format import GEN_OUT, build_sample, load_graph, read_jsonl, to_xy

# --- formato -----------------------------------------------------------------------------------
graph = load_graph()
gb = {n["id"]: n for n in graph}
by = {}
for e in read_jsonl(GEN_OUT / "train.jsonl"):
    by.setdefault(e["target_action"], e)
for act, e in by.items():
    s = build_sample(e, gb, graph, random.Random(0))
    check(s.ids[s.action_pos] == SPECIAL_IDS[ACTION_TOKENS[act]], f"{act}: el primer token tras el prompt es la accion")
    check(all(m == 0 for m in s.mask[: s.action_pos]), f"{act}: sin loss sobre el prompt")
    if act in ("search", "execute"):
        r = s.ids.index(RESULT_ID)
        a = s.ids.index(SPECIAL_IDS[ACTION_TOKENS["answer"]], r)
        check(all(m == 0 for m in s.mask[r:a]), f"{act}: sin loss sobre <|result|> R")
        check(s.ids[r - 1] == END_ID and s.mask[r - 1] == 1, f"{act}: la llamada cierra con <|end|> (con loss)")
    x, y, w = to_xy(s, 512, 5.0)
    check(w[s.action_pos - 1] == 5.0 and y[s.action_pos - 1] == s.ids[s.action_pos], f"{act}: peso extra en la posicion de accion")
    check(s.ids[-1] == END_ID, f"{act}: termina en <|end|>")

# --- extension de vocab (modelo con vocab chico) -------------------------------------------------
state = {"wte.weight": torch.randn(50257, 8), "head.weight": torch.randn(50257, 8)}
check(extend_state(state)["wte.weight"].shape[0] >= max(SPECIAL_IDS.values()) + 1, "extend_state agrega filas")

# --- 20 pasos de SFT -----------------------------------------------------------------------------
base = make_tiny_ckpt()
cmd = [sys.executable, "sft.py", "--init", str(base), "--run-id", "tiny-sft", "--device", "cpu", "--max-steps", "20",
       "--batch-size", "8", "--grad-accum", "1", "--lr", "2e-3", "--min-lr", "2e-3", "--warmup-steps", "2",
       "--eval-interval", "10", "--ckpt-interval", "20", "--stories-n", "0", "--mix", "sft=0.7,corpus=0.3",
       "--dtype", "float32"]
r = subprocess.run(cmd, cwd=TRAIN, capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-800:])
check(r.returncode == 0, f"sft.py termina con codigo 0 {r.stderr[-500:] if r.returncode else ''}")
run = TMP / "runs" / "tiny-sft"
lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
tr = [l["loss"] for l in lines if l["split"] == "train"]
check(len(tr) == 20, "20 lineas train en metrics.jsonl")
first, last = sum(tr[:5]) / 5, sum(tr[-5:]) / 5
check(last < first, f"el loss baja: {first:.3f} -> {last:.3f}")
for k in ("run", "step", "t", "split", "loss", "ppl", "lr", "tokens_per_s", "vram_gb"):
    check(all(k in l for l in lines if l["split"] in ("train", "val")), f"contrato train.py: campo {k}")
rt = [l for l in lines if l["split"] == "router"]
check(len(rt) == 2 and all({"acc_action", "ece", "per_action"} <= set(l) for l in rt), "lineas split=router con acc_action/ece/per_action")
check(set(rt[0]["per_action"]) == {"answer", "search", "execute", "abstain"} and "precision" in rt[0]["per_action"]["answer"], "precision/recall por accion")
check((run / "ckpt" / "best.pt").exists() and (run / "ckpt" / "last.pt").exists(), "ckpt best.pt y last.pt")
print("PASS test_sft")
