"""sft.py corre 20 pasos en CPU con un modelo diminuto y el loss baja; el formato SFT es el esperado."""

import json
import random
import subprocess
import sys

from common import (
    TMP,
    TRAIN,
    check,
    make_tiny_ckpt,
)  # common fija el entorno (CPU, runs temporales)

import torch

from actions import ACTION_TOKENS, END_ID, RESULT_ID, SPECIAL_IDS, extend_state
from sft_format import (
    ANSWER_SEP,
    GEN_OUT,
    build_answer_only_sample,
    build_sample,
    encode,
    expected_answer,
    fact_value,
    load_graph,
    read_jsonl,
    to_no_tools,
    to_xy,
)

# --- formato -----------------------------------------------------------------------------------
graph = load_graph()
gb = {n["id"]: n for n in graph}
by = {}
for e in read_jsonl(GEN_OUT / "train.jsonl"):
    by.setdefault(e["target_action"], e)
for act, e in by.items():
    s = build_sample(e, gb, graph, random.Random(0))
    check(
        s.ids[s.action_pos] == SPECIAL_IDS[ACTION_TOKENS[act]],
        f"{act}: el primer token tras el prompt es la accion",
    )
    check(
        all(m == 0 for m in s.mask[: s.action_pos]), f"{act}: sin loss sobre el prompt"
    )
    if act in ("search", "execute"):
        r = s.ids.index(RESULT_ID)
        a = s.ids.index(SPECIAL_IDS[ACTION_TOKENS["answer"]], r)
        check(all(m == 0 for m in s.mask[r:a]), f"{act}: sin loss sobre <|result|> R")
        check(
            s.ids[r - 1] == END_ID and s.mask[r - 1] == 1,
            f"{act}: la llamada cierra con <|end|> (con loss)",
        )
    x, y, w = to_xy(s, 512, 5.0)
    check(
        w[s.action_pos - 1] == 5.0 and y[s.action_pos - 1] == s.ids[s.action_pos],
        f"{act}: peso extra en la posicion de accion",
    )
    check(s.ids[-1] == END_ID, f"{act}: termina en <|end|>")

# --- formato answer_only (linea base) ------------------------------------------------------------
check(
    all(fact_value(n) for n in graph),
    "fact_value recupera el valor de todos los enunciados del grafo",
)
train_ex = read_jsonl(GEN_OUT / "train.jsonl")
ao = {}
for e in train_ex:
    ao.setdefault((e["family"], e["subtype"]), e)
for key, e in ao.items():
    smp = build_answer_only_sample(e, gb)
    if e["target_action"] == "abstain":
        check(smp is None, f"{key}: sin respuesta -> fuera del SFT answer_only")
        continue
    ans = expected_answer(e, gb)
    n = len(encode(e["prompt"] + ANSWER_SEP))
    check(
        not any(i in SPECIAL_IDS.values() for i in smp.ids[:-1])
        and smp.ids[-1] == END_ID,
        f"{key}: sin tokens de accion, cierra con <|end|>",
    )
    check(
        all(m == 0 for m in smp.mask[:n])
        and all(m == 1 for m in smp.mask[n:])
        and smp.ids[n:-1] == encode(ans),
        f"{key}: loss solo sobre la respuesta",
    )
held = next(e for e in train_ex if e["subtype"] == "held_out")
check(
    expected_answer(held, gb)
    == fact_value(gb[held["verify"]["expected"]["node"]])
    != held["target_text"],
    "held_out: el target es el valor del hecho, no la consulta",
)

# --- ablacion answer_abstain: transformacion no-tools ---------------------------------------------
nt = to_no_tools(held, gb)
check(
    nt["target_action"] == "answer" and nt["target_text"] == expected_answer(held, gb),
    "no-tools: held_out pasa a answer con el valor",
)
check(
    nt["verify"] == {"kind": "answer_exact", "expected": expected_answer(held, gb)},
    "no-tools: verify answer_exact",
)
ab = next(e for e in train_ex if e["target_action"] == "abstain")
check(to_no_tools(ab, gb) is ab, "no-tools: abstain queda igual")

# --- extension de vocab (modelo con vocab chico) -------------------------------------------------
state = {"wte.weight": torch.randn(50257, 8), "head.weight": torch.randn(50257, 8)}
check(
    extend_state(state)["wte.weight"].shape[0] >= max(SPECIAL_IDS.values()) + 1,
    "extend_state agrega filas",
)

# --- 20 pasos de SFT -----------------------------------------------------------------------------
base = make_tiny_ckpt()
cmd = [
    sys.executable,
    "sft.py",
    "--init",
    str(base),
    "--run-id",
    "tiny-sft",
    "--device",
    "cpu",
    "--max-steps",
    "20",
    "--batch-size",
    "8",
    "--grad-accum",
    "1",
    "--lr",
    "2e-3",
    "--min-lr",
    "2e-3",
    "--warmup-steps",
    "2",
    "--eval-interval",
    "10",
    "--ckpt-interval",
    "20",
    "--stories-n",
    "0",
    "--mix",
    "sft=0.7,corpus=0.3",
    "--dtype",
    "float32",
]
r = subprocess.run(cmd, cwd=TRAIN, capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-800:])
check(
    r.returncode == 0,
    f"sft.py termina con codigo 0 {r.stderr[-500:] if r.returncode else ''}",
)
run = TMP / "runs" / "tiny-sft"
lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
tr = [l["loss"] for l in lines if l["split"] == "train"]
check(len(tr) == 20, "20 lineas train en metrics.jsonl")
first, last = sum(tr[:5]) / 5, sum(tr[-5:]) / 5
check(last < first, f"el loss baja: {first:.3f} -> {last:.3f}")
for k in ("run", "step", "t", "split", "loss", "ppl", "lr", "tokens_per_s", "vram_gb"):
    check(
        all(k in l for l in lines if l["split"] in ("train", "val")),
        f"contrato train.py: campo {k}",
    )
rt = [l for l in lines if l["split"] == "router"]
check(
    len(rt) == 2 and all({"acc_action", "ece", "per_action"} <= set(l) for l in rt),
    "lineas split=router con acc_action/ece/per_action",
)
check(
    set(rt[0]["per_action"]) == {"answer", "search", "execute", "abstain"}
    and "precision" in rt[0]["per_action"]["answer"],
    "precision/recall por accion",
)
check(
    (run / "ckpt" / "best.pt").exists() and (run / "ckpt" / "last.pt").exists(),
    "ckpt best.pt y last.pt",
)

# --- 20 pasos de SFT answer_only ------------------------------------------------------------------
i = cmd.index("--run-id")
r = subprocess.run(
    cmd[: i + 1] + ["tiny-sft-ao", "--mode", "answer_only"] + cmd[i + 2 :],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    encoding="utf-8",
)
print(r.stdout[-600:])
check(
    r.returncode == 0,
    f"sft.py --mode answer_only codigo 0 {r.stderr[-500:] if r.returncode else ''}",
)
run = TMP / "runs" / "tiny-sft-ao"
lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
tr = [l["loss"] for l in lines if l["split"] == "train"]
check(
    len(tr) == 20 and sum(tr[-5:]) < sum(tr[:5]),
    f"answer_only: 20 pasos y el loss baja: {sum(tr[:5]) / 5:.3f} -> {sum(tr[-5:]) / 5:.3f}",
)
check(
    not any(l["split"] == "router" for l in lines)
    and sum(l["split"] == "val" for l in lines) == 2,
    "answer_only: lineas val si, router no",
)
cfg = json.loads((run / "config.json").read_text())
check(
    cfg["sft"]["mode"] == "answer_only"
    and cfg["sft"]["n_corpus"] > len(read_jsonl(GEN_OUT / "corpus.jsonl")),
    "config.json: mode y corpus ampliado con los held_out",
)
check(
    cfg["sft"]["n_train"] == sum(e["target_action"] != "abstain" for e in train_ex),
    "answer_only: solo ejemplos con respuesta",
)
check((run / "ckpt" / "best.pt").exists(), "answer_only: ckpt best.pt")

# --- 20 pasos de SFT answer_abstain (ablacion) ----------------------------------------------------
r = subprocess.run(
    cmd[: i + 1] + ["tiny-sft-aa", "--mode", "answer_abstain"] + cmd[i + 2 :],
    cwd=TRAIN,
    capture_output=True,
    text=True,
    encoding="utf-8",
)
print(r.stdout[-600:])
check(
    r.returncode == 0,
    f"sft.py --mode answer_abstain codigo 0 {r.stderr[-500:] if r.returncode else ''}",
)
run = TMP / "runs" / "tiny-sft-aa"
lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
tr = [l["loss"] for l in lines if l["split"] == "train"]
rt = [l for l in lines if l["split"] == "router"]
check(
    len(tr) == 20 and sum(tr[-5:]) < sum(tr[:5]),
    f"answer_abstain: 20 pasos y el loss baja: {sum(tr[:5]) / 5:.3f} -> {sum(tr[-5:]) / 5:.3f}",
)
check(
    len(rt) == 2
    and set(rt[0]["per_action"]) == {"answer", "search", "execute", "abstain"},
    "answer_abstain: lineas router con las 4 acciones",
)
cfg = json.loads((run / "config.json").read_text())
check(
    cfg["sft"]["mode"] == "answer_abstain" and cfg["sft"]["n_train"] == len(train_ex),
    "answer_abstain: mismo dataset completo",
)
check(
    cfg["sft"]["n_corpus"] > len(read_jsonl(GEN_OUT / "corpus.jsonl")),
    "answer_abstain: corpus ampliado con los held_out",
)
print("PASS test_sft")
