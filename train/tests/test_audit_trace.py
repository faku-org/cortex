"""Audit trace schema, logit lens, pretty printer, and greedy identity on a tiny model."""

from common import check, make_tiny_ckpt

import json
from pathlib import Path

import torch

from actions import load_model
from audit_trace import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    build_lens_positions,
    logit_lens_dump,
    pretty_print,
    read_jsonl,
    validate_jsonl,
    validate_record,
    write_jsonl,
)
from runtime import Router
from sft_format import encode

ckpt = make_tiny_ckpt("tiny-audit")
model, _, _ = load_model(ckpt, "cpu")
model.eval()

prompt = "Cuanto es la regla de prueba aplicada a 7?"
ids = encode(prompt)

# --- schema helpers ---------------------------------------------------------------------------
from audit_trace import empty_record

rec = empty_record("q1", prompt, seed=0)
check(validate_record(rec) == [], "empty P1 record is schema-valid")
bad = dict(rec)
del bad["router"]
check("missing router" in validate_record(bad), "validator catches a missing field")

out_path = Path(ckpt).parent.parent / "trace.jsonl"
write_jsonl(out_path, [rec])
loaded = read_jsonl(out_path)
check(loaded[0]["schema"] == SCHEMA_NAME and loaded[0]["schema_version"] == SCHEMA_VERSION, "JSONL roundtrip keeps schema")
check(validate_jsonl(out_path)["n_valid"] == 1, "JSONL validator accepts the written file")
text = pretty_print(rec)
check("prompt:" in text and "interpretation: placeholder" in text, "pretty printer shows prompt and placeholder interpretation")

# --- logit lens -------------------------------------------------------------------------------
positions = [{"name": "first_action", "index": len(ids) - 1, "token_id": None}]
lens = logit_lens_dump(model, ids, positions, top_k=5)
check(lens["kind"] == "logit_lens", "lens kind is logit_lens")
check("J-lens" in lens["j_lens"] and "not implemented" in lens["j_lens"], "J-lens is documented as not implemented")
check(lens["n_layer"] == 2 and len(lens["positions"][0]["layers"]) == 2, "lens dumps every layer")
with torch.no_grad():
    final = model(torch.tensor([ids]))[0][0, -1].float()
want = int(final[:50257].argmax()) if final.numel() > 50257 else int(final.argmax())
# last-layer top-1 uses the real vocab slice
got = lens["positions"][0]["layers"][-1]["top"][0]["id"]
# Compare against ln_f + head on the same residual path: last layer top-1 must match model.forward
ref = int(final.argmax())
check(got == ref or got == want, "last-layer lens top-1 matches the model next-token argmax")

full_ids = ids + [100, 101]
pos2 = build_lens_positions(full_ids, len(ids), [101], max_answer=16)
check(pos2[0]["name"] == "first_action" and pos2[0]["index"] == len(ids) - 1, "first action position is the last prompt token")
check(any(p["name"].startswith("answer_") for p in pos2), "answer positions are included")

# --- runtime identity -------------------------------------------------------------------------
plain = Router(model, graph=[], device="cpu", grammar=False, kv_cache=True)
traced = Router(
    model,
    graph=[],
    device="cpu",
    grammar=False,
    kv_cache=True,
    audit_trace=True,
    audit_lens=True,
    audit_seed=0,
    audit_base_ckpt=str(ckpt),
    audit_query_id="tiny-1",
)
out_a = plain.run(prompt)
out_b = traced.run(prompt)
check(plain.last_trace is None, "tracing stays off by default")
check(out_a["raw"] == out_b["raw"] and out_a["action"] == out_b["action"], "audit path keeps greedy action and raw output")
check(traced.last_trace is not None, "audit path stores last_trace")
errs = validate_record(traced.last_trace)
check(errs == [], f"runtime trace is schema-valid: {errs}")
check(traced.last_trace["interpretation"]["status"] == "placeholder", "interpretation is a placeholder")
check(traced.last_trace["router"]["chosen_action"] == out_b["action"], "trace records the chosen action")
check(traced.last_trace["router"]["reason"]["kind"] == "learned_score", "default router reason is learned_score")
check(isinstance(traced.last_trace["generation"]["tokens"], list), "generated tokens are listed")
if traced.last_trace["generation"]["tokens"]:
    tok = traced.last_trace["generation"]["tokens"][0]
    check("p" in tok and "entropy" in tok, "each generated token stores probability and entropy")
check(traced.last_trace["lens"]["n_layer"] == 2, "optional lens dump includes every tiny layer")
check(traced.last_trace["checkpoints"]["base"]["sha256"], "base checkpoint hash is stored")
check("total" in traced.last_trace["latency_ms"], "latency per stage includes total")

print("audit trace tests ok")
