"""Versioned per-query Hive audit traces and optional logit-lens dumps.

Schema name: hive.audit.trace
Schema version: 1

One JSON object per query, one object per line. Tracing is off unless a caller
sets it. The dump is a passive readout: it must not change greedy tokens.

Logit lens here projects each layer residual through the final norm and the
tied head. A Jacobian lens (J-lens, Anthropic 2026) is a later refinement and
is not implemented in this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from actions import ACTIONS, EOT, MIN_VOCAB, SPECIAL_IDS
from sft_format import decode

SPECIAL_NAMES = {i: tok for tok, i in SPECIAL_IDS.items()} | {EOT: "<|endoftext|>"}

SCHEMA_NAME = "hive.audit.trace"
SCHEMA_VERSION = 1
J_LENS_NOTE = (
    "J-lens (Jacobian lens, Anthropic 2026) is a later refinement and is not "
    "implemented here. This dump is a logit lens: each layer residual is "
    "projected through the final norm and the tied head."
)
REQUIRED_KEYS = (
    "schema",
    "schema_version",
    "query_id",
    "seed",
    "input",
    "interpretation",
    "router",
    "module",
    "generation",
    "execute",
    "search",
    "verifier",
    "confidence",
    "latency_ms",
    "checkpoints",
    "lens",
)


def file_sha256(path) -> str | None:
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_record(path) -> dict | None:
    if not path:
        return None
    p = Path(path)
    return {"path": str(p), "sha256": file_sha256(p)}


def tok_text(token_id: int) -> str:
    if token_id in SPECIAL_NAMES:
        return SPECIAL_NAMES[token_id]
    if token_id >= 50257:
        return f"<id:{token_id}>"
    return decode([token_id])


def token_stats(logits: torch.Tensor, token_id: int) -> dict:
    """Probability and entropy of one decode step from already-masked logits."""
    lg = logits.float()
    finite = torch.isfinite(lg)
    if not bool(finite.any()):
        return {"p": 0.0, "entropy": 0.0, "top": []}
    probs = torch.zeros_like(lg)
    probs[finite] = F.softmax(lg[finite], dim=-1)
    p = float(probs[token_id]) if 0 <= token_id < probs.numel() else 0.0
    nz = probs[probs > 0]
    entropy = float(-(nz * nz.clamp_min(1e-12).log()).sum()) if nz.numel() else 0.0
    k = min(5, int(finite.sum()))
    top_p, top_i = probs.topk(k)
    return {
        "p": round(p, 6),
        "entropy": round(entropy, 6),
        "top": [
            {"id": int(i), "text": tok_text(int(i)), "p": round(float(pp), 6)}
            for pp, i in zip(top_p.tolist(), top_i.tolist())
        ],
    }


def interpretation_placeholder() -> dict:
    return {
        "status": "placeholder",
        "canonical": None,
        "senses": [],
        "ambiguity_flags": [],
        "notes": "Interpretation step is not implemented in P1.",
    }


def empty_record(query_id: str, prompt: str, seed=None) -> dict:
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "query_id": query_id,
        "seed": seed,
        "input": {"prompt": prompt},
        "interpretation": interpretation_placeholder(),
        "router": {
            "action_probs": None,
            "chosen_action": None,
            "reason": None,
            "temperature": None,
            "raw_logits": None,
        },
        "module": {"name": None, "adapter": None},
        "generation": {"tokens": [], "text": None, "stages": []},
        "execute": None,
        "search": None,
        "verifier": None,
        "confidence": None,
        "latency_ms": {},
        "checkpoints": {"base": None, "adapter": None},
        "lens": None,
        "answer": None,
        "outcome": None,
    }


def validate_record(rec: dict) -> list[str]:
    errors = []
    if not isinstance(rec, dict):
        return ["record is not an object"]
    for key in REQUIRED_KEYS:
        if key not in rec:
            errors.append(f"missing {key}")
    if rec.get("schema") != SCHEMA_NAME:
        errors.append("schema name mismatch")
    if rec.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema version mismatch")
    interp = rec.get("interpretation") or {}
    if interp.get("status") != "placeholder":
        errors.append("interpretation.status must be placeholder in P1")
    router = rec.get("router") or {}
    if router.get("chosen_action") not in ACTIONS and router.get("chosen_action") is not None:
        errors.append("router.chosen_action is not a known action")
    lens = rec.get("lens")
    if lens is not None:
        if lens.get("kind") != "logit_lens":
            errors.append("lens.kind must be logit_lens")
        if "j_lens" not in lens:
            errors.append("lens.j_lens note missing")
        for pos in lens.get("positions") or []:
            if not pos.get("layers"):
                errors.append("lens position missing layers")
    return errors


def validate_jsonl(path) -> dict:
    n = 0
    bad = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        rec = json.loads(line)
        errs = validate_record(rec)
        if errs:
            bad.append({"line": i, "errors": errs})
    return {"n": n, "n_valid": n - len(bad), "invalid": bad}


def write_jsonl(path, records, append=False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with p.open(mode, encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def confidence_summary(tokens: list[dict], action_p) -> dict:
    ps = [t["p"] for t in tokens if t.get("p") is not None]
    ents = [t["entropy"] for t in tokens if t.get("entropy") is not None]
    return {
        "action": None if action_p is None else round(float(action_p), 6),
        "n_tokens": len(tokens),
        "mean_token_p": None if not ps else round(sum(ps) / len(ps), 6),
        "min_token_p": None if not ps else round(min(ps), 6),
        "mean_entropy": None if not ents else round(sum(ents) / len(ents), 6),
        "max_entropy": None if not ents else round(max(ents), 6),
    }


def _real_vocab(model) -> int:
    return min(int(model.wte.weight.size(0)), MIN_VOCAB)


@torch.no_grad()
def logit_lens_dump(model, ids: list[int], positions: list[dict], top_k=5) -> dict:
    """Project selected residual positions through ln_f and the tied head.

    `positions` items: {"name": str, "index": int, "token_id": int | None}.
    Index is the residual position whose next-token distribution is stored.
    """
    t0 = time.perf_counter()
    model.eval()
    if not hasattr(model, "blocks") or not hasattr(model, "ln_f"):
        raise TypeError("logit lens requires a GPT-style model with blocks and ln_f")
    dev = model.wte.weight.device
    ids = list(ids)[-int(model.block_size) :]
    if not ids:
        raise ValueError("no tokens for logit lens")
    idx = torch.tensor([ids], device=dev)
    x = model.wte(idx) + model.wpe(torch.arange(len(ids), device=dev))
    residuals = []
    for block in model.blocks:
        x = block(x)
        residuals.append(x[0])
    real = _real_vocab(model)
    n_layer = len(residuals)
    out_positions = []
    for spec in positions:
        pos = int(spec["index"])
        if pos < 0 or pos >= len(ids):
            continue
        layers = []
        for layer, resid in enumerate(residuals):
            logits = model.head(model.ln_f(resid[pos : pos + 1]))[0, :real].float()
            probs = logits.softmax(-1)
            k = min(int(top_k), real)
            top_p, top_i = probs.topk(k)
            layers.append(
                {
                    "layer": layer,
                    "top": [
                        {
                            "id": int(i),
                            "text": tok_text(int(i)),
                            "p": round(float(pp), 6),
                        }
                        for pp, i in zip(top_p.tolist(), top_i.tolist())
                    ],
                }
            )
        out_positions.append(
            {
                "name": spec.get("name"),
                "index": pos,
                "token_id": spec.get("token_id"),
                "token_text": None
                if spec.get("token_id") is None
                else tok_text(int(spec["token_id"])),
                "n_layer": n_layer,
                "layers": layers,
            }
        )
    return {
        "kind": "logit_lens",
        "j_lens": J_LENS_NOTE,
        "top_k": int(top_k),
        "n_layer": n_layer,
        "positions": out_positions,
        "ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def pretty_print(rec: dict) -> str:
    lines = []
    lines.append(f"query_id: {rec.get('query_id')}")
    prompt = (rec.get("input") or {}).get("prompt")
    lines.append(f"prompt: {prompt}")
    interp = rec.get("interpretation") or {}
    lines.append(f"interpretation: {interp.get('status')} ({interp.get('notes')})")
    router = rec.get("router") or {}
    lines.append(
        f"router: {router.get('chosen_action')}  reason={((router.get('reason') or {}).get('kind'))}"
    )
    probs = router.get("action_probs") or {}
    if probs:
        bits = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in probs.items())
        lines.append(f"  probs: {bits}")
    reason = router.get("reason") or {}
    if reason.get("detail"):
        lines.append(f"  detail: {reason['detail']}")
    module = rec.get("module") or {}
    lines.append(f"module: {module.get('name')}")
    gen = rec.get("generation") or {}
    tokens = gen.get("tokens") or []
    if tokens:
        lines.append("tokens:")
        for tok in tokens[:24]:
            text = (tok.get("text") or "").replace("\n", "\\n")
            lines.append(
                f"  [{tok.get('stage')}] {text!r} p={tok.get('p')} H={tok.get('entropy')}"
            )
        if len(tokens) > 24:
            lines.append(f"  ... {len(tokens) - 24} more tokens")
    if rec.get("search"):
        hits = (rec["search"] or {}).get("hits") or []
        lines.append(f"search hits: {len(hits)}")
        for hit in hits[:5]:
            lines.append(f"  {hit.get('id')} score={hit.get('score')} {hit.get('label')}")
    if rec.get("execute"):
        ex = rec["execute"]
        lines.append(f"execute valid={ex.get('valid')} sandbox_ok={ex.get('sandbox_ok')}")
        if ex.get("script"):
            lines.append(f"  script: {ex['script'][:200]}")
        if ex.get("result") is not None:
            lines.append(f"  result: {ex.get('result')}")
        if ex.get("error"):
            lines.append(f"  error: {ex.get('error')}")
    if rec.get("verifier"):
        v = rec["verifier"]
        lines.append(f"verifier: ok={v.get('ok')} reason={v.get('reason')}")
    conf = rec.get("confidence") or {}
    if conf:
        lines.append(
            "confidence: "
            f"action={conf.get('action')} mean_p={conf.get('mean_token_p')} "
            f"min_p={conf.get('min_token_p')} mean_H={conf.get('mean_entropy')}"
        )
    lat = rec.get("latency_ms") or {}
    if lat:
        bits = " ".join(f"{k}={v}" for k, v in lat.items())
        lines.append(f"latency_ms: {bits}")
    lens = rec.get("lens")
    if lens:
        lines.append("logit lens:")
        lines.append(f"  {lens.get('j_lens')}")
        for pos in lens.get("positions") or []:
            lines.append(f"  position {pos.get('name')} index={pos.get('index')}")
            for layer in pos.get("layers") or []:
                top = ", ".join(
                    f"{t.get('text')!r}:{t.get('p')}" for t in (layer.get("top") or [])[:5]
                )
                lines.append(f"    L{layer.get('layer')}: {top}")
    lines.append(f"answer: {rec.get('answer')}")
    lines.append(f"outcome: {rec.get('outcome')}")
    return "\n".join(lines)


def build_lens_positions(full_ids: list[int], prompt_len: int, generated: list[int], max_answer=16):
    positions = []
    if prompt_len > 0 and prompt_len <= len(full_ids):
        action_id = full_ids[prompt_len] if prompt_len < len(full_ids) else None
        positions.append(
            {
                "name": "first_action",
                "index": prompt_len - 1,
                "token_id": action_id,
            }
        )
    # Positions that predict each generated token after the action token.
    # full sequence: prompt + action + generated...
    gen_start = prompt_len + 1
    for i, tok in enumerate(generated[:max_answer]):
        pred_index = gen_start + i - 1
        if 0 <= pred_index < len(full_ids):
            positions.append(
                {
                    "name": f"answer_{i}",
                    "index": pred_index,
                    "token_id": tok,
                }
            )
    return positions
