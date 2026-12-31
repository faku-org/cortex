# Hive audit traces

Date: 2026-12-31
Schema: `hive.audit.trace` version 1

Faku's requirement: auditability is critical, and the model must always show its reasoning. This document describes the P1 passive audit path. Tracing is off by default. The traces are a developer analysis tool for improving the model. They are not mainly a user-facing feature. Latency overhead is secondary to that analysis use.

## What is recorded

One JSON object per query, one object per line (`JSONL`).

| Field                      | Content                                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------- |
| `schema`, `schema_version` | `hive.audit.trace`, `1`                                                                                 |
| `query_id`, `seed`         | Example id and optional seed                                                                            |
| `input.prompt`             | Raw user text                                                                                           |
| `interpretation`           | Placeholder in P1 (`status: placeholder`)                                                               |
| `router`                   | Action probabilities, chosen action, reason (`learned_score` or `rule`), temperature, raw action logits |
| `module`                   | Adapter or base used for the query                                                                      |
| `generation.tokens`        | Generated tokens with per-token probability and entropy                                                 |
| `execute`                  | Script, validate result, sandbox result when the path ran `execute`                                     |
| `search`                   | Query and hits when the path ran `search`                                                               |
| `verifier`                 | `verify.ts` ok/reason when the eval path scored the query                                               |
| `confidence`               | Action confidence plus mean/min token probability and entropy                                           |
| `latency_ms`               | Route, generate, lens, total                                                                            |
| `checkpoints`              | Base and adapter paths with sha256 hashes                                                               |
| `lens`                     | Optional logit-lens dump                                                                                |

## Logit lens

When `--audit-lens` is set, selected positions are dumped: the first action token and up to 16 answer or script tokens. For each transformer layer, the residual stream is projected through the final norm and the tied head. The dump stores the top-k tokens per layer.

This is a cheap extra forward after generation. It does not change greedy tokens.

A Jacobian lens (J-lens, Anthropic 2026) is a later refinement and is not implemented here.

## How to run

Tracing stays off unless a flag is passed.

```powershell
train/.venv/Scripts/python.exe train/eval_router.py --ckpt runs/router-125m-v2-ext/ckpt/best.pt --audit-trace traces.jsonl --limit 8
train/.venv/Scripts/python.exe train/eval_router.py --ckpt runs/router-125m-v2-ext/ckpt/best.pt --audit-trace traces.jsonl --audit-lens --limit 8
train/.venv/Scripts/python.exe train/hive_v3_eval.py --domain math --adapter ADAPTER --arm audit --out eval.json --splits test --audit-trace traces.jsonl --audit-lens
train/.venv/Scripts/python.exe train/audit_print.py traces.jsonl
```

`runtime.py` accepts `--audit-trace` and `--audit-lens` on a single prompt.

## Limits

- The interpretation field is a placeholder. P1 does not yet canonicalize the question.
- Content contracts from P3 are not implemented; `verifier` currently stores the existing exact-match / script checker.
- Logit lens shows what the tied head would emit from each layer. It is a readout, not a proof that the layer "decided" that token.
- Hive v3 eval without `--audit-trace` still uses the batched first-call path. With tracing on, that eval switches to the sequential runtime so the recorded tokens match the scored tokens.
- Lens dumps cover the first action token and at most 16 generated tokens.
- Measured overhead and five example traces: [`docs/results-2026-12-31-hive-audit-trace.md`](results-2026-12-31-hive-audit-trace.md).
