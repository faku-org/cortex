# Hive audit traces and logit-lens dumps

Date: 2026-12-31
Hardware: local NVIDIA RTX 5070. Inference only. No training. No paid compute.
Schema: `hive.audit.trace` version 1. Spec: [`docs/hive-audit-trace.md`](hive-audit-trace.md).
Issue: [#66](https://github.com/faku-org/cortex/issues/66).

Faku's requirement for this phase: auditability is critical, and the model must always show its reasoning. Tracing stays off unless a flag is passed. The traces are a developer analysis tool. They exist so we can inspect what the model did and improve it. They are not mainly a user-facing feature, so latency overhead is secondary.

## Question

Can a per-query JSONL trace plus an optional logit-lens dump be added to the current inference path with identical greedy outputs, and do those traces make the decision path readable, including the known word-to-number answer-type confusion?

## Setup

- Base: `runs/router-125m-v2-ext/ckpt/best.pt` (sha256 `c407ce42d068c749685f728dda19e1b0316c606ef37ba2e39511c3d91baa929b`).
- Math adapter: `runs/hive-v3-expand/math-selective-s0/adapter.pt`.
- Biology adapter: `runs/hive-v3-expand/bio-selective-s0/adapter.pt`.
- Frozen Hive v3 tests: `data-gen/hive-v3/math-theory/test.jsonl` and `data-gen/hive-v3/biology/test.jsonl`.
- V2 arithmetic tests: `data-gen/out-v2/test.jsonl`.
- Sequential runtime, KV cache on. Adapter forced on for the math and biology examples. Arithmetic ran on the base router with execute grammar on.
- Logit lens projects each layer residual through the final norm and the tied head. Top-k is 5. Positions: the first action token and up to 16 generated tokens.
- A Jacobian lens (J-lens, Anthropic 2026) is a later refinement and is not implemented here.

Example traces: [`docs/hive-audit-examples/`](hive-audit-examples/). Pretty-print with `train/audit_print.py`.

## Identity and overhead

All numbers in this section are **measured** on the RTX 5070 unless marked otherwise.

| Check                                                                     | Result          |
| ------------------------------------------------------------------------- | --------------- |
| Schema-valid traces, math theory test first 50, trace on                  | 50/50           |
| Schema-valid traces, same 50, trace + lens                                | 50/50           |
| Greedy raw output, trace vs off, same 50                                  | 50/50 identical |
| Greedy raw output, trace + lens vs off, same 50                           | 50/50 identical |
| Overhead set, math theory test first 12, median `Router.run` after warmup | see table below |

| Mode               | Median ms | Overhead vs off |
| ------------------ | --------: | --------------: |
| Trace off          |   104.133 |              0% |
| Trace on           |   122.367 |         +17.51% |
| Trace + logit lens |   190.691 |         +83.12% |

The P1 plan estimated trace overhead under 20%. Trace-only stays under that estimate. The optional lens dump does not: +83.12% on this 12-item set. That overhead is acceptable for developer analysis runs. Serving can still leave tracing off unless a dump is requested. Lens remains off unless `--audit-lens` is passed.

Mean times on the same 12 items were higher than the medians (trace mean 238.284 ms, trace+lens mean 372.699 ms) because a few queries paid a colder path. The reported overhead uses medians.

## What the example traces show

Five queries were dumped with trace and lens on. All five fail `verify.ts`. This set is a reading sample, not an accuracy measurement.

### Word question answered as a number (`math-test-primo-0`)

Prompt asks how to classify a number such as 13. Gold is `primo`. The math adapter answers `100`.

The router chose `answer` with p=0.9889 (`learned_score`). The single answer token `100` has p=0.4139 and entropy 2.96. The verifier records `respuesta "100", se esperaba "primo"`.

The logit lens at the answer position is numeric from layer 6 onward. Layer 11 top-k is `100`, `2`, `60`, `360`, `3`. The gold word `primo` is not in the top-5 at any layer, on either the action position or the answer position. The action token `<|answer|>` itself appears in the action-position top-k from layer 6 (p=0.161) and is almost certain by layer 9 (p=0.928).

This is the word-to-number confusion visible in the per-layer top-k: late layers rank numbers, and the required class name never appears in the stored top-k.

### Triangle sides (`math-test-triangulo-0`)

Gold is `3`. The adapter answers `5` with p=0.405 and entropy 2.01. Router `answer` p=0.9919.

Layer 11 top-k at the answer position is `5`, `3`, `2`, `4`, `100`. The gold token is present and second. Greedy decode still emits `5`. The trace shows a near miss, not a missing gold token.

### Biology organelle (`biology-test-mitocondria-0`)

Gold is `mitocondria`. The biology adapter answers `estoma`. Router `answer` p=0.9991.

The first answer token is `est` with p=0.226 and entropy 6.39. The second token `oma` then has p=0.994 and entropy 0.07. After the wrong prefix, the continuation is almost locked. Layer 11 top-k for the first answer token is `est`, `n`, `or`, `carbon`, `cel`. `mitocondria` is not in the top-5 at either answer position.

### Arithmetic copy errors (`aritmetica-test-0086`, `aritmetica-test-0058`)

Both queries route to `execute` with p=0.9937. Grammar is on. Each query makes one sandbox call.

`¿Qué da 852 más 538?` copies `852`, then emits `592` instead of `538`. That operand token has p=0.0531 and entropy 7.01. The sandbox returns `1444`. The verifier expects `1390`. At the `592` position, gold `538` is absent from the top-5 at every layer. Layer 11 top-k is `592`, `38`, `597`, `ón`, `582`. The later answer tokens copy the sandbox string `1444` with high probability (`14` p=0.9975, `44` p=0.9952). The model trusts the wrong script result.

`Calculá 282 + 470.` copies `282` with p=0.7176, then emits `60` instead of `470`. Token `60` has p=0.0037 and entropy 10.26. Layer 11 probability on `60` is 0.0040, and gold `470` is absent from the top-5. The sandbox returns `342` against gold `752`. The final answer token `342` has p=0.446 and entropy 5.02. The low operand probability is already in the trace before the sandbox runs.

## Verdict

The identity criterion holds on the 50-item math-theory smoke set: traces do not change greedy outputs, and every dumped record is schema-valid. Trace-only overhead is +17.51% median, inside the estimated 20% budget. Optional logit lens is useful as a readout and costs +83.12% median on the same 12-item set.

The traces make the current failures inspectable. A human can see the router probabilities, the chosen action, per-token probability and entropy, the execute script and sandbox result, the verifier reason, and a per-layer top-k. On these five items the lens shows late numeric collapse on a word question, a near-miss triangle token, a locked wrong biology prefix, and arithmetic operand tokens with low probability and high entropy.

P1 does not yet make the model "always show its reasoning" in the stronger sense Faku asked for. Interpretation is still a placeholder. The dump is a passive log of the current runtime, not a causal explanation.

## Limits

- Interpretation is a placeholder (`status: placeholder`).
- P3 content contracts are not implemented. `verifier` stores the existing `verify.ts` checker.
- Logit lens is a readout of what the tied head would emit from each residual. It is not a proof that a layer decided that token.
- J-lens (Jacobian lens, Anthropic 2026) is not implemented.
- Lens dumps the first action token and at most 16 generated tokens. Longer execute traces can omit the final answer tokens from the lens (`aritmetica-test-0086` generated 18 tokens).
- The five example traces are all verifier failures. They were chosen to show readable error paths, not to estimate accuracy.
- Adapter-forced math and biology examples do not measure domain routing.
- Copy constraint was off, matching the runtime default.
- First-query example latencies include cold start and are not the overhead measurement. Overhead uses the warmed 12-item medians above.
- Hive v3 eval without `--audit-trace` still uses the batched first-call path. Tracing switches that eval to the sequential runtime.
- GPU already had other resident memory during the runs. Inference still fit in 12 GB.
