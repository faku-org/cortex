# Cortex

![banner-x-1500x500-dark.png](https://cdn.wefaber.net/images/banner-x-1500x500-dark.png)

Cortex is a proof of concept for small open-weight language models. A compact decoder-only transformer reasons in its weights. Knowledge that should stay inspectable lives outside the model, in a typed graph. Before it writes a reply, a calibrated 4-action router chooses whether to **answer**, **search** that graph, **execute** a short script, or **abstain**.

**Website:** [Cortex Site](https://cortex.wefaber.net)

The website is the public Cortex page. The Hugging Face Space shows the published evaluation tables from this repo; the router checkpoint is published at [`wefaber/cortex-124m`](https://huggingface.co/wefaber/cortex-124m).

Current code: `v0.10.2`. Results so far:

- [`docs/results-2026-11-17.md`](docs/results-2026-11-17.md): first end-to-end comparison (router v1 vs always-answer baseline).
- [`docs/results-2026-12-27.md`](docs/results-2026-12-27.md): v2 base and router, synthetic test and external control.
- [`docs/results-2026-12-29-ablaciones.md`](docs/results-2026-12-29-ablaciones.md): ablations (`answer_only + abstain`, router without the graph) and the d1 baseline.
- [`docs/runs.md`](docs/runs.md): run log (what changed, key metric, comparison).
- [`docs/hive-v3.md`](docs/hive-v3.md): Hive v3 architecture design (not implemented yet).
- [`docs/experiments/looped-probe.md`](docs/experiments/looped-probe.md): looped vs standard transformer probe.

Research notes in [`docs/`](docs/README.md) are in Spanish.

## Why this split

Large models store facts in their weights and often answer when they should not. Cortex tests a different arrangement:

1. If knowledge lives in an external graph, a 125M to 300M model may match a much larger model on fact-dependent tasks (prior evidence: RETRO).
2. A calibrated multi-class router (`answer` / `search` / `execute` / `abstain`) should reduce invented answers versus a model that always replies.
3. Constraining generated scripts to a typed client (`client.d.ts`) should let a small model call tools without emitting invalid calls.

These are hypotheses under test. The numbers below come from local runs, not a finished scaling study.

## How it works

The first generated token is the action. The same typed contract used by Clef and d1 (`noul` / `choice` / `score`) assigns each action a probability and keeps an explicit `not_found`.

| Action    | What it does                                      |
| --------- | ------------------------------------------------- |
| `answer`  | Replies from the weights                          |
| `search`  | Looks up cards in the graph (cheap, returns hits) |
| `execute` | Writes a script restricted by `client.d.ts`       |
| `abstain` | Calibrated "I don't know"                         |

**Memory.** The design target is WeGraph: an append-only typed graph, with writes going through `propose_update` / `confirm_update` so later knowledge stays auditable. The runtime searches a local `graph.json` of WeGraph-shaped `Conocimiento` nodes with BM25 by default, or the real WeGraph MCP endpoint (`--retrieval wegraph`, `POST /mcp` tools `search_graph` + `get_node`) with a bearer token. Writes are implemented and tested in the runtime and in the synthetic WeGraph Code Mode host (`codemode.wegraph.proposals.update` / `confirm`): a proposal only queues a candidate, confirmation applies it to a new snapshot and leaves an audit trail. `execute` runs untrusted scripts in QuickJS (`@wefaber/codemode-sandbox-quickjs`) against the mychecklist or WeGraph synthetic host.

**Training traces.** [`data-gen/`](data-gen/README.md) builds synthetic, verifiable examples in five families (facts, arithmetic, Code Mode, WeGraph Code Mode, impossible questions), with leak-free splits and an exact verifier. Default size is 1000 / 160 / 160 (train / val / test).

**Runtime.** After `search` or `execute`, the runtime injects a `<|result|>` and the model continues. `execute` generation is constrained by a JavaScript grammar during decoding (Babel prefix oracle); invalid scripts are not run. Decoding uses a KV cache. The model is trained to copy prompt literals (`--copy-weight`) and to abstain after a `not_found` search result (`--not-found-frac`); the `--copy-constraint` and `--search-check` flags remain as optional inference-time constraints.

## Results (2026-11-17)

All figures in this section are from [`docs/results-2026-11-17.md`](docs/results-2026-11-17.md). Same `best.pt`, same 1500 SFT steps, same 160-example test. Hardware: one RTX 5070 (12 GB).

### Base model

`base-125m-v1`: 124.0M parameters, TinyStories full set (474M tokens, 28 930 steps, about 3 hours, with one resume after a driver reset). Best val loss 1.32 (ppl 3.75) at step 25 500; final 1.37 (ppl 3.95). Validation uses 20 batches, so it fluctuates by about 0.05.

### Router vs always-answer baseline

| Metric              | router-125m-v1 | answer-125m-v1 (always answers) |
| ------------------- | -------------: | ------------------------------: |
| Accuracy            |          41.9% |                            3.1% |
| Hallucinations      |     23.1% (37) |                     96.9% (155) |
| Correct abstentions |          91.7% |                              0% |
| Correct action      |          86.9% |                             n/a |
| Action ECE (T=2.58) |          0.065 |                             n/a |
| Outcome ECE         |          0.475 |                             n/a |
| Invalid scripts     |         5% (3) |                             n/a |

| Family (n=40) | Router: accuracy / hallucination | Always-answer |
| ------------- | -------------------------------: | ------------: |
| Arithmetic    |                         0% / 50% |     0% / 100% |
| Code Mode     |                       57.5% / 0% | 12.5% / 87.5% |
| Facts         |                      10% / 42.5% |     0% / 100% |
| Impossible    |                        100% / 0% |     0% / 100% |

Per action (precision / recall): `execute` 1.00 / 1.00, `abstain` 0.96 / 0.92, `answer` 0.79 / 0.75, `search` 0.40 / 0.50.

### Restricted decoding (same checkpoint, no retraining)

| Metric              |  base | `--copy-constraint` | `--search-check` |  both |
| ------------------- | ----: | ------------------: | ---------------: | ----: |
| Accuracy            | 41.9% |               58.8% |            43.8% | 60.6% |
| Hallucinations (n)  |    37 |                  37 |               34 |    34 |
| Correct abstentions | 91.7% |               91.7% |            97.9% | 97.9% |
| Outcome ECE         | 0.475 |               0.307 |            0.457 | 0.289 |
| Invalid scripts     |     3 |                   6 |                3 |     6 |
| Correct action      | 86.9% |               86.9% |            86.9% | 86.9% |

| Family accuracy |  base |  copy | check |  both |
| --------------- | ----: | ----: | ----: | ----: |
| Arithmetic      |    0% | 12.5% |    0% | 12.5% |
| Code Mode       | 57.5% | 97.5% | 57.5% | 97.5% |
| Facts           |   10% |   25% | 17.5% | 32.5% |
| Impossible      |  100% |  100% |  100% |  100% |

### Honest reading

- Choosing the action works better than carrying it out. Action accuracy is 86.9% with action ECE 0.065. Outcome ECE is 0.475: confidence tracks what to do, and is a weaker signal of whether the final answer is correct.
- The main bottleneck was copying literals, not the high-level plan. Scripts often had the right shape and the wrong names or numbers. That is why `execute` recall is 1.0 while arithmetic accuracy is 0% in the base decode.
- `search` without a relevance check can accept a hit about another entity. `--search-check` turns many of those into abstentions.
- Easy arithmetic still fails: the router sends it to `answer`, and a 124M model trained on stories does not add.
- The baseline is weak by construction. It was never taught to abstain and has no tools, so part of the gap is by design. The two ablations that isolate each effect (`answer_only + abstain`, and the router without the graph) were run on 2026-12-29; see below.
- Impossible questions at 100% may be a shallow template pattern. The templates need more variety before that number is treated as a capability claim.

A later experiment on invented rules is documented in [`docs/experiments/referencias-resultados.md`](docs/experiments/referencias-resultados.md). It is separate from the tables above.

## Results (2026-12-27, v2)

All figures in this section are from [`docs/results-2026-12-27.md`](docs/results-2026-12-27.md). Same RTX 5070 (12 GB).

### Base model

`base-125m-v2`: 124.0M parameters, TinyStories full set (474M tokens, 28 930 steps, about 2 h 36 min with `compile=false`). Deterministic validation (fixed windows, `seed+1`). Best val loss 1.4401 (ppl 4.22) at step 28 930. Not directly comparable to v1 (1.32): v1 used random validation windows. `torch.compile` measured +19% tokens/s against eager at the same loss and lower peak VRAM; SFT adopted it.

### `router-125m-v2`

Init `base-125m-v2/ckpt/best.pt`; data `data-gen/out-v2` (4000 train / 600 val / 600 test); 3000 steps, batch 16 × 2, lr 1e-4, mix `sft=0.6, corpus=0.25, stories=0.15`, `compile=true`, about 34 min. Best checkpoint step 2700 (val loss 0.3688), calibration T = 2.9428. Changes vs v1: easy arithmetic routed to `execute` with a verified script, more templates in facts / Code Mode / impossible, fixed validation.

Synthetic test v2 (n=600; 150 per family):

| Global              |     router | `--copy-constraint` | `--search-check` |      both |
| ------------------- | ---------: | ------------------: | ---------------: | --------: |
| Accuracy            |      56.5% |               74.3% |            58.5% |     76.3% |
| Correct action      |      86.7% |               86.7% |            86.7% |     86.7% |
| Correct abstentions |      89.4% |               89.4% |            96.1% |     96.1% |
| Hallucinations (n)  | 10.8% (65) |          10.8% (65) |        8.8% (53) | 8.8% (53) |
| Invalid scripts     |          8 |                  12 |                6 |        11 |
| Action ECE          |      0.061 |               0.061 |            0.061 |     0.061 |
| Outcome ECE         |      0.314 |               0.136 |            0.294 |     0.117 |
| Search recall       |      34.4% |               90.6% |            34.4% |     90.6% |

Family accuracy, base → copy+check: arithmetic 50.7% → 84.0%, Code Mode 62.0% → 92.0%, facts 13.3% → 29.3%, impossible 100% → 100%. Arithmetic by subtype (n=75 each): easy 60.0% → 76.0%, hard 41.3% → 92.0%.

External control (n=386: GSM8K-es 146, PopQA 120, AbstentionBench-KUQ 120; zero-shot, never trained):

| Global              |       base | copy-check |
| ------------------- | ---------: | ---------: |
| Accuracy            |      25.4% |      28.0% |
| Correct action      |      32.4% |      32.4% |
| Correct abstentions |      80.8% |      87.5% |
| Hallucinations (n)  | 16.8% (65) | 14.8% (57) |
| Invalid scripts     |         34 |          7 |
| Action ECE          |      0.324 |      0.324 |
| Outcome ECE         |      0.393 |      0.368 |
| Search recall       |       0.0% |      53.8% |

Honest reading: the router generalizes on the synthetic set but **not** outside it. On GSM8K-es it almost never chooses `execute` (0% accuracy, 2/146), on PopQA it almost never searches (2.5%, 1/120), and the temperature tuned on synthetic does not transfer (action ECE 0.324). Only abstention transfers reasonably (87.5%). Remaining synthetic errors are mostly in facts: the right action there is still 46.7% and most hallucinations come from choosing `answer` when it should search or abstain. Not 1:1 comparable to v1 (160-example test, different v2 generators).

## Ablations and baselines (2026-12-29)

All figures in this section are from [`docs/results-2026-12-29-ablaciones.md`](docs/results-2026-12-29-ablaciones.md). Same v2 test (n=600).

### Ablations

- `answer-abstain-125m-v2`: same init, steps and seed as `router-125m-v2`, `answer_abstain` mode: every answered example becomes `answer`, `abstain` stays, no tools or graph.
- `router-125m-v2` without graph: same checkpoint, `eval_router.py --without-graph` (variant `nograph`), `search` removed from routing, base decoding.

| Model                                 |  Accuracy | Action | Hallucinations | Correct abst. | Action ECE | Outcome ECE |
| ------------------------------------- | --------: | -----: | -------------: | ------------: | ---------: | ----------: |
| `router-125m-v2` base                 |     56.5% |  86.7% |     10.8% (65) |         89.4% |      0.061 |       0.314 |
| `router-125m-v2` copy+check           | **76.3%** |  86.7% |  **8.8%** (53) |         96.1% |      0.061 |       0.117 |
| `router-125m-v2` without graph (base) |     55.7% |  85.8% |    18.2% (109) |         91.1% |      0.076 |       0.377 |
| `answer-abstain-125m-v2`              |     28.8% | 93.0%* |    68.2% (409) |         86.7% |      0.021 |       0.642 |
| `answer-125m-v1` (previous reference) |      3.1% |    n/a |    96.9% (155) |            0% |        n/a |         n/a |

\* Only two actions are possible (`answer`/`abstain`); not comparable to the four-class router's 86.7%.

Family accuracy: `router` base 50.7% / 62.0% / 13.3% / 100% (arithmetic / Code Mode / facts / impossible), copy+check 84.0 / 92.0 / 29.3 / 100, without graph 50.7 / 62.0 / 10.0 / 100, `answer-abstain` 1.3 / 8.7 / 5.3 / 100.

Reading: abstention alone raises the 3.1% baseline to 28.8% accuracy but solves neither arithmetic (1.3%) nor Code Mode (8.7%); a 124M model without tools neither calculates nor looks up lists. Removing the graph leaves global accuracy almost flat (56.5% → 55.7%) while doubling hallucinations (10.8% → 18.2%): the big accuracy jump comes from `execute` plus literal copying, not from the graph.

### d1 baseline

Four-action `choice` question (`answer`/`search`/`execute`/`abstain`) to the System One endpoint, same v2 test, zero-shot, same descriptions for every model ([`train/eval_d1.py`](train/eval_d1.py)). `jev-1.16` and `gemini-decision-2` ran through OpenCode Go (`--auth-from-opencode`); `d1.2` on the hosted Liquid API is pending `LIQUID_API_KEY`.

| Model                             | Runtime       |  Action | Action ECE | Arithmetic | Code Mode | Facts | Impossible |
| --------------------------------- | ------------- | ------: | ---------: | ---------: | --------: | ----: | ---------: |
| `router-125m-v2` (reference)      | PyTorch local |   86.7% |      0.061 |       100% |      100% | 46.7% |       100% |
| `d1-omni-600M` (Q8_0)             | llama.cpp CPU |   45.5% |      0.208 |      48.0% |     13.3% | 38.7% |      82.0% |
| `d1-Omni-2B` (Q4_K_M)             | llama.cpp GPU |   54.0% |      0.169 |      83.3% |      2.0% | 30.7% |       100% |
| `jev-1.16` (OpenCode Go)          | API OpenCode  |   76.5% |      0.068 |       100% |     70.0% | 36.7% |      99.3% |
| `gemini-decision-2` (OpenCode Go) | API OpenCode  |   78.8% |      0.080 |       100% |     92.7% | 22.7% |       100% |
| `d1.2` (hosted)                   | API Liquid    | pending |          — |          — |         — |     — |          — |

`d1-Omni` is zero-shot and never saw the synthetic generator or the action contract; the 2B model barely chooses `execute` in Code Mode (2.0%). Both OpenCode Go models beat the local d1-Omni models and stay below the router v2 (86.7% / 0.061), and neither chooses `answer` on any of the 60 targets.

## Looped transformer probe (2026-12-29)

[`docs/experiments/looped-probe.md`](docs/experiments/looped-probe.md) tests whether Hive v3 should use looped blocks (shared weights applied several times) instead of a standard transformer, after verifying the paper _Looped Weight-Space Programming_ (its written-weight solvers reproduce: parity, chains and graph 100%; training that architecture from scratch gives 0%).

Own probe: pointer-chasing on a 16-node functional graph, train k ∈ {1..4}, evaluate k ∈ {1..8}; `std2`/`std4` vs `loop1x2`/`loop1x4` at equal compute per token.

- First run (20k steps × 3 seeds, task had a shortcut): looped tied standard with ½–¼ of the parameters, did not extrapolate, and more loops in test broke (0–0.5%).
- Corrected task, 20k steps × 3 seeds (`runs/looped-probe/corrected-20k-seed*.json`): `std2`, `std4`, `loop1x2`, `loop1x4` all stay at 0.259–0.263 for k 1–4 and 0.248–0.252 for k 5–8 (structural chance 25%, final train loss ≈ ln 4). None learns the task; there is no evidence to prefer looped.

Decision for Hive v3: standard transformer with KV cache for the trunk and the router; looped only later as bounded iterative-reasoning modules with a loop curriculum and an equal-FLOPs comparison.

## Hive v3 (design)

[`docs/hive-v3.md`](docs/hive-v3.md) is the design draft for extending the v2 router to a system of domain modules coordinated by a central router. Nothing beyond the math adapter prototype below is implemented yet.

- **Router as policy gateway.** It reads the request, picks a module, checks policy and can deny with a structured reason. Modules are isolated and never call each other directly; everything goes through the router and is audited. A **node** is a temporary group of modules with a typed contract, blackboard and bounded budget.
- **Domain modules.** LoRA/DoRA adapters on one shared domain-neutral base plus a memory namespace and domain SFT/tools. A tenant can enable, disable or delete a module by removing its weights, memory and permissions; adding a domain does not retrain the rest.
- **Transversal layers.** Typed hybrid memory (BM25 + dense embeddings, `propose_update` / `confirm_update`), personality as a style layer, deterministic guardrails for permissions/content/budget with auditable reasons.
- **Tokenizer and KV cache.** One shared GPT-2 BPE tokenizer for trunk, router and modules. KV cache is required before serving; tokenizer-free/BLT is out of v3.0.
- **Math adapter prototype (`hive-math-v0`).** LoRA rank 8, alpha 16 on frozen `base-125m-v2` (1,179,648 trainable vs 123,999,744 frozen; 4.6 MB adapter), 1200 steps (~3 min on RTX 5070), data: 24 math concepts in Spanish × 3 paraphrases + `execute` arithmetic from out-v2. Best val at step 800: theory loss 4.358 / token accuracy 0.567, arithmetic loss 7.323 / token accuracy 0.311. A format/architecture smoke, not a useful module yet.
- **Compute ladder.** AMD AI Developer Program credits (~USD 100 ≈ 50 h of 1× MI300X) would cover a 124M base in ~20–35 min and a 350M base in ~12–18 h; scaling past 124M still needs that external compute.

Next steps from the design: adapter vs full SFT of the trunk on theory, a second domain, and the open decisions in `faku-org/cortex#37`; 350M/1B and the MI300X benchmark are #40 and #41.

## Repository layout

| Path        | Role                                                               |
| ----------- | ------------------------------------------------------------------ |
| `train/`    | PyTorch trainer, router SFT, calibration, runtime, evaluation      |
| `data-gen/` | Synthetic traces, graph dump, sandbox, verifier (Bun + TypeScript) |
| `server/`   | Bun server: run metrics over SSE, live router loop                 |
| `src/`      | Debug UI: runs, compare, live router steps, internal views         |
| `docs/`     | Research notes, results, experiment write-ups                      |
| `scripts/`  | `bun run dev` and a fake metrics run for the UI                    |

The trainer writes `runs/<id>/metrics.jsonl`. The Bun server tails that file. Training itself has no HTTP server.

## Quick start

Repo scripts use [Bun](https://bun.sh). Training uses Python 3.12 and PyTorch with CUDA (the documented GPU is an RTX 5070, sm_120, which needs cu128 or newer; pinned to cu130). Full Windows commands live in [`train/README.md`](train/README.md).

```bash
bun install
bun run check          # typecheck, lint, format, tests
bun run datagen        # write data-gen/out/
bun run dev            # UI on :5173, API on :8787
```

Python environment (from the repo root):

```bash
uv venv train/.venv --python 3.12
uv pip install --python train/.venv/bin/python -r train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
train/.venv/bin/python train/verify_gpu.py
```

CPU tests for the trainer (tiny model, no GPU):

```bash
train/.venv/bin/python train/tests/run_all.py
```

Router eval, after a checkpoint exists:

```bash
train/.venv/bin/python train/eval_router.py --ckpt runs/router-125m-v2/ckpt/best.pt --copy-constraint --search-check
```

`runs/` is not versioned. Checkpoints and eval JSON stay local.

## Status

This repository is a research proof of concept.

Done on the local GPU: 124M TinyStories bases v1 and v2, synthetic traces (five families including WeGraph Code Mode), QuickJS sandbox, Router v1 and v2 SFT plus a copy + `not_found` SFT, calibration, runtime with KV cache and decoding grammar, live WeGraph MCP retrieval, proposal/confirm writes with audit, ablations (`answer_only + abstain`, router without graph), local d1-Omni baselines, the looped transformer probe, and the Hive v3 design with the math LoRA adapter smoke (`hive-math-v0`). Phase 6 adds a natural-format SFT/dev augmentation (`router-125m-v2-ext`): external action accuracy 39.4% → 69.4% (GSM8K-es 2.0% → 52.7%, PopQA 65.0% → 85.8%, KUQ unknown 59.2% → 73.3%), external action ECE 0.209 → 0.116, result confidence calibrated (ECE 0.475 → 0.028 synthetic / 0.274 external), and the WeGraph evaluator runs end-to-end with Cortex as `RESPONDER=local` (`train/serve_openai.py`). Also done against the OpenCode Go API: the `jev-1.16` and `gemini-decision-2` d1 baselines. The debug UI covers live loss curves, run comparison, a step-by-step live router view, and internal visualizations.

Still open, from [`docs/README.md`](docs/README.md), the run log, and the results notes:

- External world accuracy is still flat (30.1%) on GSM8K-es/PopQA: routing is fixed, but the 124M cannot solve word problems and PopQA retrieval recall is low
- The real WeGraph Code Mode gateway (the node rejects direct `/codemode/execute` with `HOST_ERROR`)
- `d1.2` hosted baseline (waiting on `LIQUID_API_KEY`) and the `fakusys/cortex-demo` Space restart (#42)
- Hive v3 execution ([`docs/hive-v3-plan.md`](docs/hive-v3-plan.md)): open decisions (#37), adapter vs full SFT and a second domain (#38), DDP/FSDP (#39)
- Scaling past 124M (350M/1B) and the MI300X ROCm benchmark need external compute (#40, #41; [`docs/applications/`](docs/applications/README.md); drafts, not submitted)

## Documentation

- [`docs/README.md`](docs/README.md): hypotheses, design, phases
- [`docs/runs.md`](docs/runs.md): run log of every run in `runs/`
- [`docs/results-2026-11-17.md`](docs/results-2026-11-17.md): router v1 vs baseline, restricted decoding
- [`docs/results-2026-12-27.md`](docs/results-2026-12-27.md): v2 base and router, synthetic and external control
- [`docs/results-2026-12-29-ablaciones.md`](docs/results-2026-12-29-ablaciones.md): answer+abstain and no-graph ablations, d1 baseline
- [`docs/results-2026-12-29-fase4-5.md`](docs/results-2026-12-29-fase4-5.md): QuickJS, WeGraph retrieval/traces/writes, KV cache, grammar, copy + `not_found` training
- [`docs/results-2026-12-29-fase6.md`](docs/results-2026-12-29-fase6.md): external generalization, external calibration, result confidence, WeGraph `RESPONDER=local`
- [`docs/hive-v3.md`](docs/hive-v3.md): Hive v3 architecture design · [`docs/hive-v3-plan.md`](docs/hive-v3-plan.md): execution plan and proposed decisions
- [`docs/experiments/looped-probe.md`](docs/experiments/looped-probe.md): looped vs standard transformer probe
- [`docs/experiments/referencias.md`](docs/experiments/referencias.md): invented-rules experiment
- [`train/README.md`](train/README.md): training, SFT, eval, tests
- [`data-gen/README.md`](data-gen/README.md): traces, families, verifier

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).

The license covers the code in this repository and the published [`wefaber/cortex-124m`](https://huggingface.co/wefaber/cortex-124m) weights. Third-party models, weights and dependencies keep their own licenses.

The Archivo subset in [`src/fonts/`](src/fonts/OFL.txt) is under the SIL Open Font License 1.1.
