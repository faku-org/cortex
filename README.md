# Cortex

Cortex is a proof of concept for small open-weight language models. A compact decoder-only transformer reasons in its weights. Knowledge that should stay inspectable lives outside the model, in a typed graph. Before it writes a reply, a calibrated 4-action router chooses whether to **answer**, **search** that graph, **execute** a short script, or **abstain**.

**Website:** [https://cortex.wefaber.net](https://cortex.wefaber.net)

**Live demo:** [https://huggingface.co/spaces/fakusys/cortex-demo](https://huggingface.co/spaces/fakusys/cortex-demo)

The website is the public Cortex page. The Hugging Face Space shows the published evaluation tables from this repo. Until the router checkpoint is published, the Try the model tab reports that the checkpoint is unpublished.

Current code: `v0.10.0`. The first end-to-end comparison (router vs always-answer baseline) is in [`docs/results-2026-11-17.md`](docs/results-2026-11-17.md); the v2 data/training run, including the external control, is in [`docs/results-2026-12-27.md`](docs/results-2026-12-27.md). Research notes in [`docs/`](docs/README.md) are in Spanish.

## Why this split

Large models store facts in their weights and often answer when they should not. Cortex tests a different arrangement:

1. If knowledge lives in an external graph, a 125M to 300M model may match a much larger model on fact-dependent tasks (prior evidence: RETRO).
2. A calibrated multi-class router (`answer` / `search` / `execute` / `abstain`) should reduce invented answers versus a model that always replies.
3. Constraining generated scripts to a typed client (`client.d.ts`) should let a small model call tools without emitting invalid calls.

These are hypotheses under test. The numbers below are from one local run, not a finished scaling study.

## How it works

The first generated token is the action. The same typed contract used by Clef and d1 (`noul` / `choice` / `score`) assigns each action a probability and keeps an explicit `not_found`.

| Action    | What it does                                      |
| --------- | ------------------------------------------------- |
| `answer`  | Replies from the weights                          |
| `search`  | Looks up cards in the graph (cheap, returns hits) |
| `execute` | Writes a script restricted by `client.d.ts`       |
| `abstain` | Calibrated "I don't know"                         |

**Memory.** The design target is WeGraph: an append-only typed graph, with writes going through `propose_update` / `confirm_update` so later knowledge stays auditable. The current PoC searches a local `graph.json` of WeGraph-shaped `Conocimiento` nodes with BM25. WeGraph Code Mode is not wired in yet. `execute` currently runs against a mychecklist mock host (the Code Mode reference implementation).

**Training traces.** [`data-gen/`](data-gen/README.md) builds synthetic, verifiable examples in four families (facts, arithmetic, Code Mode, impossible questions), with leak-free splits and an exact verifier. Default size is 1000 / 160 / 160 (train / val / test).

**Runtime.** After `search` or `execute`, the runtime injects a `<|result|>` and the model continues. An invalid script is not run: the runtime abstains and counts it. Optional decoding flags, without retraining:

- `--copy-constraint`: literals in `execute` / `search` must come from the prompt
- `--search-check`: if the top hit does not name the queried entity, the runtime returns `not_found` and abstains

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
- The baseline is weak by construction. It was never taught to abstain and has no tools, so part of the gap is by design. Isolating each effect needs two ablations that are still pending: `answer_only + abstain`, and the router without the graph.
- Impossible questions at 100% may be a shallow template pattern. The templates need more variety before that number is treated as a capability claim.

A later experiment on invented rules is documented in [`docs/experiments/referencias-resultados.md`](docs/experiments/referencias-resultados.md). It is separate from the tables above.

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
train/.venv/bin/python train/eval_router.py --ckpt runs/router-125m-v1/ckpt/best.pt --copy-constraint --search-check
```

`runs/` is not versioned. Checkpoints and eval JSON stay local.

## Status

This repository is a research proof of concept.

Done on the local GPU: 124M TinyStories baseline, synthetic traces, router SFT, calibration, runtime, and the 2026-11-17 comparison. The debug UI covers live loss curves, run comparison, a step-by-step live router view, and internal visualizations.

Still open, from [`docs/README.md`](docs/README.md) and the results notes:

- Real QuickJS sandbox (today: a `vm` + Worker mock)
- WeGraph traces in Code Mode, and live WeGraph retrieval
- Ablations, d1-Omni comparison, and WeGraph evaluator integration
- Literal copying and `not_found` were first measured as decoding flags; remaining errors are mostly a training problem
- Scaling past 124M needs external compute ([`docs/applications/`](docs/applications/README.md); drafts, not submitted)

## Documentation

- [`docs/README.md`](docs/README.md): hypotheses, design, phases
- [`docs/results-2026-11-17.md`](docs/results-2026-11-17.md): router vs baseline, restricted decoding
- [`docs/results-2026-12-27.md`](docs/results-2026-12-27.md): v2 base and router, synthetic and external control
- [`train/README.md`](train/README.md): training, SFT, eval, tests
- [`data-gen/README.md`](data-gen/README.md): traces, families, verifier
- [`docs/experiments/`](docs/experiments/referencias.md): invented-rules experiment

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).

The license covers the code in this repository only. Third-party models, weights and dependencies keep their own licenses.

The Archivo subset in [`src/fonts/`](src/fonts/OFL.txt) is under the SIL Open Font License 1.1.
