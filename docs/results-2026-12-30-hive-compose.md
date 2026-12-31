# Hive compose: oracle-plan dependency probe

Date: 2026-12-30
Hardware: local NVIDIA RTX 5070 (12 GB). Inference only, no training, no paid
or cloud compute.
Scope: exploratory probe outside the V3.0 one-module limit. `docs/hive-v3.md`
was not changed. No planner or decomposer was trained and no dependency
detection was measured.

## Measured numbers

### Dataset and setup

- Fixed seed `cortex-compose-v1`, 100 two-part questions: 50 independent and 50
  dependent, 200 parts total.
- Source held-out test items: 86 biology test rows from
  `data-gen/out-bio/test.jsonl` and 150 arithmetic test rows from
  `data-gen/out-v2/test.jsonl` (family `aritmetica`).
- Independent (50): one non-numeric biology test item (50 unique word-answer
  prompts) plus one unrelated arithmetic test item. The 50 arithmetic parts are
  taken from the 100 arithmetic test items not reserved as dependent templates.
- Dependent (50): one numeric biology test item (25 numeric test items, each
  used twice under the fixed seed) followed by one arithmetic prompt generated
  from a held-out easy arithmetic test item. The biology number is replaced by
  the `{dep}` placeholder; the arithmetic gold answer is computed with the
  biology gold number. At runtime the executor substitutes the model's own
  part 1 output, never the gold value.
- Gold plan per question is `gold_plan`: each part has `id`, `module`
  (`biology` or `arithmetic`), `prompt`, `depends_on`, and `gold_answer`.
- Biology parts: expanded rank 32 biology adapter
  `runs/hive-h1-data2-modular-s{seed}-bio/adapter.pt` over
  `runs/router-125m-v2-ext/ckpt/best.pt`, forced `answer` action, greedy
  decoding, KV cache, answer budget 96 tokens.
- Arithmetic parts: frozen base model, forced `execute` action, no grammar,
  greedy decoding, KV cache, execute budget 320 tokens, script run by the
  existing `data-gen/exec-cli.ts` sandbox; the sandbox result is the part
  output and downstream input. Scoring uses the existing
  `data-gen/verify-cli.ts` (`answer_exact` for biology, `script_result` for
  arithmetic).
- Same checkpoints, greedy decoding and prompts in all arms. The raw outputs
  are identical across all three arms and all repeats on seed 0
  (`outputs_identical_across_arms: true`), so accuracy is arm-independent.
- Dependency rule: a part starts only after its dependencies finish. If a
  dependency fails, abstains, or yields no numeric token for `{dep}`, the
  dependent part abstains and is not executed.
- Concurrency statement for `incremental_concurrent`: on independent questions
  both ready parts start at the question timestamp; decoding is interleaved
  token by token on the single GPU (one biology token and one arithmetic token
  per round) using each model's KV cache; when the arithmetic script finishes,
  its sandbox run executes in a background thread while biology decoding
  continues if still active; each part is released when its generation and (for
  arithmetic) sandbox execution finish. This is interleaving plus overlapping
  execute with generation, not batching and not CUDA streams. Dependent
  questions have only one ready part at a time, so concurrent is sequential for
  them.
- Timing: warmup on 2 independent and 2 dependent questions per arm outside
  timing; one question at a time; 3 repeats per arm on seed 0 with rotated arm
  order across repeats. Reported p50/p95 use the per-question median over the 3
  repeats, then nearest-rank percentile across questions, matching the earlier
  H1 latency convention. Per-repeat numbers are in `summary.json`.
- Peak VRAM (`torch.cuda.max_memory_allocated`): hold_all 1.323 GB,
  incremental_sequential 1.323 GB, incremental_concurrent 1.324 GB.

### Accuracy (seed 0; identical in all arms)

| Split       | n   | part 1 biology % | part 2 arithmetic % | both parts % | no correct answer % |
| ----------- | --- | ---------------- | ------------------- | ------------ | ------------------- |
| independent | 50  | 12.0             | 46.0                | 6.0          | 48.0                |
| dependent   | 50  | 76.0             | 38.0                | 38.0         | 24.0                |
| all         | 100 | 44.0             | 42.0                | 22.0         | 36.0                |

Dependent conditional accuracy:

| Seed | part 1 correct | part 2 correct given part 1 correct | part 2 correct given part 1 wrong | part 1 abstain |
| ---- | -------------- | ----------------------------------- | --------------------------------- | -------------- |
| 0    | 38/50 (76.0%)  | 19/38 (50.0%)                       | 0/12 (0.0%)                       | 0/50           |
| 1    | 42/50 (84.0%)  | 23/42 (54.8%)                       | 0/8 (0.0%)                        | 0/50           |
| 2    | 44/50 (88.0%)  | 23/44 (52.3%)                       | 0/6 (0.0%)                        | 0/50           |

Accuracy on accuracy-only seeds 1 and 2 (incremental_sequential; outputs are
arm-invariant on seed 0):

| Seed | Split       | part 1 % | part 2 % | both % | no correct % |
| ---- | ----------- | -------- | -------- | ------ | ------------ |
| 1    | independent | 16.0     | 46.0     | 6.0    | 44.0         |
| 1    | dependent   | 84.0     | 46.0     | 46.0   | 16.0         |
| 1    | all         | 50.0     | 46.0     | 26.0   | 30.0         |
| 2    | independent | 10.0     | 46.0     | 2.0    | 46.0         |
| 2    | dependent   | 88.0     | 46.0     | 46.0   | 12.0         |
| 2    | all         | 49.0     | 46.0     | 24.0   | 29.0         |

Dependency pass-through check on seed 0: all 12 dependent questions with part
1 wrong had a numeric wrong part 1 output (no abstain); part 2 was run with that
model output instead of the gold value. Example: `dep-001`, biology gold `46`,
model output `48`, part 2 prompt `Sumá 48 y 299.`, part 2 wrong. Across seeds
0, 1 and 2 there were 26 part 1 wrong cases, all numeric and all passed through;
part 2 was 0/26 correct when part 1 was wrong.

### Timing (seed 0, 3 repeats)

First released answer (ms):

| Split       | Arm                    | p50     | p95     | share no correct % |
| ----------- | ---------------------- | ------- | ------- | ------------------ |
| independent | hold_all               | 653.067 | 943.670 | 48.0               |
| independent | incremental_sequential | 150.225 | 217.684 | 48.0               |
| independent | incremental_concurrent | 201.252 | 294.195 | 48.0               |
| dependent   | hold_all               | 381.022 | 422.765 | 24.0               |
| dependent   | incremental_sequential | 61.683  | 73.318  | 24.0               |
| dependent   | incremental_concurrent | 56.004  | 72.517  | 24.0               |
| all         | hold_all               | 438.352 | 859.669 | 36.0               |
| all         | incremental_sequential | 81.582  | 196.511 | 36.0               |
| all         | incremental_concurrent | 98.149  | 274.272 | 36.0               |

Time to first correct answer (ms; percentiles over questions with at least one
correct part, `no correct` share above includes the rest):

| Split       | Arm                    | p50     | p95     | n with correct |
| ----------- | ---------------------- | ------- | ------- | -------------- |
| independent | hold_all               | 636.128 | 919.474 | 26             |
| independent | incremental_sequential | 545.972 | 802.807 | 26             |
| independent | incremental_concurrent | 493.015 | 887.801 | 26             |
| dependent   | hold_all               | 384.623 | 433.567 | 38             |
| dependent   | incremental_sequential | 60.082  | 74.668  | 38             |
| dependent   | incremental_concurrent | 56.004  | 72.202  | 38             |
| all         | hold_all               | 409.274 | 859.669 | 64             |
| all         | incremental_sequential | 71.143  | 779.718 | 64             |
| all         | incremental_concurrent | 69.772  | 749.258 | 64             |

Total time per question (ms):

| Split       | Arm                    | p50     | p95     |
| ----------- | ---------------------- | ------- | ------- |
| independent | hold_all               | 653.067 | 943.670 |
| independent | incremental_sequential | 599.187 | 838.796 |
| independent | incremental_concurrent | 596.215 | 968.802 |
| dependent   | hold_all               | 381.022 | 422.765 |
| dependent   | incremental_sequential | 391.832 | 455.450 |
| dependent   | incremental_concurrent | 361.219 | 426.466 |
| all         | hold_all               | 438.352 | 859.669 |
| all         | incremental_sequential | 454.461 | 782.907 |
| all         | incremental_concurrent | 424.595 | 765.847 |

Repeat spread (p50 total, min to max over the 3 repeats):

| Arm                    | independent (ms)   | dependent (ms)     |
| ---------------------- | ------------------ | ------------------ |
| hold_all               | 625.958 to 653.067 | 378.629 to 394.989 |
| incremental_sequential | 568.748 to 625.225 | 286.520 to 411.160 |
| incremental_concurrent | 497.064 to 622.195 | 294.176 to 406.381 |

Count of parts released before their dependency finished: 0 in all arms, all
splits and all repeats. Count of parts started before their dependency finished:
0 in all arms, all splits and all repeats.

## Hypotheses and interpretation

- Incremental release is the main observed gain. Releasing a part when it
  finishes rather than at the end moves median time to first released answer
  from 438.352 ms to 81.582 ms across all questions and from 381.022 ms to
  61.683 ms for dependent questions. The p95 first-correct time stays near
  780 ms because when part 1 is wrong the second part still has to finish.
- Interleaved concurrent did not beat incremental sequential on first release:
  98.149 ms vs 81.582 ms p50 across all questions and 201.252 ms vs 150.225 ms
  for independent questions. On one GPU the two forwards share the same serial
  stream, so interleaving adds per-round work and delays biology completion;
  overlapping sandbox with generation helps only when the sandbox outlasts the
  remaining generation, which was uncommon here because biology answers are
  short.
- Dependent concurrent and dependent sequential run the same sequential code
  path because only part 1 is ready. Their dependent timing differences (for
  example 56.004 ms vs 61.683 ms first release p50) are within the per-repeat
  spread and are not a concurrency effect. The total-time differences between
  hold_all and incremental_sequential are also within repeat spread because
  both execute the same sequential work.
- Low accuracy is module-bound, not scheduling-bound: independent word-answer
  biology is 10-16% across seeds, dependent numeric biology is 76-88%, and
  forced-execute arithmetic is 46% on independent and 38-46% on dependent.
  Dependent part 2 accuracy given part 1 correct is 50-55% and given part 1
  wrong is 0%, so compounding errors and the module baselines cap both-parts
  accuracy at 2-6% independent and 38-46% dependent.
- Peak VRAM is essentially flat because the concurrent arm shares the same two
  models and only holds two small KV caches; no extra memory headroom is
  required for the interleaved implementation.

## Recommended next step

Treat incremental_sequential as the only scheduling win and do not invest in
the interleaved concurrent path. Before any planner or decomposer work, run one
module accuracy experiment on the two measured bottlenecks: the arithmetic
execute path (46% part 2) and the biology adapter on independent word-answer
prompts (10-16% part 1), keeping the oracle-plan probe fixed. Stop after that.

## Exact commands

```bash
# Build the fixed 100-question compose dataset from held-out test items
bun data-gen/compose.ts --seed cortex-compose-v1 --out docs/hive-compose-results/dataset.json
# Seed 0 timing: 3 arms x 3 repeats, 100 questions, one question at a time
OMP_NUM_THREADS=1 train/.venv/Scripts/python.exe train/hive_compose.py \
  --timing-seed 0 --repeats 3 --skip-accuracy-seeds \
  --out-dir docs/hive-compose-results
# Accuracy seeds 1 and 2 (preserves the seed 0 timing summary)
OMP_NUM_THREADS=1 train/.venv/Scripts/python.exe train/hive_compose.py \
  --skip-timing --accuracy-seeds 1 2 --out-dir docs/hive-compose-results
# Tests
bun test data-gen/compose.test.ts
OMP_NUM_THREADS=1 train/.venv/Scripts/python.exe train/tests/test_hive_compose.py
```

## Artifacts

- `docs/hive-compose-results/dataset.json`: 100 questions with gold plans and
  source ids.
- `docs/hive-compose-results/summary.json`: dataset/config notes, seed 0 timing
  and accuracy summaries for all arms, accuracy seeds 1 and 2, repeat details.
- `docs/hive-compose-results/seed{0,1,2}/<question-id>.json`: one JSON per
  question, with gold plan, actual prompts after `{dep}` substitution, model
  outputs, verification result, and per-part start/finish/release timestamps.
- Code: `data-gen/compose.ts`, `data-gen/compose.test.ts`,
  `train/hive_compose.py`, `train/tests/test_hive_compose.py`.
