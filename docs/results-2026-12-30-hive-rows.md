# Hive selective embedding rows

Date: 2026-12-30
Hardware: local NVIDIA RTX 5070. No paid compute.
Base: `runs/router-125m-v2-ext/ckpt/best.pt` (123,999,744 parameters).
Adapter forced on for every math prompt.

## Question

The expanded rank-32 math LoRA scores 0/96 theory train exact, while the
monolithic fine-tune memorizes 96/96 and reaches 25 to 29% val and 33 to 38%
test. A local probe suggested that unfreezing the tied `wte` table lets LoRA
fit theory. This experiment asks whether training only a small, training-only
subset of those tied rows is enough, and whether the gain is more than train
memorization.

## Setup

Same expanded H1 math recipe: 96 theory train examples mixed with arithmetic,
300 steps, rank 32 / alpha 64, LoRA lr 1e-3, batch 8 x grad accum 2,
`max_len` 128, theory ratio 0.5.

Row selection uses math **training** samples only. The chosen set is every
token id that receives loss in the 96 theory train samples (`theory-targets`):
211 rows, 162,048 parameters. Val and test theory answers reuse the same 24
concept strings, so they introduce **0** target tokens outside that set.
The 211 rows are stored in the adapter file. Unselected `wte` rows stay
exactly equal to the frozen base: they never enter AdamW, so weight decay
cannot move them. A CPU test checks that invariant, and the saved seed-0
adapter was rechecked against the base table.

Tune on val, seed 0 only:

- First try: same 211 rows, embed lr 5e-5. Train exact 66/96, val 6/24.
- Chosen: same 211 rows, embed lr 1e-3 (same as LoRA). Train exact 96/96,
  val 9/24.

No broader row set was needed after that val comparison.

Arms:

1. LoRA only: existing `hive-h1-data2-modular-s{0,1,2}-math` adapters.
2. LoRA plus 211 selective rows, seeds 0, 1, 2.
3. LoRA plus the full tied table, seed 0, embed lr 5e-5.

Checkpoints: `E:\Proyectos\faku-org\cortex\runs\hive-rows\`.
Per-seed JSON: `docs/hive-rows-results/`.

## Verified prior claims

Measured again on this machine, not copied from the temp probes:

- Expanded LoRA seed 0 theory train: 0/96 exact, teacher-forced token
  accuracy 88.55%. Mean wrong tokens per answer 3.28 (min 1, max 6); 69/96
  answers have 1 to 4 wrong tokens. Gold tokens that fail have on average
  29,444 other rows with cosine >= 0.999.
- Tied table size: 50,304 x 768 = 38,633,472 parameters. `head.weight` is
  the same tensor as `wte.weight`.
- 24 theory examples, seed 0, 200 steps: LoRA only 0/24 greedy exact; LoRA
  plus full `wte` (LoRA lr 1e-3, `wte` lr 5e-5) 24/24.

The earlier "about 90%" token accuracy and "1 to 4 wrong tokens" description
is close on the 96-example expanded adapter, with a slightly lower measured
token accuracy and a max of 6 wrong tokens.

## Measured results

Exact match is verifier exact after greedy decode. Teacher-forced token
accuracy is over action, answer and `<|end|>` targets. Arithmetic is the
150-example math arithmetic test. `OOV` is the count of unique val/test
theory target token ids outside the trained row set.

### Chosen selective variant, per seed

| Seed | Train exact | Val exact     | Test exact     | Train TF tok | Val TF tok | Test TF tok | Arith test      | Rows | Trainable | Share of 124M | Peak VRAM | Wall s |
| ---- | ----------- | ------------- | -------------- | ------------ | ---------- | ----------- | --------------- | ---- | --------- | ------------- | --------- | ------ |
| 0    | 96/96       | 9/24 (37.50%) | 11/24 (45.83%) | 100.00%      | 96.22%     | 97.09%      | 84/150 (56.00%) | 211  | 4,880,640 | 3.936%        | 2.16 GB   | 55.03  |
| 1    | 96/96       | 9/24 (37.50%) | 11/24 (45.83%) | 100.00%      | 95.49%     | 97.53%      | 84/150 (56.00%) | 211  | 4,880,640 | 3.936%        | 2.16 GB   | 55.59  |
| 2    | 96/96       | 8/24 (33.33%) | 13/24 (54.17%) | 100.00%      | 95.35%     | 97.67%      | 74/150 (49.33%) | 211  | 4,880,640 | 3.936%        | 2.16 GB   | 55.53  |

Val/test theory target OOV: 0 / 0 on every selective seed.

### Comparison, same eval pipeline

| Arm             | Seed | Train theory | Val theory | Test theory | Train TF tok | Arith test | Trainable   | Share of 124M |
| --------------- | ---- | ------------ | ---------- | ----------- | ------------ | ---------- | ----------- | ------------- |
| LoRA only       | 0    | 0/96         | 0/24       | 0/24        | 88.55%       | 53.33%     | 4,718,592   | 3.805%        |
| LoRA only       | 1    | 0/96         | 1/24       | 0/24        | 88.63%       | 52.00%     | 4,718,592   | 3.805%        |
| LoRA only       | 2    | 0/96         | 0/24       | 0/24        | 88.84%       | 50.67%     | 4,718,592   | 3.805%        |
| Selective rows  | 0    | 96/96        | 9/24       | 11/24       | 100.00%      | 56.00%     | 4,880,640   | 3.936%        |
| Selective rows  | 1    | 96/96        | 9/24       | 11/24       | 100.00%      | 56.00%     | 4,880,640   | 3.936%        |
| Selective rows  | 2    | 96/96        | 8/24       | 13/24       | 100.00%      | 49.33%     | 4,880,640   | 3.936%        |
| LoRA + full wte | 0    | 90/96        | 7/24       | 9/24        | 99.67%       | 53.33%     | 43,352,064  | 34.96%        |
| Monolithic B    | 0    | 96/96        | 7/24       | 8/24        | 100.00%      | 49.33%     | 123,999,744 | 100%          |
| Monolithic B    | 1    | 96/96        | 7/24       | 9/24        | 100.00%      | 51.33%     | 123,999,744 | 100%          |
| Monolithic B    | 2    | 96/96        | 6/24       | 9/24        | 100.00%      | 52.67%     | 123,999,744 | 100%          |

LoRA-only val/test theory target OOV is 211 because that arm trains no
embedding rows. Full-wte and monolithic OOV are 0 by definition.

Monolithic remasurement matches the earlier H1 theory numbers: train 96/96,
val 29.17 / 29.17 / 25.00, test 33.33 / 37.50 / 37.50.

The full-table arm is an upper reference for trainable embedding capacity,
not a module candidate: 34.96% of 124M, and on this mixed 96-example recipe
it did not fully memorize train (90/96). The earlier 24/24 result was a
theory-only 24-example probe, not this recipe.

## What the numbers support

Measured:

- Selective rows repair the LoRA theory train failure: 0/96 becomes 96/96
  on all three seeds, with 211 extra rows.
- The repair is not train-only. Val exact is 37.50 / 37.50 / 33.33 and test
  exact is 45.83 / 45.83 / 54.17, above the remasured monolithic scores on
  the same splits.
- Arithmetic stays in the same band as LoRA-only (about 49 to 56%).
- Trainable share stays under 4% of 124M.
- Val/test theory targets are fully covered by the train-selected rows.

Still open, not measured here:

- Replay / forgetting with the selective adapter on, because 211 rows
  include frequent pieces such as spaces, `e`, and digits.
- Whether biology needs the same row update.
- Whether forcing the answer action would raise theory exact further: val
  and test still send many theory prompts to `execute`, as in H1.

## Commands

```text
set CORTEX_RUNS_DIR=E:\Proyectos\faku-org\cortex\runs\hive-rows
E:\Proyectos\faku-org\cortex\train\.venv\Scripts\python.exe train/hive_h1_train.py ^
  --config train/configs/hive-h1/modular-math-rows.json --run-id selective-theory-targets-s0 --seed 0 ^
  --init E:\Proyectos\faku-org\cortex\runs\router-125m-v2-ext\ckpt\best.pt ^
  --v2-dir E:\Proyectos\faku-org\cortex\data-gen\out-v2 ^
  --bio-dir E:\Proyectos\faku-org\cortex\data-gen\out-bio --device cuda

E:\Proyectos\faku-org\cortex\train\.venv\Scripts\python.exe train/hive_rows_eval.py ^
  --arm selective --seed 0 ^
  --adapter E:\Proyectos\faku-org\cortex\runs\hive-rows\selective-theory-targets-s0\adapter.pt ^
  --out E:\Proyectos\faku-org\cortex\runs\hive-rows\eval\selective-s0.json --device cuda
```

## Tests

`train/tests/test_selective_wte.py` and `train/tests/test_adapter.py`.
The slow full suite was not run.
