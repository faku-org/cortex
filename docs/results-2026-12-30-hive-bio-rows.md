# Hive biology selective embedding rows

Date: 2026-12-30
Hardware: local NVIDIA RTX 5070. No paid compute.
Base: `runs/router-125m-v2-ext/ckpt/best.pt`.
Biology adapter forced on. This measurement excludes routing.

## Question

Expanded H1 LoRA biology test exact is 34.11%. Monolithic biology is 44.57%.
A separate probe said LoRA is about 10 to 16% on word answers and 76 to 88%
on numeric answers. This run asks whether LoRA plus train-selected `wte` rows
closes that gap.

## Setup

Same expanded H1 biology recipe: 344 train examples, 300 steps, rank 32,
LoRA lr 1e-3. Start from the math selective recipe: train only loss-target
rows from biology **training** data, embed lr 1e-3. That set has 157 rows
and 120,576 parameters. Val and test biology target tokens outside the set: 0. Seed 0 val already beat LoRA, so no second selection was trained.

Unselected rows stay exactly equal to the base table. The 157 rows are
stored in the adapter.

Checkpoints: `E:\Proyectos\faku-org\cortex\runs\hive-rows\bio-selective-s*`.
JSON: `docs/hive-rows-results/bio-*.json`.

Numeric answers are gold strings that match a number. Word answers are the
rest. Test has 25 numeric and 61 word items.

## Measured results

### Biology, adapter forced, per seed

| Arm        | Seed | Train   | Val   | Test           | Train num/word   | Val num/word | Test num/word | Train TF tok | Test TF tok | Rows | Trainable   | Peak VRAM | Wall s |
| ---------- | ---- | ------- | ----- | -------------- | ---------------- | ------------ | ------------- | ------------ | ----------- | ---- | ----------- | --------- | ------ |
| LoRA only  | 0    | 205/344 | 26/86 | 27/86 (31.40%) | 99/100, 106/244  | 19/25, 7/61  | 19/25, 8/61   | 89.79%       | 78.29%      | 0    | 4,718,592   | 2.00 GB   | 42.36  |
| LoRA only  | 1    | 221/344 | 22/86 | 32/86 (37.21%) | 100/100, 121/244 | 17/25, 5/61  | 21/25, 11/61  | 91.09%       | 80.10%      | 0    | 4,718,592   | 2.00 GB   | 42.59  |
| LoRA only  | 2    | 225/344 | 21/86 | 29/86 (33.72%) | 100/100, 125/244 | 17/25, 4/61  | 22/25, 7/61   | 91.21%       | 78.81%      | 0    | 4,718,592   | 2.00 GB   | 43.49  |
| Selective  | 0    | 344/344 | 40/86 | 46/86 (53.49%) | 100/100, 244/244 | 23/25, 17/61 | 23/25, 23/61  | 100.00%      | 89.41%      | 157  | 4,839,168   | 2.16 GB   | 55.78  |
| Selective  | 1    | 338/344 | 35/86 | 37/86 (43.02%) | 100/100, 238/244 | 19/25, 16/61 | 20/25, 17/61  | 99.61%       | 86.82%      | 157  | 4,839,168   | 2.16 GB   | 56.47  |
| Selective  | 2    | 343/344 | 34/86 | 42/86 (48.84%) | 100/100, 243/244 | 18/25, 16/61 | 20/25, 22/61  | 99.94%       | 88.11%      | 157  | 4,839,168   | 2.16 GB   | 55.59  |
| Monolithic | 0    | 342/344 | 27/86 | 38/86 (44.19%) | 100/100, 242/244 | 14/25, 13/61 | 21/25, 17/61  | 99.87%       | 85.79%      | all  | 123,999,744 | 3.40 GB   | 65.93  |
| Monolithic | 1    | 340/344 | 34/86 | 38/86 (44.19%) | 100/100, 240/244 | 18/25, 16/61 | 22/25, 16/61  | 99.74%       | 86.05%      | all  | 123,999,744 | 3.40 GB   | 65.22  |
| Monolithic | 2    | 335/344 | 32/86 | 39/86 (45.35%) | 100/100, 235/244 | 18/25, 14/61 | 20/25, 19/61  | 99.48%       | 86.56%      | all  | 123,999,744 | 3.40 GB   | 66.24  |

Every biology eval in this table chose `answer` on every prompt.

LoRA-only remasurement matches the earlier 34.11% mean test score:
(31.40 + 37.21 + 33.72) / 3. The probe range is also confirmed: LoRA word
test exact is 13.11 / 18.03 / 11.48, and numeric test exact is 76 / 84 / 88.

Selective mean test exact: 48.45%. Monolithic remasured mean: 44.57%.
Seed 1 selective test is 1.16 pt below monolithic; seeds 0 and 2 are above.

Val/test target OOV: 157 for LoRA-only because that arm trains no rows;
0 for selective and monolithic.

### Combined H1 picture, both selective adapters forced on

This excludes routing. Math uses the earlier selective math adapters.
Biology uses the adapters from this run. Overall math is 24 theory + 150
arithmetic.

| Seed | Selective math  | Monolithic math | Selective biology | Monolithic biology |
| ---- | --------------- | --------------- | ----------------- | ------------------ |
| 0    | 95/174 (54.60%) | 82/174 (47.13%) | 46/86 (53.49%)    | 38/86 (44.19%)     |
| 1    | 95/174 (54.60%) | 86/174 (49.43%) | 37/86 (43.02%)    | 38/86 (44.19%)     |
| 2    | 87/174 (50.00%) | 88/174 (50.57%) | 42/86 (48.84%)    | 39/86 (45.35%)     |

Combined trainable params: 4,880,640 math + 4,839,168 biology = 9,719,808,
which is 7.839% of 123,999,744. That passes the H1 10% efficiency criterion.
The count excludes the router/gate head.

## Remaining errors

Selective rows help biology, so this is not a failed transfer. Remaining
test failures still choose `answer`. Word misses are usually another
biology term, for example `timina` -> `uracilo` or `lisosoma` -> `membrana`.
Numeric misses are usually another small integer, for example `6` -> `8`.
The leftover limit looks like concept confusion on held-out paraphrases,
especially word answers, after the frozen-row bottleneck is reduced.

## What is measured vs open

Measured: selective rows raise biology train exact from about 60-65% to
98-100%, raise mean test from 34.11% to 48.45%, and keep arithmetic-style
numeric answers high. Combined forced adapters beat monolithic on mean math
and mean biology, with seed 1 biology and seed 2 math as the two per-seed
misses.

Open: routing, replay/forgetting, and whether more paraphrases help the
remaining word-answer confusions. Those were left for later steps.

## Tests

`train/tests/test_selective_wte.py`. The slow full suite was not run.
