# Hive v3 expanded concepts and paraphrases

Date: 2026-12-30
Hardware: local NVIDIA RTX 5070. No paid compute.
Base: `runs/router-125m-v2-ext/ckpt/best.pt`.
Adapters forced on. This measurement excludes routing.
Old datasets `data-gen/out-bio` and `math_data.THEORY` were left unchanged.

## Question

On the previous expanded H1 sets, selective `wte` rows closed the biology gap
and math theory. This run grows both domains and asks whether those adapters
still match or beat the monolithic fine-tune on a new frozen test set.

## Dataset

Generator: `data-gen/hive_v3_build.py`. Frozen tree: `data-gen/hive-v3/`.
Hashes: `data-gen/hive-v3/freeze.json`. Test was frozen before training.

| Domain      | Concepts | Old | New | Numeric | Word | Train | Val | Test |
| ----------- | -------: | --: | --: | ------: | ---: | ----: | --: | ---: |
| Math theory |      105 |  24 |  81 |      43 |   62 |   735 | 105 |  210 |
| Biology     |      253 |  86 | 167 |      43 |  210 |  1771 | 253 |  506 |

Each concept has 7 train phrasings, 1 val phrasing and 2 test phrasings.
Answers are short. A small alias list is accepted by `verify.ts`.
Near-duplicate check: content-token Jaccard across train and held-out
phrasings of the same concept stayed below 0.78.

Targets were about 100 math concepts and 250 biology facts. The frozen sets
are 105 and 253 because every kept fact had a short unambiguous school answer,
and dropping more items would only have hit a round number.

Math answers are now short canonical strings. The old theory set used long
sentence answers, so these scores are not comparable to the previous 24-item
theory percentages.

## Setup

Same selective recipe as the previous math and biology row runs: rank 32,
LoRA lr 1e-3, embed lr 1e-3, rows chosen from training loss targets only.
Math theory targets: 151 rows. Biology targets: 356 rows.

Steps were scaled for the larger data and matched across arms:
math adapter 600, biology adapter 800, monolithic 1400.
Tokens per step stay 2048. Best checkpoint is chosen on val loss.
Val exact was inspected on seed 0 only; both selective and monolithic already
fit train and stayed low on val, so the step budget was not increased.
Test was not used to choose the recipe.

Checkpoints: `E:\Proyectos\faku-org\cortex\runs\hive-v3-expand\`.
JSON: `docs/hive-v3-results/`.

## Measured results

Exact match is verifier exact after greedy decode. Paired intervals are
bootstrap 95% CIs of selective minus monolithic on the same test items.

### Math theory, adapter forced

| Arm        | Seed |   Train |    Val |            Test | Test num | Test word | Test old | Test new | TF tok test | Rows |   Trainable |    VRAM | Wall s |
| ---------- | ---: | ------: | -----: | --------------: | -------: | --------: | -------: | -------: | ----------: | ---: | ----------: | ------: | -----: |
| Selective  |    0 | 720/735 | 19/105 | 35/210 (16.67%) |    31/86 |     4/124 |     5/48 |   30/162 |      76.58% |  151 |   4,834,560 | 2.16 GB |  104.2 |
| Selective  |    1 | 674/735 | 21/105 | 32/210 (15.24%) |    24/86 |     8/124 |     5/48 |   27/162 |      75.97% |  151 |   4,834,560 | 2.16 GB |  111.1 |
| Selective  |    2 | 714/735 | 20/105 | 30/210 (14.29%) |    25/86 |     5/124 |     4/48 |   26/162 |      75.85% |  151 |   4,834,560 | 2.16 GB |   80.9 |
| Monolithic |    0 | 692/735 | 17/105 | 21/210 (10.00%) |    20/86 |     1/124 |     4/48 |   17/162 |      64.93% |  all | 123,999,744 | 3.56 GB |  157.9 |
| Monolithic |    1 | 713/735 | 23/105 | 29/210 (13.81%) |    28/86 |     1/124 |     5/48 |   24/162 |      66.02% |  all | 123,999,744 | 3.56 GB |  198.4 |
| Monolithic |    2 | 718/735 | 16/105 | 24/210 (11.43%) |    23/86 |     1/124 |     3/48 |   21/162 |      65.90% |  all | 123,999,744 | 3.56 GB |  134.6 |
| LoRA only  |    0 | 437/735 | 18/105 | 23/210 (10.95%) |    21/86 |     2/124 |     6/48 |   17/162 |      63.83% |    0 |   4,718,592 | 2.15 GB |   73.8 |

Mean math test: selective 15.40%, monolithic 11.75%.

Paired selective minus monolithic, math test:

| Seed |     Diff | 95% CI          | Selective only | Monolithic only |
| ---: | -------: | --------------- | -------------: | --------------: |
|    0 | +6.67 pt | [+2.38, +11.43] |             19 |               5 |
|    1 | +1.43 pt | [-3.81, +6.67]  |             17 |              14 |
|    2 | +2.86 pt | [-2.38, +8.10]  |             18 |              12 |

### Biology, adapter forced

| Arm        | Seed |     Train |    Val |            Test | Test num | Test word | Test old | Test new | TF tok test | Rows |   Trainable |    VRAM | Wall s |
| ---------- | ---: | --------: | -----: | --------------: | -------: | --------: | -------: | -------: | ----------: | ---: | ----------: | ------: | -----: |
| Selective  |    0 | 1753/1771 | 30/253 | 77/506 (15.22%) |    44/86 |    33/420 |   34/172 |   43/334 |      76.24% |  356 |   4,992,000 | 2.17 GB |  130.4 |
| Selective  |    1 | 1695/1771 | 18/253 | 61/506 (12.06%) |    35/86 |    26/420 |   27/172 |   34/334 |      73.76% |  356 |   4,992,000 | 2.17 GB |  151.2 |
| Selective  |    2 | 1744/1771 | 31/253 | 68/506 (13.44%) |    31/86 |    37/420 |   27/172 |   41/334 |      75.47% |  356 |   4,992,000 | 2.17 GB |  102.6 |
| Monolithic |    0 | 1660/1771 | 10/253 |  30/506 (5.93%) |    25/86 |     5/420 |   11/172 |   19/334 |      58.96% |  all | 123,999,744 | 3.56 GB |  157.9 |
| Monolithic |    1 | 1711/1771 | 10/253 |  28/506 (5.53%) |    25/86 |     3/420 |   14/172 |   14/334 |      58.87% |  all | 123,999,744 | 3.56 GB |  198.4 |
| Monolithic |    2 | 1726/1771 | 17/253 |  31/506 (6.13%) |    26/86 |     5/420 |   14/172 |   17/334 |      60.41% |  all | 123,999,744 | 3.56 GB |  134.6 |
| LoRA only  |    0 | 1085/1771 |  5/253 |  33/506 (6.52%) |    28/86 |     5/420 |   16/172 |   17/334 |      58.02% |    0 |   4,718,592 | 2.15 GB |   91.0 |

Mean biology test: selective 13.57%, monolithic 5.86%.

Paired selective minus monolithic, biology test:

| Seed |     Diff | 95% CI          | Selective only | Monolithic only |
| ---: | -------: | --------------- | -------------: | --------------: |
|    0 | +9.29 pt | [+5.93, +12.25] |             60 |              13 |
|    1 | +6.52 pt | [+3.75, +9.49]  |             44 |              11 |
|    2 | +7.31 pt | [+4.35, +10.47] |             52 |              15 |

Selective biology beats monolithic on every seed, and every CI excludes 0.
Selective math is higher on every seed, but only seed 0 has a CI that excludes 0.

Action errors on selective test: math 2, 1, 1; biology 0, 0, 0.
Val/test target OOV: 0 for selective and monolithic.

Combined trainable params: 4,834,560 + 4,992,000 = 9,826,560, which is
7.925% of 123,999,744. That passes the 10% efficiency criterion. The count
excludes routing.

### Learning curve, seed 0 selective, same step budget

| Domain  | Train phrasings |     Train |    Val |            Test |
| ------- | --------------: | --------: | -----: | --------------: |
| Math    |               2 |   209/210 | 14/105 |  20/210 (9.52%) |
| Math    |               4 |   381/420 | 11/105 | 23/210 (10.95%) |
| Math    |               7 |   720/735 | 19/105 | 35/210 (16.67%) |
| Biology |               2 |   503/506 | 17/253 |  48/506 (9.49%) |
| Biology |               4 | 1005/1012 | 28/253 | 58/506 (11.46%) |
| Biology |               7 | 1753/1771 | 30/253 | 77/506 (15.22%) |

More training phrasings raised test exact on this seed. Val was not strictly
monotonic for math.

## Remaining errors

Both arms fit train and fail the new held-out wording. Selective math seed 0
test word exact is 4/124; monolithic is 1/124. Selective biology seed 0 test
word exact is 33/420; monolithic is 5/420.

On math seed 0, many selective misses emit a frequent training number such as
`100` or `2` instead of the requested word. On biology, misses often emit
another short training answer (`2`, `8`, `nucleo`) or a garbled token. Action
choice is almost always `answer`. The leftover limit is generalization to
wording that no longer shares the old templates, especially for word answers.

## What is measured vs open

Measured: on this frozen expanded set, selective rows still match or beat
monolithic on every seed. Biology gains are larger and consistent. Absolute
held-out exact is low for every arm. Combined selective adapters stay under
10% of base parameters, excluding routing.

Open: routing, replay/forgetting, and whether more structurally diverse
training paraphrases can raise held-out exact without changing the frozen test.

## Tests

`bun test data-gen/hive-v3.test.ts data-gen/biology.test.ts`
`train/tests/test_hive_v3_data.py`
`train/tests/test_selective_wte.py`
