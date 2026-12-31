# Hive v3 paraphrase generalization

Date: 2026-12-30, with the final evaluation finished on 2026-12-31 after an interruption.
Hardware: local NVIDIA RTX 5070. No paid compute.
Base: `runs/router-125m-v2-ext/ckpt/best.pt`.
Trainer: fast path from `perf/hive-trainer-speed`.
Frozen data: `data-gen/hive-v3/` hashes unchanged.
Adapters forced on. Routing is not measured.

## Question

On the frozen v3 test, selective adapters averaged 15.4% math and 13.6%
biology while fitting 92-99% of train. Seed 0 math sent 101 of 124 word
questions a numeric answer. This run asks whether extra train paraphrases,
selected on val only, can raise exact match on unseen wording without
hurting arithmetic and while keeping combined adapters under 10% of base
params.

## Interruption

The 18 training runs finished and 41 of 60 final eval JSON files were
written before the process was interrupted at 18:03 on 2026-12-30. Those
41 files were valid JSON, including
`orig-math-selective-s2-math-train-val-test.json`. After the GPU was free
again, `train/hive_v3_gen_final.py` skipped every existing valid JSON and
ran only the remaining 19 evals. No run was retrained. Each frozen test
item was scored once.

## Diagnosis on val only

Seed 0 original selective adapters, fast trainer:

| Domain  | Val exact | Word items that emitted a number | Main error                              |
| ------- | --------: | -------------------------------: | --------------------------------------- |
| Math    |    18/105 |                            57/62 | answer-type confusion                   |
| Biology |    36/253 |                           39/210 | wrong train answer, plus type confusion |

Train math templates on this recipe: name 372, other-numeric 225, count 71,
other-word 62, measure 5. Val templates were all `other-word` or
`other-numeric`. The original 7 train phrasings are the same definition
inside fixed templates, and those templates correlate with answer type.
Val wording does not use those templates. Some train rows also have
`de el` instead of `del` (math 44, biology 282).

Retrieval probes on val, using train prompts only:

| Probe                                     |     Math exact |  Biology exact |
| ----------------------------------------- | -------------: | -------------: |
| Jaccard nearest train prompt              | 53/105 (50.5%) | 99/253 (39.1%) |
| Base-model embedding nearest train prompt |   3/105 (2.9%) |   5/253 (2.0%) |

The base model does not separate paraphrases of the same concept. Jaccard
is a stronger cheap baseline, and it still leaves about half the math val
items wrong.

## Augmented train set

Writer: `data-gen/hive_v3_augment.py`. Output: `data-gen/hive-v3-aug/`.
Built from the train split and the definition text extracted from train
phrasing 0. Frozen hive-v3 files were not modified. Val and test files
were copied as bytes so the loader still sees those splits.

| Domain  | Original train | Added | Total train |
| ------- | -------------: | ----: | ----------: |
| Math    |            735 |   840 |        1575 |
| Biology |           1771 |  2024 |        3795 |

Each concept received 8 extra prompts: 4 kind-specific rewrites and 4 of
8 shared styles (`style-card`, `style-rewrite`, `style-oral`,
`style-cloze`, `style-reverse`, `style-note`, `style-check`,
`style-brief`). Word and numeric concepts share those styles. `de el` and
`a el` were rewritten to `del` and `al`.

Caveat: those 8 styles still wrap the same definition extracted from
train. They are extra templates around the same clue, not independently
reworded paraphrases of the kind used on val and test.

Leakage check (`data-gen/hive_v3_leakage.py`): exact prompt overlap is 0
against val, test and holdout. Content-token Jaccard at or above 0.78 is
also 0 for added rows and for the full augmented train set.

| Comparison                | Exact | Jaccard >= 0.78 | Max Jaccard | Mean max Jaccard |
| ------------------------- | ----: | --------------: | ----------: | ---------------: |
| Math added vs val         |     0 |               0 |       0.500 |            0.175 |
| Math added vs test        |     0 |               0 |       0.444 |            0.164 |
| Math added vs holdout     |     0 |               0 |       0.667 |            0.152 |
| Math all train vs val     |     0 |               0 |       0.714 |            0.194 |
| Math all train vs test    |     0 |               0 |       0.571 |            0.188 |
| Biology added vs val      |     0 |               0 |       0.444 |            0.144 |
| Biology added vs test     |     0 |               0 |       0.500 |            0.174 |
| Biology added vs holdout  |     0 |               0 |       0.545 |            0.103 |
| Biology all train vs val  |     0 |               0 |       0.667 |            0.164 |
| Biology all train vs test |     0 |               0 |       0.750 |            0.196 |

## Cheap levers, seed 0, val exact only

Same step budget as the expand run: math 600, biology 800. Best checkpoint
by val loss.

| Recipe                         | Math val | Biology val |
| ------------------------------ | -------: | ----------: |
| Original data, target rows     |   18/105 |      36/253 |
| Augmented data, target rows    |   20/105 |      42/253 |
| Augmented data, lower lr       |   17/105 |      31/253 |
| Augmented data, all train rows |   30/105 |      45/253 |

Lower lr hurt both domains. All-rows plus augmented data was the best val
recipe: math 30/105 (numeric 29/43, word 1/62) and biology 45/253 (word
26/210). That recipe was frozen for the 3-seed comparison. The adapter
arm therefore changed row selection (`theory-all` / `bio-all`) at the
same time as the data. Combined trainable params: 5,239,296 + 5,590,272 =
10,829,568, which is 8.73% of 123,999,744.

## Holdout

A 100-item set, 50 math and 50 biology, was written independently of the
augmentation frames and frozen before the final evaluation. Hashes:
`data-gen/hive-v3-holdout/freeze.json`.

| File                | SHA-256                                                            |
| ------------------- | ------------------------------------------------------------------ |
| `math-theory.jsonl` | `c84fcdfc68d40b232bc4e3852f2e74539f27f36b4d90c3ad66026d989f329e3e` |
| `biology.jsonl`     | `64f2f438953087cc5d474732a85504c89f1385c5263a64637035d7db5c9abb39` |

The holdout was not used for checkpoint or recipe selection. Caveat: the
same agent wrote the augmentation and the holdout. The holdout is a fresh
wording check, not an independent human-authored set.

## Final comparison

3 seeds. Original-data selective keeps target rows. Augmented selective
uses all train rows. Monolithic uses the matching data. Test was scored
once after all training.

Paired intervals are bootstrap 95% CIs of the left arm minus the right arm
on the same items.

### Math theory test

| Arm            | Seed |   Train |    Val |            Test | Test num | Test word | Holdout | Arith v2 | Rows |   Trainable |    VRAM | Wall s |
| -------------- | ---: | ------: | -----: | --------------: | -------: | --------: | ------: | -------: | ---: | ----------: | ------: | -----: |
| Orig selective |    0 | 683/735 | 18/105 | 26/210 (12.38%) |    20/86 |     6/124 |   10/50 |   76/150 |  151 |   4,834,560 | 1.77 GB |   44.0 |
| Orig selective |    1 | 713/735 | 20/105 | 42/210 (20.00%) |    38/86 |     4/124 |   18/50 |   83/150 |  151 |   4,834,560 | 1.79 GB |   63.7 |
| Orig selective |    2 | 680/735 | 18/105 | 32/210 (15.24%) |    29/86 |     3/124 |   14/50 |   74/150 |  151 |   4,834,560 | 1.78 GB |   63.1 |
| Aug selective  |    0 | 735/735 | 30/105 | 49/210 (23.33%) |    43/86 |     6/124 |   18/50 |   79/150 |  678 |   5,239,296 | 1.81 GB |   39.2 |
| Aug selective  |    1 | 714/735 | 32/105 | 40/210 (19.05%) |    35/86 |     5/124 |   16/50 |   69/150 |  678 |   5,239,296 | 1.81 GB |   66.2 |
| Aug selective  |    2 | 729/735 | 35/105 | 54/210 (25.71%) |    44/86 |    10/124 |   18/50 |   77/150 |  678 |   5,239,296 | 1.80 GB |   62.7 |
| Orig mono      |    0 | 724/735 | 20/105 |  19/210 (9.05%) |    19/86 |     0/124 |   14/50 |   79/150 |  all | 123,999,744 | 2.61 GB |   79.4 |
| Orig mono      |    1 | 697/735 | 19/105 | 22/210 (10.48%) |    20/86 |     2/124 |   12/50 |   82/150 |  all | 123,999,744 | 2.64 GB |  110.8 |
| Orig mono      |    2 | 735/735 | 24/105 | 28/210 (13.33%) |    28/86 |     0/124 |   15/50 |   78/150 |  all | 123,999,744 | 2.62 GB |  110.3 |
| Aug mono       |    0 | 720/735 | 22/105 | 25/210 (11.90%) |    24/86 |     1/124 |   14/50 |   84/150 |  all | 123,999,744 | 2.63 GB |   89.5 |
| Aug mono       |    1 | 709/735 | 18/105 | 27/210 (12.86%) |    26/86 |     1/124 |   16/50 |   70/150 |  all | 123,999,744 | 2.62 GB |  111.6 |
| Aug mono       |    2 | 717/735 | 17/105 | 26/210 (12.38%) |    25/86 |     1/124 |   14/50 |   77/150 |  all | 123,999,744 | 2.64 GB |  113.3 |

Mean math test: orig selective 15.87%, aug selective 22.70%, orig mono
10.95%, aug mono 12.38%.

Aug selective minus orig selective, math test:

| Seed |      Diff | 95% CI          | Aug only | Orig only |
| ---: | --------: | --------------- | -------: | --------: |
|    0 | +10.95 pt | [+4.76, +17.14] |       35 |        12 |
|    1 |  -0.95 pt | [-7.14, +4.76]  |       19 |        21 |
|    2 | +10.48 pt | [+4.29, +16.67] |       34 |        12 |

Aug selective minus aug mono, math test:

| Seed |      Diff | 95% CI          | Selective only | Mono only |
| ---: | --------: | --------------- | -------------: | --------: |
|    0 | +11.43 pt | [+6.19, +17.14] |             31 |         7 |
|    1 |  +6.19 pt | [+0.95, +11.90] |             24 |        11 |
|    2 | +13.33 pt | [+6.67, +19.05] |             38 |        10 |

### Biology test

| Arm            | Seed |     Train |    Val |            Test | Test num | Test word | Holdout | Rows |   Trainable |    VRAM | Wall s |
| -------------- | ---: | --------: | -----: | --------------: | -------: | --------: | ------: | ---: | ----------: | ------: | -----: |
| Orig selective |    0 | 1760/1771 | 36/253 | 71/506 (14.03%) |    43/86 |    28/420 |   12/50 |  356 |   4,992,000 | 1.63 GB |   55.9 |
| Orig selective |    1 | 1764/1771 | 39/253 | 95/506 (18.77%) |    56/86 |    39/420 |   14/50 |  356 |   4,992,000 | 1.63 GB |   81.8 |
| Orig selective |    2 | 1757/1771 | 36/253 | 83/506 (16.40%) |    53/86 |    30/420 |   13/50 |  356 |   4,992,000 | 1.63 GB |   73.4 |
| Aug selective  |    0 | 1764/1771 | 45/253 | 94/506 (18.58%) |    51/86 |    43/420 |   12/50 | 1135 |   5,590,272 | 1.64 GB |   51.5 |
| Aug selective  |    1 | 1662/1771 | 28/253 | 72/506 (14.23%) |    49/86 |    23/420 |   11/50 | 1135 |   5,590,272 | 1.63 GB |   83.6 |
| Aug selective  |    2 | 1758/1771 | 37/253 | 86/506 (17.00%) |    48/86 |    38/420 |   17/50 | 1135 |   5,590,272 | 1.63 GB |   80.1 |
| Orig mono      |    0 | 1747/1771 | 16/253 |  27/506 (5.34%) |    23/86 |     4/420 |    8/50 |  all | 123,999,744 | 2.61 GB |   79.4 |
| Orig mono      |    1 | 1649/1771 | 11/253 |  17/506 (3.36%) |    15/86 |     2/420 |    6/50 |  all | 123,999,744 | 2.64 GB |  110.8 |
| Orig mono      |    2 | 1763/1771 | 18/253 |  48/506 (9.49%) |    41/86 |     7/420 |    4/50 |  all | 123,999,744 | 2.62 GB |  110.3 |
| Aug mono       |    0 | 1748/1771 | 16/253 |  43/506 (8.50%) |    39/86 |     4/420 |   10/50 |  all | 123,999,744 | 2.63 GB |   89.5 |
| Aug mono       |    1 | 1730/1771 | 21/253 |  39/506 (7.71%) |    33/86 |     6/420 |    6/50 |  all | 123,999,744 | 2.62 GB |  111.6 |
| Aug mono       |    2 | 1740/1771 | 20/253 | 51/506 (10.08%) |    43/86 |     8/420 |   11/50 |  all | 123,999,744 | 2.64 GB |  113.3 |

Mean biology test: orig selective 16.40%, aug selective 16.60%, orig mono
6.06%, aug mono 8.76%.

Aug selective minus orig selective, biology test:

| Seed |     Diff | 95% CI         | Aug only | Orig only |
| ---: | -------: | -------------- | -------: | --------: |
|    0 | +4.55 pt | [+1.38, +7.71] |       48 |        25 |
|    1 | -4.55 pt | [-7.91, -1.38] |       22 |        45 |
|    2 | +0.59 pt | [-2.57, +3.75] |       36 |        33 |

Aug selective minus aug mono, biology test:

| Seed |      Diff | 95% CI          | Selective only | Mono only |
| ---: | --------: | --------------- | -------------: | --------: |
|    0 | +10.08 pt | [+6.72, +13.44] |             64 |        13 |
|    1 |  +6.52 pt | [+3.75, +9.29]  |             43 |        10 |
|    2 |  +6.92 pt | [+3.75, +10.08] |             51 |        16 |

### Holdout, 50 items per domain

| Arm            | Math s0 | Math s1 | Math s2 | Math mean | Bio s0 | Bio s1 | Bio s2 | Bio mean |
| -------------- | ------: | ------: | ------: | --------: | -----: | -----: | -----: | -------: |
| Orig selective |      10 |      18 |      14 |   14.0/50 |     12 |     14 |     13 |  13.0/50 |
| Aug selective  |      18 |      16 |      18 |   17.3/50 |     12 |     11 |     17 |  13.3/50 |
| Orig mono      |      14 |      12 |      15 |   13.7/50 |      8 |      6 |      4 |   6.0/50 |
| Aug mono       |      14 |      16 |      14 |   14.7/50 |     10 |      6 |     11 |   9.0/50 |

Holdout math word exact stayed 2-4/24 for augmented selective. Holdout
biology stayed near the original selective baseline.

### Arithmetic on the v2 eval, math adapter forced

| Arm            | Seed 0 | Seed 1 | Seed 2 |     Mean |
| -------------- | -----: | -----: | -----: | -------: |
| Orig selective | 76/150 | 83/150 | 74/150 | 77.7/150 |
| Aug selective  | 79/150 | 69/150 | 77/150 | 75.0/150 |
| Orig mono      | 79/150 | 82/150 | 78/150 | 79.7/150 |
| Aug mono       | 84/150 | 70/150 | 77/150 | 77.0/150 |

Mean arithmetic moved by about 3 items. Seed 1 augmented selective fell
from 83/150 to 69/150. Arithmetic was not stable across seeds.

## Answer-type confusion on test

Counts are gold type to emitted type.

Math, seed 0:

| Arm            | word->numeric | word->word | numeric->numeric | numeric->word |
| -------------- | ------------: | ---------: | ---------------: | ------------: |
| Orig selective |           105 |         19 |               81 |             5 |
| Aug selective  |            91 |         33 |               79 |             7 |
| Orig mono      |            87 |         37 |               75 |            11 |
| Aug mono       |            76 |         48 |               74 |            12 |

Math word exact on test stayed 6/124, 5/124 and 10/124 for augmented
selective. Most math word misses still emit a number.

Biology, seed 0:

| Arm            | word->numeric | word->word | numeric->numeric | numeric->word |
| -------------- | ------------: | ---------: | ---------------: | ------------: |
| Orig selective |           173 |        246 |               61 |            25 |
| Aug selective  |            80 |        339 |               67 |            19 |
| Orig mono      |           308 |        109 |               78 |             8 |
| Aug mono       |           315 |        102 |               75 |            11 |

Augmented selective reduced biology word-to-numeric errors on seeds 0 and
2 (80 and 54 vs 173 and 155) and still left most word items wrong, usually
with another train word.

## Verdict

The run failed the goal of substantially raising accuracy on unseen
phrasings.

Augmented selective math test rose from 15.87% to 22.70% on the mean, but
seed 1 was flat, and the gain is almost entirely numeric. Math word exact
on test stayed near 4-8%. Biology selective stayed at about 16.5% on the
mean, with seed 1 worse than the original recipe. Holdout scores stayed
in the same low band. Combined adapters remain under 10% of base params.
Arithmetic was not clearly preserved on every seed.

The template-shortcut hypothesis holds. Extra styles around the same
definition, plus unfreezing prompt-token rows, did not teach the model
to answer reworded word questions. The main remaining failure mode is
math word questions on unseen wording: the adapter still emits a number,
often a frequent train value, instead of the requested term.

Checkpoints: `E:\Proyectos\faku-org\cortex\runs\hive-v3-gen\`.
JSON: `docs/hive-v3-gen-results/summary.json`.

## Next step

Write independently reworded train paraphrases that change structure and
facts presentation, not another set of wrappers around the same
definition, and keep row selection fixed so the data change can be
measured alone.

## Tests

`bun test data-gen/hive-v3.test.ts`
`train/tests/test_hive_v3_data.py`
`train/tests/test_selective_wte.py`
`train/tests/test_hive_trainer_speed.py`
