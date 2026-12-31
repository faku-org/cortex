# Hive trainer speed

Date: 2026-12-30
Hardware: local NVIDIA RTX 5070. No paid compute.
Base branch: `exp/hive-v3-expand-data`.
Frozen data: `data-gen/hive-v3/` hashes unchanged.

## Question

Selective adapters trained at about 12-14k padded tokens/s, monolithic at
about 20k, with GPU utilization 18-36%. This run checks the listed
bottlenecks and keeps only changes that measurably help.

## Measured sequence lengths

Lengths below are next-token inputs after `to_xy`, so they are one token
shorter than `Sample.ids`.

| Pool                  | Mean seq | Max seq | Mean loss tokens |
| --------------------- | -------: | ------: | ---------------: |
| Math theory train     |    28.29 |      52 |             3.92 |
| Math arithmetic train |    47.29 |      80 |            29.36 |
| Biology train         |    33.12 |      65 |             4.63 |

The trainer still truncated at 128, so most positions were pad.

## Hypotheses

Times below are from the original eager path on this GPU, biology selective,
micro-batch 8, length 128, unless noted.

| Hypothesis                                              | Measurement                                                                                                      | Decision                                                                      |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Fixed pad to 128                                        | Eager micro-batch 8 at length 48 was slower than length 128 (69 ms vs 51 ms). After compile, length 80 beat 128. | Keep a static pad of 80, not dynamic per-batch pad.                           |
| 50304-wide logits on zero-weight positions              | Head+loss 7.7 ms full vs 1.5 ms on positive-weight positions.                                                    | Keep masked logits/loss.                                                      |
| Rebuild 38.6M `wte` with `index_copy` twice per forward | Compose itself was 0.55 ms, but selective fwd+bwd was about 7 ms slower than LoRA-only.                          | Keep the efficient selected-row embed/head path. Unselected rows stay frozen. |
| `assert_unselected_unchanged` every step                | 2.1 ms per step.                                                                                                 | Check at step 1, checkpoints, and the last step.                              |
| Micro-batch 8 x accum 2                                 | Two eager forwards 93 ms vs one merged batch of 16 at 49 ms.                                                     | Keep merged micro-batches with the original per-micro-batch loss mean.        |
| Per-step host sync                                      | `cuda.synchronize` every step was free in the profile. `loss.item()` cost about 3 ms.                            | Sync on log steps only.                                                       |
| Rebuild tensors from Python lists every step            | Collate was 0.44 ms.                                                                                             | Pre-pack samples anyway; this is not the main win.                            |
| `torch.compile`                                         | Compiled selective batch 16 length 80 was about 35 ms vs 54 ms eager length 128.                                 | Keep compile on the fast CUDA path.                                           |

`--legacy-trainer` keeps the old pad-128, two-micro-batch, compose path.

## Equivalence

`train/tests/test_hive_trainer_speed.py` checks that the fast path matches
the legacy path for selective rows, LoRA-only, and monolithic: loss and
gradients within tolerance, including merged micro-batch normalization.
Unselected rows stay bit-identical. Resume and adapter save/load still work.
`train/tests/test_selective_wte.py` and `train/tests/test_hive_h1.py` pass.

## Back-to-back benchmark

48 optimizer steps, first 12 discarded as warmup. Same GPU, same data, same
examples per step. Real tokens/s counts unpadded next-token inputs.

| Arm            | Path   | Steps/s | Real tok/s | Padded tok/s | Train elapsed s | Peak VRAM |
| -------------- | ------ | ------: | ---------: | -----------: | --------------: | --------: |
| Math selective | legacy |   10.26 |      6,273 |       21,137 |            6.77 |   2.16 GB |
| Math selective | fast   |   16.82 |     10,418 |       21,964 |            5.60 |   1.77 GB |
| Bio selective  | legacy |   10.32 |      5,443 |       21,307 |            6.83 |   2.17 GB |
| Bio selective  | fast   |   19.89 |     10,544 |       25,801 |            4.76 |   1.63 GB |
| Monolithic     | legacy |   16.51 |      9,321 |       34,192 |            6.14 |   3.56 GB |
| Monolithic     | fast   |   24.83 |     14,215 |       32,604 |            6.66 |   2.60 GB |

Math selective real throughput rose 1.66x. Biology selective rose 1.94x.
Monolithic rose 1.53x. On this short bench, compile warmup still sits in
wall time, so biology is the clearest wall-clock gain.

JSON: `E:\Proyectos\faku-org\cortex\runs\hive-v3-gen\bench.json`.

## Full biology selective seed 0 rerun

Same recipe as the expanded v3 run: rank 32, 800 steps, seed 0, best
checkpoint by val loss. Eval is train and val only.

| Run                          | Best step | Best val loss | Train exact | Val exact | Wall s | Peak VRAM |
| ---------------------------- | --------: | ------------: | ----------: | --------: | -----: | --------: |
| Previous `bio-selective-s0`  |       600 |         1.761 |   1753/1771 |    30/253 |  130.4 |   2.17 GB |
| Fast `bio-selective-s0-fast` |       800 |         1.734 |   1760/1771 |    36/253 |   51.5 |   1.63 GB |

The fast rerun fits train and stays in the same low val range. Wall time
fell from 130.4 s to 51.5 s.

Checkpoints: `E:\Proyectos\faku-org\cortex\runs\hive-v3-gen\`.

## Tests

`train/tests/test_selective_wte.py`
`train/tests/test_hive_trainer_speed.py`
`train/tests/test_hive_h1.py`
`train/tests/test_hive_v3_data.py`
`bun test data-gen/hive-v3.test.ts`
