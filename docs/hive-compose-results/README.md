# Hive compose results artifacts

Committed outputs behind `docs/results-2026-12-30-hive-compose.md`.

- `dataset.json`: fixed seed `cortex-compose-v1`, 100 two-part questions
  (50 independent, 50 dependent) built from held-out biology and arithmetic
  test items.
- `summary.json`: measured accuracy and timing for all arms on seed 0 (3
  repeats) and accuracy for adapter seeds 1 and 2.
- `seed0/`: per-question JSON with all three arms and three repeats.
- `seed1/`, `seed2/`: per-question JSON for accuracy-only seeds
  (`incremental_sequential`).

Models and checkpoints are in local `runs/` and are not committed. Exact
commands to rebuild dataset, run the probe and tests are in the results doc.
